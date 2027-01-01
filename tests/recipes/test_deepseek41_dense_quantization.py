# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the target-only DeepSeek V4.1 B4_rest6 weight profile."""

import argparse
from dataclasses import replace
import json

import pytest
import torch
from b12x.gemm.blockscaled import NVFP4LinearWeight
from safetensors.torch import load_file, save_file

from hyperflare_recipes.components.bvt_moe import load_bvt_atom_payload
from hyperflare_recipes.components.mxfp6 import MXFP6LinearWeight, PreparedMXFP6Projection, _operands
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41.config import QUALIFIED_ENCODER_SCHEDULE, TEXT_GEOMETRY
from hyperflare_recipes.recipes.deepseek41.dense_quantization import (
    _round_e2m1,
    pack_e2m3,
    pack_nvfp4,
    round_output_b_input,
)
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.planning import Gpu
from ignition.preparation.checkpoint import inspect_indexed_checkpoint


def _scales(weight):
    """Index the physical byte tile independently of the writer's reshape."""
    fp4 = isinstance(weight, NVFP4LinearWeight)
    tiles = weight.scale_mma
    if fp4:
        tiles = tiles.permute(5, 2, 4, 0, 1, 3)
    assert tiles.is_contiguous()
    n = weight.out_features
    blocks = weight.in_features // (16 if fp4 else 32)
    assert tiles.numel() == n * blocks
    i = torch.arange(n)[:, None]
    j = torch.arange(blocks)
    offsets = (i // 128 * (blocks // 4) + j // 4) * 512 + (i % 32) * 16 + (i // 32 % 4) * 4 + j % 4
    return tiles.view(torch.uint8).flatten()[offsets]


def _codes(weight):
    if isinstance(weight, NVFP4LinearWeight):
        return torch.stack((weight.values & 15, weight.values >> 4), -1).flatten(-2)
    groups = weight.values.int().unflatten(-1, (-1, 3))
    words = (groups * torch.tensor([1, 256, 65536])).sum(-1)
    return ((words[..., None] >> torch.arange(0, 24, 6)) & 63).flatten(-2).byte()


def _rounded(x, mantissa, emin, top):
    x = x.clamp(-top, top)
    exp = torch.frexp(x).exponent
    unit = torch.ldexp(torch.ones_like(x), (exp - 1).clamp_min(emin) - mantissa)
    return torch.round(x / unit) * unit


def _same_bits(a, b):
    assert a.dtype == b.dtype == torch.float32
    assert torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


def test_e2m3_exhaustive_finite_bytes_ties_sign_and_scale_shift():
    finite = torch.arange(256, dtype=torch.uint8)
    finite = finite[(finite & 127) != 127]
    raw = torch.cat((finite, torch.tensor([0, 128], dtype=torch.uint8))).repeat(256, 1)
    values = raw.view(torch.float8_e4m3fn)
    scales = (torch.arange(256 * 8).view(256, 8) % 246).byte()
    packed = pack_e2m3(values, scales)
    assert packed.values.shape == (256, 192)
    assert torch.equal(_scales(packed), scales + 6)
    codes = _codes(packed)
    assert torch.equal(codes >> 5, raw >> 7)
    levels = torch.tensor([m / 8 if m < 16 else (1 + m % 8 / 8) * 2 ** (m // 8 - 1) for m in range(32)])
    mag = levels[(codes & 31).long()]
    actual = torch.where(codes >= 32, -mag, mag)
    _same_bits(actual, _rounded(values.float() / 64, 3, 0, 7))
    # Every low-bin midpoint is representable in the source format.
    ties = torch.arange(4, 64, 8)
    selected = codes[0, torch.isin(values[0].float(), ties.float())]
    assert selected.tolist() == [0, 2, 2, 4, 4, 6, 6, 8]


def test_e2m3_known_little_endian_packet():
    row = torch.tensor([8.0, -16.0, 448.0, -0.0]).repeat(32)
    packed = pack_e2m3(row.repeat(128, 1).to(torch.float8_e4m3fn), torch.full((128, 4), 127, dtype=torch.uint8))
    word = 1 | (34 << 6) | (30 << 12) | (32 << 18)
    assert bytes(packed.values[0, :3].tolist()) == word.to_bytes(3, "little")


def test_e2m1_all_midpoints_and_adjacent_fp32_numbers():
    mid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    below = torch.nextafter(mid, torch.zeros_like(mid))
    above = torch.nextafter(mid, torch.full_like(mid, torch.inf))
    values = torch.cat((below, mid, above, torch.tensor([0.0, 6.0, 1000.0])))
    _same_bits(_round_e2m1(mid), torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]))
    for x in (values, -values):
        _same_bits(_round_e2m1(x), _rounded(x, 1, 0, 6))


def _reference_nvfp4(values, scales):
    x = (values.float().unflatten(-1, (-1, 32)) * torch.exp2(scales.float() - 127)[..., None])
    x = x.reshape(len(values), -1, 16)
    peak = x.abs().amax(-1, keepdim=True)
    gain = 2.0 ** torch.ceil(torch.log2(peak.max() / 2688)) if peak.max() else torch.tensor(1.0)
    factors = torch.tensor([1.6, 1.5, 1.42, 1.33, 1.26, 1.2, 1.1, 1.0, 0.92, 0.85, 0.78, 0.7])
    candidates = _rounded(peak / 6 * factors[:, None, None, None] / gain, 3, -6, 448).clamp_min(2.0**-9)
    quantized = _rounded(x / (candidates * gain), 1, 0, 6)
    errors = (x - quantized * (candidates * gain)).square().sum(-1, keepdim=True)
    indices = errors.argmin(dim=0, keepdim=True)
    selected = quantized.gather(0, indices.expand(-1, -1, -1, 16)).squeeze(0)
    return selected.flatten(-2), candidates.gather(0, indices)[0, ..., 0], gain


def test_output_b_activation_retains_per_32_mxfp8_rounding():
    rng = torch.Generator().manual_seed(48)
    x = torch.randn((9, 8192), generator=rng).bfloat16()
    x[0].zero_()
    x[1] *= 1e-7
    x[2] = torch.linspace(-448, 448, 8192)
    x[3] = torch.tensor([448, 450, -448, -446, 0.0, -0.0, 1.0625, -1.1875]).repeat(1024)
    blocks = x.float().view(9, -1, 32)
    mantissa, exponent = torch.frexp(blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448)
    scale = torch.ldexp(torch.ones_like(mantissa), exponent - (mantissa == 0.5).int())
    expected = (_rounded(blocks / scale, 3, -6, 448) * scale).reshape_as(x).bfloat16()
    assert torch.equal(round_output_b_input(x).view(torch.int16), expected.view(torch.int16))


def test_nvfp4_twelve_candidates_swizzle_and_matrix_gain_across_chunks():
    rng = torch.Generator().manual_seed(573)
    values = (torch.randn((512, 256), generator=rng) * 60).clamp(-448, 448)
    values[0, :16] = -0.0
    values[-1, -1] = 448
    values = values.to(torch.float8_e4m3fn)
    scales = torch.randint(105, 128, (512, 8), generator=rng, dtype=torch.uint8)
    scales[-1, -1] = 131
    packed = pack_nvfp4(values, scales)
    expected, expected_scales, gain = _reference_nvfp4(values, scales)
    assert packed.global_scale_kind == "multiplier"
    assert packed.global_scale.shape == (1,)
    assert packed.global_scale.item() == gain.item() == 4.0
    assert packed.values.shape == (512, 128)
    _same_bits(_scales(packed).view(torch.float8_e4m3fn).float(), expected_scales)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    _same_bits(levels[_codes(packed).long()], expected)


def test_nvfp4_zero_gain_floor_negative_zero_and_first_minimum():
    values = torch.zeros((128, 128))
    values[:, 1::2] = -0.0
    scales = torch.full((128, 4), 127, dtype=torch.uint8)
    packed = pack_nvfp4(values.to(torch.float8_e4m3fn), scales)
    assert packed.global_scale.item() == 1.0
    assert (_scales(packed) == 1).all()
    assert (packed.values == 0x80).all()
    # Both 1.5 and 1.0 give exact reconstructions. The earlier scale yields code 6.
    values[:, ::2] = 6.0
    packed = pack_nvfp4(values.to(torch.float8_e4m3fn), scales)
    assert packed.global_scale.item() == 2.0**-8
    assert (_scales(packed).view(torch.float8_e4m3fn).float() == 384.0).all()
    assert (packed.values == 0x86).all()


@pytest.mark.parametrize("packer", [pack_e2m3, pack_nvfp4])
@pytest.mark.parametrize("corruption", ["nan", "exponent", "columns", "dtype", "shape"])
def test_invalid_weights_are_rejected(packer, corruption):
    w = torch.zeros((128, 128), dtype=torch.float8_e4m3fn)
    s = torch.full((128, 4), 127, dtype=torch.uint8)
    if corruption == "nan":
        w.view(torch.uint8)[0, 0] = 255
    elif corruption == "exponent":
        s[0, 0] = 246
    elif corruption == "columns":
        s = s[:, :3]
    elif corruption == "dtype":
        w = w.float()
    else:
        w = w[:127]
    with pytest.raises(ValueError, match="B4_rest6"):
        packer(w, s)


@pytest.mark.parametrize("rows", [1, 5, 128, 129])
@pytest.mark.parametrize("groups", [1, 8])
def test_w6a8_native_operand_strides_and_channel_order(rows, groups):
    n, k = 256, 384
    rng = torch.Generator().manual_seed(128)

    def random_bytes(*shape):
        return torch.randint(256, shape, dtype=torch.uint8, generator=rng)

    value = random_bytes(rows, groups * k).view(torch.float8_e4m3fn)
    tiles = random_bytes(1, (rows + 127) // 128, groups * k // 128, 32, 4, 4)
    weight = random_bytes(n * groups, k * 3 // 4)
    scales = random_bytes(groups, n // 128, k // 128, 32, 4, 4)
    output = torch.empty((rows, n * groups), dtype=torch.bfloat16)
    a, sa, b, sb, out = _operands(value, tiles, weight, scales, output)
    trial = _operands(value, tiles, weight, scales, output, trial=True)
    for i, (actual, timed) in enumerate(zip((a, sa, b, sb, out), trial, strict=True)):
        assert (timed.shape, timed.stride(), timed.dtype) == (actual.shape, actual.stride(), actual.dtype)
        assert (timed.data_ptr() == actual.data_ptr()) == (i in (2, 3))
    for tensor, height, width in ((a, rows, k), (b, n, k * 3 // 4), (out, rows, n)):
        assert tensor.shape == (height, width, groups)
        assert tensor.stride() == (width, 1, width * height)
    for tensor, height in ((sa, rows), (sb, n)):
        tr, tk = (height + 127) // 128, k // 128
        assert tensor.dtype == torch.float8_e8m0fnu
        assert tensor.shape == (32, 4, tr, 4, tk, groups)
        assert tensor.stride() == (16, 4, tk * 512, 1, 512, tr * tk * 512)
    for group in range(groups):
        assert torch.equal(a[..., group].view(torch.uint8), value[:, group * k:(group + 1) * k].view(torch.uint8))
        assert torch.equal(b[..., group], weight[group * n:(group + 1) * n])
        assert torch.equal(sa[..., group].permute(2, 4, 0, 1, 3).view(torch.uint8),
                           tiles[0, :, group * (k // 128):(group + 1) * (k // 128)])
        assert torch.equal(sb[..., group].permute(2, 4, 0, 1, 3).view(torch.uint8), scales[group])
        out[..., group].fill_(group)
    assert torch.equal(out.transpose(1, 2).reshape_as(output), torch.arange(groups).repeat_interleave(n).expand(rows, -1))


@pytest.fixture
def sm120_session():
    from b12x.preparation import DetectedDevice, DeviceIdentity

    from ignition.preparation.tuning import RecordedPreparationSession

    device = DetectedDevice(
        ordinal=0, identity=DeviceIdentity("NVIDIA", (12, 0), 188, "RTX PRO 6000 Blackwell"),
        max_shared_memory_per_block=101376, max_shared_memory_per_multiprocessor=102400,
        physical_sm_count=188, l2_cache_size=96 << 20,
    )
    return RecordedPreparationSession(
        device=device, checkpoint="test", workload_schema="projection", numerical_policy="bf16",
    )


def test_wo_a_binding_does_not_copy_unbacked_declarations(sm120_session):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    class NoDeclarationCopies(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (torch.ops.aten.clone.default, torch.ops.aten.copy_.default):
                raise AssertionError(f"{func} reads unbacked declaration storage during binding")
            return func(*args, **(kwargs or {}))

    rows, groups, n, k = 8192, 8, 1024, 4096
    name = "prefill8192.layer0.attention.output.wo_a"
    with FakeTensorMode():
        source = torch.empty((rows, groups * k), dtype=torch.bfloat16, device="cuda:0")
        weight = MXFP6LinearWeight(
            source.new_empty((groups * n, 3 * k // 4), dtype=torch.uint8),
            source.new_empty((groups, n // 128, k // 128, 32, 4, 4), dtype=torch.uint8),
        )
        projection = PreparedMXFP6Projection(
            source, weight, source.new_empty((rows, groups * n)), session=sm120_session, name=name,
            examples={}, example_role="attention.wo_a",
        )
        projection.functional(session=sm120_session)
        assert sm120_session.prime is False
        request = sm120_session._recorded_requests[name]
        with NoDeclarationCopies():
            call = request.prepare_call(None)
        assert callable(call.run)


@pytest.mark.parametrize("rows,groups,n,k,pipelined", [
    (1, 1, 1792, 5120, False),
    (64, 1, 1792, 5120, True),
    (128, 1, 1792, 5120, True),
    (257, 8, 1024, 4096, False),
])
def test_prepared_e2m3_projection_traces_with_sm120_metadata(sm120_session, rows, groups, n, k, pipelined):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    with FakeTensorMode():
        source = torch.empty((rows, k * groups), dtype=torch.bfloat16, device="cuda:0")
        output = source.new_empty((rows, n * groups))
        weight = MXFP6LinearWeight(
            source.new_empty((groups * n, 3 * k // 4), dtype=torch.uint8),
            source.new_empty((groups, n // 128, k // 128, 32, 4, 4), dtype=torch.uint8),
        )
        projection = PreparedMXFP6Projection(source, weight, output, session=sm120_session, name="projection")
        projection.functional(session=sm120_session)
        if pipelined:
            # PreparedAttention.run_half passes fresh storage for each half of the prefill.
            bases = tuple(source.new_empty(shape, dtype=dtype) for shape, dtype in projection.encoded_layout)
            graph = make_fx(lambda x, *buffers: projection(x, encoded_bases=buffers))(source, *bases)
            inputs = tuple(node for node in graph.graph.nodes if node.op == "placeholder")
            quantize, = (node for node in graph.graph.nodes
                         if node.target == torch.ops.b12x.mxfp8_dense_rows_prepared_bases.default)
            assert quantize.args[:4] == inputs
            result = graph(source, *bases)
        else:
            graph = make_fx(lambda x: projection(x))(source)
            result = graph(source)
        assert result.shape == output.shape and result.stride() == output.stride()
        assert result.dtype == output.dtype


def test_shared_mlp_reuses_declaration_buffers_and_releases_them_for_replay(sm120_session):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components.mlp import PreparedMLP
    from hyperflare_recipes.components.weights import MLPWeights

    examples = {}
    with FakeTensorMode():
        source = torch.empty((8192, 5120), dtype=torch.bfloat16, device="cuda:0")

        def weight(n, k):
            return MXFP6LinearWeight(
                source.new_empty((n, 3 * k // 4), dtype=torch.uint8),
                source.new_empty((1, n // 128, k // 128, 32, 4, 4), dtype=torch.uint8),
            )

        def shared(layer):
            return PreparedMLP(
                source, MLPWeights(weight(4608, 5120), weight(5120, 2304)),
                source.new_empty((8192, 4608)), source.new_empty((8192, 2304)), torch.empty_like(source),
                session=sm120_session, name=f"layer.{layer}.shared", workspace=None,
                swiglu_limit=10.0, round_silu=False, examples=examples,
            )

        first, second = shared(0), shared(1)
        for key in ("up_projection", "down_projection"):
            a, b = getattr(first, key), getattr(second, key)
            assert isinstance(a, PreparedMXFP6Projection)
            assert all(x is y for x, y in zip(a.encoded_bases, b.encoded_bases, strict=True))
        first.functional(session=sm120_session)
        assert first.up_projection.encoded_bases is first.down_projection.encoded_bases is None
        assert first(source).shape == source.shape


class _CpuTransfers:
    """Exercise deferred copies and flush boundaries without opening a CUDA session."""

    def __init__(self):
        self.pending = []

    def __call__(self, dest, source):
        self.pending.append((dest, source))
        return True

    def flush(self):
        for dest, source in self.pending:
            dest.copy_(source)
        self.pending.clear()


class _CpuAtoms:
    def ingest_bvt33_layer(self, layer, load, **options):
        return tuple(load(layer, rank) for rank in range(2))


def _checkpoint(root, layer, block):
    text = {**TEXT_GEOMETRY, **QUALIFIED_ENCODER_SCHEDULE, "engram_layer_ids": [], "swiglu_limit": 10}
    quant = dict(quant_method="bvt", codec_contract="bvt_pair_e4m3_v1", tp_degree=2,
                 format="bvt_v4_n32k64", codebook="hyb_e4m3")
    if block == 128:
        quant["weight_block_size"] = [128, 128]
    config = dict(model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"],
                  text_config=text, quantization_config=quant)
    (root / "config.json").write_text(json.dumps(config))
    prefix = f"layers.{layer}."
    tensors = {}
    names = ["attn.wq_a", "attn.wkv", "attn.wq_b", "attn.wo_a", "attn.wo_b",
             "ffn.shared_experts.w1", "ffn.shared_experts.w3", "ffn.shared_experts.w2"]
    for i, name in enumerate(names):
        n = 1024 if name == "attn.wo_a" else 128
        weight = torch.full((n, 128), 64.0 + 8 * i).to(torch.float8_e4m3fn)
        shape = (n, 4) if block == 1 else (n // block, 128 // block)
        pattern = (torch.arange(shape[0])[:, None] + 2 * torch.arange(shape[1])) % 5
        scale = (120 + i + pattern).byte().view(torch.float8_e8m0fnu)
        tensors[prefix + name + ".weight"] = weight
        tensors[prefix + name + ".scale"] = scale
    for name in ("attn.q_norm.weight", "attn.kv_norm.weight", "attn.attn_sink", "ffn.gate.weight", "ffn.gate.bias",
                 "hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
                 "attn_norm.weight", "ffn_norm.weight"):
        tensors[prefix + name] = torch.arange(64, dtype=torch.bfloat16)
    for name in ("mtp.0.attn.wo_b", prefix + "attn.indexer.wq_b", prefix + "attn.compressor.wkv",
                 prefix + "ffn.experts.0.w1", prefix + "engram.wkv", "head", "vision.layers.0.attn.wo_b"):
        tensors[name + ".weight"] = torch.arange(128).byte()
    save_file(tensors, root / "model.safetensors")
    index = {"metadata": {}, "weight_map": {name: "model.safetensors" for name in tensors}}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    shards = []
    for rank in range(2):
        raw = {"codebook_lut_u16": (torch.arange(4096) + rank).to(torch.uint16)}
        for part in ("w1", "w2"):
            raw[part + "_codes"] = (torch.arange(256) + rank).byte()
            raw[part + "_row_scales"] = torch.tensor([120, 121, 122, 123], dtype=torch.uint8)
            raw[part + "_expert_offsets"] = torch.tensor([0, 96, 256], dtype=torch.int32)
            raw[part + "_expert_rates"] = torch.tensor([1, 5], dtype=torch.uint8)
        path = root / f"routed-{rank}.safetensors"
        save_file(raw, path)
        shards.append(dict(layer=layer, rank=rank, file=path.name, key_mapping={key: key for key in raw}))
    (root / "bvt_manifest.json").write_text(json.dumps(dict(shards=shards, tile_layout="hyb_n32k64")))
    return inspect_indexed_checkpoint(root)


@pytest.mark.parametrize("layer,block", [(0, 1), (39, 32), (0, 128)])
def test_profile_selects_exact_target_matrices_and_preserves_hyb_atoms(tmp_path, layer, block):
    manifest = _checkpoint(tmp_path, layer, block)
    options = dict(shard=TensorParallelShard(0, 1), tiered_packer=_CpuAtoms())
    stock = DeepSeekWeightLoader(manifest, torch.device("cpu"), **options)
    loader = DeepSeekWeightLoader(manifest, torch.device("cpu"), dense_quant_profile="b4_rest6", **options)
    assert stock.dense_quant_profile is None
    assert loader._selected_names() == stock._selected_names()
    assert all(".ffn.experts." not in key for key in loader._selected_names())
    assert loader._bvt_source.codebook == "hyb_e4m3"
    before = [load_bvt_atom_payload(stock._bvt_source, layer, rank) for rank in range(2)]
    loader._session = _CpuTransfers()
    loader._sources = load_file(tmp_path / "model.safetensors")
    pristine = {key: value.view(torch.uint8).clone() for key, value in loader._sources.items()}
    loaded = loader.load_layer(layer)
    assert not loader._session.pending
    attn, shared = loaded.attention, loaded.experts.shared

    def expected_scales(index, rows):
        row = torch.arange(rows)[:, None] // block
        col = torch.arange(4) * 32 // max(32, block)
        return (120 + index + (row + 2 * col) % 5).byte()

    for weight, parts in (
        (attn["qkv_a"], [0, 1]), (attn["q_b"], [2]), (attn["output"].wo_a, [3]),
        (shared.gate_up, [5, 6]), (shared.down, [7]),
    ):
        assert isinstance(weight, MXFP6LinearWeight)
        assert weight.groups == (8 if parts == [3] else 1)
        for codes, scales, index in zip(_codes(weight).chunk(len(parts)), _scales(weight).chunk(len(parts)), parts,
                                         strict=True):
            assert (codes == 8 + index).all()
            assert torch.equal(scales, expected_scales(index, len(codes)) + 6)
    wo_b = attn["output"].wo_b
    assert isinstance(wo_b, NVFP4LinearWeight)
    expected, scales, gain = _reference_nvfp4(
        loader._sources[f"layers.{layer}.attn.wo_b.weight"], expected_scales(4, 128),
    )
    assert wo_b.global_scale.item() == gain.item()
    _same_bits(_scales(wo_b).view(torch.float8_e4m3fn).float(), scales)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    _same_bits(levels[_codes(wo_b).long()], expected)
    for key, name in (("q_norm", "q_norm.weight"), ("kv_norm", "kv_norm.weight"), ("sink", "attn_sink")):
        assert torch.equal(attn[key], loader._sources[f"layers.{layer}.attn.{name}"])
    assert torch.equal(loaded.experts.router, loader._sources[f"layers.{layer}.ffn.gate.weight"])
    assert torch.equal(loaded.experts.correction, loader._sources[f"layers.{layer}.ffn.gate.bias"])
    for (expected, metadata), (actual, actual_metadata) in zip(before, loaded.experts.experts, strict=True):
        assert metadata == actual_metadata
        assert expected.keys() == actual.keys()
        for key, tensor in expected.items():
            assert tensor.dtype == actual[key].dtype
            assert torch.equal(tensor.view(torch.uint8), actual[key].view(torch.uint8))
    for key, tensor in loader._sources.items():
        assert torch.equal(tensor.view(torch.uint8), pristine[key])


def test_opt_in_cli_and_target_weight_manifest():
    stock = RECIPE.parameters
    context = ParameterContext(recipe=RECIPE, root=stock, defaults=stock, world_size=1, command="export")
    parser = argparse.ArgumentParser()
    stock.add_arguments(parser, context)
    assert parser.parse_args([]).dense_quant_profile is None
    args = parser.parse_args(["--dense-quant-profile", "b4_rest6"])
    params = replace(stock, dense_quant_profile=args.dense_quant_profile)
    selected = replace(context, root=params)
    entries = stock.manifest_parameters(context)
    assert "dense_quant_profile" not in stock.to_dict(context)
    assert not any(key == "dense_quant_profile" for key, _, _ in entries)
    profiled = params.manifest_parameters(selected)
    profiled.remove(("dense_quant_profile", ParameterScope.TARGET_WEIGHT, "b4_rest6"))
    assert profiled == entries
    assert params.to_dict(selected)["dense_quant_profile"] == "b4_rest6"
    assert stock.from_manifest({"dense_quant_profile": "b4_rest6"}).dense_quant_profile == "b4_rest6"
    assert "--dense-quant-profile" in params.reproduction_args(selected)
    with pytest.raises(SystemExit):
        parser.parse_args(["--dense-quant-profile", "not_a_profile"])
    with pytest.raises(ValueError, match="dense_quant_profile"):
        replace(stock, dense_quant_profile="other")


def test_loader_rejects_cross_rank_profile_before_loading_weights(tmp_path):
    manifest = _checkpoint(tmp_path, 0, 32)
    with pytest.raises(ValueError, match="TP1"):
        DeepSeekWeightLoader(manifest, "cpu", shard=TensorParallelShard(0, 2), dense_quant_profile="b4_rest6")


def test_profile_rejects_incompatible_export_geometry():
    params = replace(RECIPE.parameters, dense_quant_profile="b4_rest6")
    context = ParameterContext(recipe=RECIPE, root=params, defaults=RECIPE.parameters, world_size=1, command="export")
    with pytest.raises(UsageError, match="TP1"):
        params.validate(replace(context, world_size=2))
    with pytest.raises(UsageError, match="TP1"):
        params.validate(replace(context, lcm_shards=2))
    gpu = Gpu(0, "NVIDIA B300", "GPU-0000", 288 << 30, 284 << 30, (10, 3))
    with pytest.raises(UsageError, match="SM120 or SM121"):
        params.validate(replace(context, gpus=(gpu,)))


@pytest.mark.parametrize("rows", [1, 6, 16, 96, 128, 8192])
def test_sm120_native_plans_cover_real_projection_shapes_and_byte_counts(rows):
    """Lower real decode, verification and prefill geometries without a CUDA device."""
    from b12x import gemm
    from b12x.preparation import DeviceIdentity

    device = DeviceIdentity("NVIDIA", (12, 0), 188, "RTX PRO 6000 Blackwell")
    original = packed = 0
    for groups, n, k in (
        (1, 1280 + 512, 5120), (1, 32768, 1280), (8, 1024, 4096),
        (1, 2304 * 2, 5120), (1, 5120, 2304),
    ):
        weight = MXFP6LinearWeight(
            torch.empty((groups * n, k * 3 // 4), device="meta", dtype=torch.uint8),
            torch.empty((groups, n // 128, k // 128, 32, 4, 4), device="meta", dtype=torch.uint8),
        )
        plan = gemm.plan(weight.query(rows))
        query = plan.query
        assert (query.recipe, query.weight_storage) == ("w6a8_e2m3", "packed")
        assert (query.batch, query.in_features, query.out_features) == (groups, k, n)
        plan.contract.validate_query(query, device)
        config = plan.contract.default_config(query, device)
        plan.contract.validate_config(query, config, device)
        assert not config.swap_ab
        original += groups * n * k * 33 // 32
        packed += weight.values.nbytes + weight.scale_mma.nbytes
    n, k = 5120, 8192
    wo_b = NVFP4LinearWeight(
        torch.empty((n, k // 2), device="meta", dtype=torch.uint8),
        torch.empty((1, n // 128, k // 64, 32, 4, 4), device="meta",
                    dtype=torch.float8_e4m3fn).permute(3, 4, 1, 5, 2, 0),
        torch.empty(1, device="meta", dtype=torch.float32), "multiplier", k, n,
    )
    query = gemm.blockscaled.query_from_call(
        torch.empty((rows, k), dtype=torch.bfloat16, device="meta"), wo_b,
        out=torch.empty((rows, n), dtype=torch.bfloat16, device="meta"), activation_mode="a16", expected_m=rows,
    )
    plan = gemm.blockscaled.plan(replace(query, workspace_form="provided"))
    assert plan.query.recipe == "nvfp4" and plan.query.global_scale_kind == "multiplier"
    plan.contract.validate_query(plan.query, device)
    plan.contract.validate_config(plan.query, plan.contract.default_config(plan.query, device), device)
    original += n * k * 33 // 32
    packed += wo_b.values.nbytes + wo_b.scale_mma.nbytes + wo_b.global_scale.nbytes
    assert 40 * (original - packed) == 1_987_051_360
