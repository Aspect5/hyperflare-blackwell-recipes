# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 PAIR8K and HYB-E4M3 sidecar, transfer directory and native attachment contracts."""

import dataclasses
import hashlib
import io
import json
import struct

import pytest
import torch
from ignition.preparation.rebuild_manifest import declare_weights, declared_views
from safetensors.torch import save_file

from hyperflare_recipes.components.tiered_moe import (
    OffloadedBvt33Layer,
    SizeClassLayout,
    TieredExpertExtentPacker,
    TieredMoeAttachment,
    TieredMoeConfig,
    TieredMoeRuntime,
)
from hyperflare_recipes.components.tiered_moe.ops import bind_part_offsets
from hyperflare_recipes.parameters import TieredMoeOffloadParameters
from hyperflare_recipes.recipes.deepseek41 import bvt33_offload
from hyperflare_recipes.recipes.deepseek41.bvt33_offload import (
    HYB_E4M3,
    _plan_layout,
    ingest_bvt33_layer,
    load_rank,
    pack_bvt33_tp2_to_tp1_extents,
    runtime_metadata,
    store_identity,
)
from hyperflare_recipes.recipes.deepseek41.trellismx import (
    load_ds41_trellis_experts,
    offload_source,
    resolve_trellismx_source,
    sidecar_offload_parameters,
)

LUT_SHA = "4577dd925de45084fc0885bfc42762ebdeeb4ca0e9489630bc1db2ea4ee1cede"
BLOCK_BYTES = {1: 512, 3: 640, 5: 768, 6: 896, 7: 1024}
HYB_BLOCK_BYTES = {0: 384, **BLOCK_BYTES}
# Header fields of the published 2.45 bpw HYB-E4M3 shards.
HYB_HEADER = {
    "schema": "bvt_v4.hyb_n32k64.tp2.v1", "codec_contract": "bvt_pair_e4m3_v1", "tile_layout": "hyb_n32k64",
    "sign_xor_mode": "hash_msb_d2", "rate_ids": "0,1,3,5,6,7", "rate_k_step": "3,4,5,6,7,8",
    "rate_s_bits": "11,11,11,10,9,8", "activation": "silu", "gated": "1", "apply_h128_in": "1",
    "apply_h128_mid": "1", "w2_output_h512_fused": "0", "sfb": "127",
}
H = 512
I = 128
E = 16
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _cpu_sm_count(monkeypatch):
    """The PAIR8K runtime sizes its launch from the visible SM count, which a CPU device lacks."""
    if not torch.cuda.is_available():
        import b12x.moe._shared.p8.bvt33.runtime as runtime_mod

        monkeypatch.setattr(runtime_mod, "get_visible_sm_count", lambda _device: 188, raising=False)


@pytest.fixture
def hyb_table(monkeypatch):
    """Stand in for the published 8 KiB table, which the tests do not carry. Like it, stop at magnitude 64."""
    table = torch.randint(0, 105, (4096, 2), generator=torch.Generator().manual_seed(4), dtype=torch.uint8)
    table = table.view(torch.uint16).reshape(-1).clone()
    fmt = dataclasses.replace(HYB_E4M3, lut_sha256=hashlib.sha256(table.numpy().tobytes()).hexdigest())
    monkeypatch.setitem(bvt33_offload._FORMATS, HYB_E4M3.format_id, fmt)
    return table


@pytest.fixture
def _hyb_runtime():
    lut = pytest.importorskip("b12x.moe._shared.p8.bvt33.lut")
    if "hyb_n32k64" not in getattr(lut, "TILE_LAYOUTS", ()):
        pytest.skip("this FlashInfer build has no hyb_n32k64 kernels")


def _sidecars(root, *, layers=1, tp=2, schema=None, edit=None, rate=None, hyb_table=None):
    hyb = hyb_table is not None
    block_bytes = HYB_BLOCK_BYTES if hyb else BLOCK_BYTES
    folder = root / (f"trellismx_bvt4_hyb_n32k64_tp{tp}" if hyb else f"trellismx_bvt33_pair8k_tp{tp}")
    folder.mkdir(parents=True, exist_ok=True)
    index = {}
    g = torch.Generator().manual_seed(2828)
    for layer in range(layers):
        for rank in range(tp):
            metadata = {
                "schema": schema or f"bvt33-pair8k-tp{tp}.v1",
                "tp_size": str(tp),
                "rank": str(rank),
                "layer": str(layer),
                "num_experts": str(E),
                "hidden_size": str(H),
                "local_intermediate_size": str(I),
                "scale_bytes": "0",
                "pair_lut_sha256": LUT_SHA,
            }
            tensors = {}
            if hyb:
                del metadata["scale_bytes"], metadata["pair_lut_sha256"]
                metadata.update(HYB_HEADER)
                tensors["pair8k_lut_u16"] = hyb_table.clone()
            for p, blocks, rows in (("w1", 64, 2 * I), ("w2", 32, H)):
                rates = torch.tensor((list(block_bytes) * 4)[:E], dtype=torch.uint8)
                rates[5:] = rates[5:].roll(rank + (p == "w2") + layer)
                if rate is not None:
                    rates.fill_(rate)
                sizes = [blocks * block_bytes[r] for r in rates.tolist()]
                tensors[f"{p}_expert_rates"] = rates
                tensors[f"{p}_expert_offsets"] = torch.tensor([0, *sizes[:-1]]).cumsum(0)
                tensors[f"{p}_codes"] = torch.randint(256, (sum(sizes),), generator=g, dtype=torch.uint8)
                # E4M3 table entries are about eight times PAIR8K's. Without this the FP16 route sums overflow.
                gain = 0.125 if hyb else 1.0
                tensors[f"{p}_row_scales"] = ((torch.rand((E, rows), generator=g) + 0.1) * gain).half()
            if edit is not None and rank == tp - 1 and layer == layers - 1:
                edit(metadata, tensors)
            path = folder / f"layer-{layer:03d}-rank-{rank}.safetensors"
            save_file(tensors, path, metadata=metadata)
            index[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / "index.json").write_text(json.dumps(index, sort_keys=True))
    return folder


def _source(tmp_path, world=1, layers=1):
    source = offload_source(resolve_trellismx_source(tmp_path, world_size=world, num_layers=layers))
    assert source is not None and source.is_bvt33 and source.bvt33_rates
    return source


def _ranks(source, layer=0):
    return [load_rank(source, layer, rank, H, I, E) for rank in range(source.source_tp_size)]


def test_sidecar_predictor_defaults(tmp_path):
    _sidecars(tmp_path, schema="bvt33-tp2.v1")
    source = _source(tmp_path)
    assert source.needs_tp2_to_tp1_merge
    assert resolve_trellismx_source(tmp_path, num_layers=1).is_bvt33
    for mode, expected in (("auto", "none"), ("direct", "direct")):
        params = TieredMoeOffloadParameters(
            enabled=True, predictor_mode=mode, default_predictor_model="deepseek41",
        )
        params = sidecar_offload_parameters(source, params)
        assert params.resolved_predictor_mode(world_size=1) == expected
        assert not params.uses_default_knapsack(world_size=2)


@pytest.mark.parametrize("rate_id", [0, 2, 4, 8])
def test_invalid_rate_in_last_rank(tmp_path, rate_id):
    def corrupt(meta, tensors):
        tensors["w2_expert_rates"][-1] = rate_id

    _sidecars(tmp_path, layers=2, edit=corrupt)
    with pytest.raises(ValueError, match=f"invalid PAIR8K rate ID {rate_id}"):
        _source(tmp_path, layers=2)


@pytest.mark.parametrize("field,value", [
    ("pair_lut_sha256", "0" * 64),
    ("scale_bytes", "1"),
    ("scale_format", "ue8m0"),
    ("schema", "bvt32-e2m1-tp2.v1"),
    ("rank", "0"),
])
def test_inconsistent_header(tmp_path, field, value):
    _sidecars(tmp_path, edit=lambda meta, _: meta.update({field: value}))
    with pytest.raises(ValueError, match="PAIR8K"):
        _source(tmp_path)


@pytest.mark.parametrize("field", ["slot_base_words", "pool_base", "w2_sfb"])
def test_reject_non_checkpoint_fields(tmp_path, field):
    def add_field(meta, tensors):
        tensors[field] = torch.arange(2 * E, dtype=torch.int32)

    _sidecars(tmp_path, edit=add_field)
    with pytest.raises(ValueError, match="PAIR8K requires only"):
        _source(tmp_path)


@pytest.mark.parametrize("failure,match", [
    ("short", "codes: expected"),
    ("offset", "contiguous"),
    ("dtype", "row_scale_fp16"),
    ("nan", "row_scale_fp16"),
    ("lut", "pair_lut"),
    ("runtime_lut", "pair8k_lut_u8"),
])
def test_invalid_matrix(tmp_path, failure, match):
    def corrupt(meta, tensors):
        if failure == "short":
            tensors["w1_codes"] = tensors["w1_codes"][:-1]
        elif failure == "offset":
            tensors["w2_expert_offsets"][1] -= 16
        elif failure == "dtype":
            tensors["w1_row_scales"] = tensors["w1_row_scales"].float()
        elif failure == "nan":
            tensors["w2_row_scales"][0, 1] = torch.nan
        else:
            name = "pair_lut" if failure == "lut" else "pair8k_lut_u8"
            tensors[name] = torch.zeros((8192,), dtype=torch.uint8)

    _sidecars(tmp_path, edit=corrupt)
    with pytest.raises(ValueError, match=match):
        _ranks(_source(tmp_path))


@pytest.mark.parametrize("rank_ids", [(0, 1), (1,)])
def test_extent_round_trip(tmp_path, rank_ids):
    _sidecars(tmp_path)
    source = _source(tmp_path, world=1 if len(rank_ids) == 2 else 2)
    payloads = _ranks(source)
    ranks = [payloads[r] for r in rank_ids]
    output = io.BytesIO()
    desc = pack_bvt33_tp2_to_tp1_extents(ranks, output, store_sha256=source.manifest_sha256)
    assert desc.part_offsets.shape == (2 * len(ranks), E)
    assert 1 <= len(desc.class_bytes) <= 8
    assert list(desc.class_bytes) == sorted(set(desc.class_bytes))
    data = output.getbuffer()
    cursor = padding = 0
    for e, c in enumerate(desc.class_ids):
        assert cursor % 4096 == 0
        slot_end = cursor + desc.class_bytes[c]
        start = cursor
        for matrix, (name, blocks) in enumerate((("w1", 64), ("w2", 32))):
            for half, rank in enumerate(ranks):
                part = matrix * len(ranks) + half
                tensors = rank.tensors
                rate = int(tensors[f"{name}_expert_rates"][e])
                nbytes = blocks * BLOCK_BYTES[rate]
                offset = int(tensors[f"{name}_expert_offsets"][e])
                assert desc.part_offsets[part, e] == cursor - start
                assert desc.part_bytes[part, e] == nbytes
                assert desc.rate_ids[part, e] == rate
                assert torch.equal(desc.row_scale_fp16[part][e], tensors[f"{name}_row_scales"][e])
                expected = tensors[f"{name}_codes"][offset:offset + nbytes]
                assert data[cursor:cursor + nbytes] == expected.numpy().tobytes()
                cursor += nbytes
        assert cursor <= slot_end
        assert not any(data[cursor:slot_end])
        padding += slot_end - cursor
        cursor = slot_end
    assert cursor == desc.total_bytes == len(data)
    assert padding == desc.padding_bytes
    assert len(data) % 4096 == 0


def test_store_identity_and_budget_before_write(tmp_path):
    folder = _sidecars(tmp_path)
    source = _source(tmp_path)
    ranks = _ranks(source)
    index = (folder / "index.json").read_bytes()
    identity = source.manifest_sha256
    assert identity == store_identity(index, source.bvt33_rates)
    assert identity != store_identity(index, source.bvt33_rates[::-1])
    assert identity != hashlib.sha256(index).hexdigest()
    (folder / "index.json").write_bytes(index + b"\n")
    other = _source(tmp_path).manifest_sha256
    assert other != identity
    with pytest.raises(ValueError, match="index changed"):
        load_rank(source, 0, 1, H, I, E)
    for kwargs, match in [
        (dict(store_sha256=other), "store identity"),
        (dict(store_sha256=identity, max_host_pool_bytes=4096), "host pool"),
        (dict(store_sha256=identity, max_host_pool_bytes=(4 << 20) - 1), "host pool"),
        (dict(store_sha256=identity, max_classes=9), "size classes"),
        (dict(store_sha256=identity, class_bytes=(4095,)), "class table"),
    ]:
        output = io.BytesIO()
        with pytest.raises(ValueError, match=match):
            pack_bvt33_tp2_to_tp1_extents(ranks, output, **kwargs)
        assert output.tell() == 0
    with pytest.raises(ValueError, match="rank order"):
        pack_bvt33_tp2_to_tp1_extents(ranks[::-1], io.BytesIO(), store_sha256=identity)
    desc = pack_bvt33_tp2_to_tp1_extents(
        ranks, io.BytesIO(), store_sha256=identity, max_classes=1, max_host_pool_bytes=4 << 20,
    )
    assert desc.class_bytes == (196608,)
    with pytest.raises(ValueError, match="prepared core"):
        desc.require_identity(other)
    slot_words = torch.arange(2 * E, dtype=torch.int64) * 1024 + 2**32
    expected = torch.tensor([2**34 + 8192 * e for e in range(E)])
    assert torch.equal(desc.bind(slot_words), desc.part_offsets + expected)
    with pytest.raises(ValueError, match="int64"):
        desc.bind(slot_words.int())


def test_directory_and_live_pool_binding(tmp_path):
    from b12x.moe.fused_moe.trellismx_p8 import trellismx_p8_attachment

    _sidecars(tmp_path, layers=2)
    source = _source(tmp_path, layers=2)
    cfg = TieredMoeConfig(2, E, H, 2 * I, 2, tmp_path / "extents")
    packer = TieredExpertExtentPacker(cfg)
    layers = [ingest_bvt33_layer(packer, source, i, swiglu_limit=10.0, device=CPU) for i in range(2)]
    directory, segments, layout = packer.finalize()
    assert len(segments) == 1
    assert layout.total_model_bytes == segments[0].stat().st_size
    assert 1 <= len(layout.rate_bytes) <= 8
    assert layout.store_sha256 == source.manifest_sha256
    manifest = json.loads((directory.parent.parent.parent / "extents_manifest.json").read_bytes())
    assert directory.parent.parent.name == "generations"
    assert manifest["generation"] == directory.parent.name
    assert manifest["directory"] == f"generations/{directory.parent.name}/directory.bin"
    assert packer.segment_names == (f"bvt33-{layout.store_sha256}/tp1/rank-0/extents-000",)
    assert manifest["format"] == "bvt33_pair8k"
    assert manifest["store_sha256"] == layout.store_sha256
    params = TieredMoeOffloadParameters(enabled=True, offload_only=True, predictor_mode="none")
    identity = TieredMoeAttachment(params, cfg, packer).identity_fields()
    assert identity["tiered_moe_format"] == "bvt33_pair8k"
    assert identity["tiered_moe_store_sha256"] == source.manifest_sha256
    entries = list(struct.iter_unpack("<IIQQ", directory.read_bytes()))
    assert len(entries) == 2 * E
    pool = torch.frombuffer(bytearray(segments[0].read_bytes()), dtype=torch.uint8).clone()
    for i, layer in enumerate(layers):
        declared = declare_weights({"experts": layer}, components=("experts",))
        views = [tensor for _, _, tensor, _, _ in declared_views(declared)]
        assert {v.data_ptr() for v in views} == {
            v.data_ptr() for v in (layer.part_offsets, layer.rate_ids, *layer.row_scale_fp16)
        }
        attached = layer.prepare_pool(pool)
        assert len(attached) == 2
        records = entries[i * E:(i + 1) * E]
        for e, (seg, flags, offset, size) in enumerate(records):
            assert (seg, flags) == (0, 0)
            assert offset % 4096 == 0
            assert size == layout.rate_bytes[layout.class_ids[i * E + e]]
            layer.slot_words[2 * e] = offset // 4
        bind_part_offsets(layer.slot_words, layer.part_offsets, layer.bound_offsets)
        for half, payload in enumerate(_ranks(source, i)):
            runtime = trellismx_p8_attachment(attached[half]).runtime
            assert runtime.tp_rank == half
            for name in ("w1", "w2"):
                codes = getattr(runtime, f"{name}_codes")
                offsets = getattr(runtime, f"{name}_expert_offsets")
                assert codes.data_ptr() == pool.data_ptr()
                assert torch.equal(getattr(runtime, f"{name}_row_scales"), payload.tensors[f"{name}_row_scales"])
                original = payload.tensors[f"{name}_codes"]
                starts = payload.tensors[f"{name}_expert_offsets"].tolist() + [original.numel()]
                for e, base in enumerate(offsets.tolist()):
                    expected = original[starts[e]:starts[e + 1]]
                    assert torch.equal(codes[base:base + len(expected)], expected)
        layer.slot_words[::2].add_(2**32)
        bind_part_offsets(layer.slot_words, layer.part_offsets, layer.bound_offsets)
        first = trellismx_p8_attachment(attached[0]).runtime
        assert first.w1_expert_offsets.tolist() == [rec[2] + 2**34 for rec in records]

    limited = TieredMoeConfig(
        2, E, H, 2 * I, 2, tmp_path / "limited", max_host_pool_bytes=layout.total_model_bytes,
    )
    with pytest.raises(ValueError, match="host pool"):
        ingest_bvt33_layer(TieredExpertExtentPacker(limited), source, 0, swiglu_limit=10.0, device=CPU)
    assert not list(limited.extents_dir.iterdir())


@pytest.mark.parametrize("world", (1, 2))
@pytest.mark.parametrize("rate", (None, 3))
def test_planned_layout_matches_written_layers(tmp_path, world, rate):
    _sidecars(tmp_path, layers=2, rate=rate)
    source = _source(tmp_path, world=world, layers=2)
    ranks = (0, 1) if world == 1 else (1,)
    cfg = TieredMoeConfig(
        2, E, H, len(ranks) * I, 2, tmp_path / "extents", world_size=world, rank=ranks[-1] if world == 2 else 0,
    )
    packer = TieredExpertExtentPacker(cfg)
    layers = [ingest_bvt33_layer(packer, source, i, swiglu_limit=10.0, device=CPU) for i in range(2)]
    _, _, layout = packer.finalize()
    assert isinstance(layout, SizeClassLayout) and layout.format_id == "bvt33_pair8k"
    assert layout.num_classes == 1 if rate else layout.num_classes > 1
    for i, layer in enumerate(layers):
        payloads = [load_rank(source, i, r, H, I, E) for r in ranks]
        desc = pack_bvt33_tp2_to_tp1_extents(
            payloads, io.BytesIO(), store_sha256=source.manifest_sha256, class_bytes=layout.rate_bytes,
        )
        part = slice(i * E, (i + 1) * E)
        assert layout.class_ids[part] == desc.class_ids
        assert [list(row[part]) for row in layout.part_offsets] == desc.part_offsets.tolist()
        assert [list(row[part]) for row in layout.part_bytes] == desc.part_bytes.tolist()
        assert torch.equal(layer.part_offsets, desc.part_offsets)


@pytest.mark.parametrize("field", ("class_ids", "part_offsets"))
def test_ingest_rejects_a_layer_that_differs_from_the_plan(tmp_path, field):
    _sidecars(tmp_path)
    source = _source(tmp_path)
    cfg = TieredMoeConfig(1, E, H, 2 * I, 2, tmp_path / "extents")
    plan = _plan_layout(source, (0, 1), E, H, I, 0)
    if field == "class_ids":
        i = next(i for i in range(1, E) if plan.class_ids[i] > plan.class_ids[0])
        ids = list(plan.class_ids)
        ids[0], ids[i] = ids[i], ids[0]
        # Keep every projection inside its slot, so that only the ingest check can object.
        bad = dataclasses.replace(
            plan, class_ids=tuple(ids),
            part_offsets=tuple((k,) * E for k in range(4)), part_bytes=((1,) * E,) * 4,
        )
        match = "planned size classes"
    else:
        # W1 and W2 of each rank side by side instead of W1 of both ranks first.
        rows = [plan.part_bytes[k] for k in (0, 2, 1, 3)]
        ends = [0] * E
        offsets = []
        for row in rows:
            offsets.append(tuple(ends))
            ends = [a + b for a, b in zip(ends, row, strict=True)]
        bad = dataclasses.replace(plan, part_offsets=tuple(offsets), part_bytes=tuple(rows))
        match = "part offsets differ"
    packer = TieredExpertExtentPacker(cfg)
    if field == "class_ids":
        layer = OffloadedBvt33Layer.__new__(OffloadedBvt33Layer)
        object.__setattr__(layer, "layer", 0)
        with pytest.raises(ValueError, match=match):
            packer.ingest_bvt33_layer(0, bad, lambda _output: (layer, plan.class_ids))
    else:
        packer.bvt33_layout = bad
        with pytest.raises(ValueError, match=match):
            ingest_bvt33_layer(packer, source, 0, swiglu_limit=10.0, device=CPU)
    assert not packer.bvt33_layers


def test_zero_ranges_cover_live_pair8k_addresses():
    class _Runtime:
        def __getattr__(self, name):
            value = () if name == "prefill_wave_tensors" else torch.zeros((1,), dtype=torch.int64)
            setattr(self, name, value)
            return value

    layer = OffloadedBvt33Layer.__new__(OffloadedBvt33Layer)
    object.__setattr__(layer, "slot_words", torch.zeros((2 * E,), dtype=torch.int64))
    object.__setattr__(layer, "bound_offsets", torch.zeros((4, E), dtype=torch.int64))
    rt = _Runtime()
    rt.has_size_classes, rt.is_trellis_p8, rt.layer_scales = True, False, (layer,)
    ranges = TieredMoeRuntime.zero_ranges(rt)
    for tensor in (layer.slot_words, layer.bound_offsets):
        assert (tensor.data_ptr(), tensor.nbytes) in ranges


def test_only_offload_reads_the_rate_table(tmp_path):
    _sidecars(tmp_path, edit=lambda _meta, tensors: tensors.pop("w2_expert_rates"))
    for world in (1, 2):
        source = resolve_trellismx_source(tmp_path, world_size=world, num_layers=1)
        assert source.is_bvt33 and not source.bvt33_rates
        with pytest.raises(ValueError, match="PAIR8K requires only"):
            offload_source(source)
    assert offload_source(None) is None


def test_headers_without_a_table_digest_are_accepted(tmp_path):
    _sidecars(tmp_path, schema="bvt33-pair8k-e4m3-tp2.v1", edit=lambda meta, _: meta.pop("pair_lut_sha256"))
    source = _source(tmp_path)
    assert offload_source(source) is source
    assert [r.rank for r in _ranks(source)] == [0, 1]


def test_bvt33_does_not_shadow_existing_trellismx_sidecars(tmp_path):
    _sidecars(tmp_path, layers=1, tp=2)
    tp1_dir = tmp_path / "trellismx_tp1"
    tp1_dir.mkdir()
    save_file(
        {"dummy": torch.zeros((1,), dtype=torch.uint8)},
        str(tp1_dir / "layer-000-rank-0.safetensors"),
        metadata={"schema": "trellismx-tp1.v1", "tp_size": "1", "rank": "0", "layer": "0"},
    )
    resolved = resolve_trellismx_source(tmp_path, world_size=1, num_layers=1)
    assert resolved is not None and not resolved.is_bvt33 and resolved.root_dir == tp1_dir


@pytest.mark.parametrize(("partly_filled", "tokens", "pinned"), [(0, 6, False), (6, 3, False), (6, 6, True)])
def test_bvt33_partly_filled_capacity_keeps_per_route_decoding(partly_filled, tokens, pinned):
    from types import SimpleNamespace

    tuning = pytest.importorskip("b12x.moe._shared.p8.bvt33.tuning")
    layer = OffloadedBvt33Layer.__new__(OffloadedBvt33Layer)
    assert layer.launch_override(tokens) is None
    layer.bind_runtime(SimpleNamespace(config=SimpleNamespace(partly_filled_decode_tokens=partly_filled)))
    override = layer.launch_override(tokens)
    assert (override is not None) == pinned
    if pinned:
        query = tuning.Bvt33Query(
            backend=tuning.BVT33_BACKEND, package="test", options="test", num_experts=384, hidden_size=5120,
            intermediate_size=2304, top_k=6, num_tokens=tokens, tile_layout="hyb_n32k64",
        )
        tuning._validate_bvt33_config(query, override, None)
        assert override == tuning.BVT33_TUNING.default_config(query, None)


def test_bvt33_wait_and_bind_passes_part_offsets_by_keyword(monkeypatch):
    from types import SimpleNamespace
    import hyperflare_recipes.components.tiered_moe.experts as experts_mod
    from hyperflare_recipes.components.tiered_moe.packer import Bvt33SlabLayout, OffloadedBvt33Layer

    recorded: list[tuple[tuple[object, ...], dict[str, object]]] = []
    monkeypatch.setattr(experts_mod, "_op_demand_and_remap", lambda *a, **kw: None)
    monkeypatch.setattr(
        experts_mod,
        "_op_wait_and_bind_p8",
        lambda *a, **kw: recorded.append((a, kw)),
    )
    class _StubExperts:
        plan = "stub"
        binding = "stub_binding"

        def functional(self, **_kw):
            return None

        def __call__(self, *ca, **ckw):
            return torch.zeros((2, 64), dtype=torch.bfloat16)

    prepared: list[dict[str, object]] = []

    def prepare(*_args, **kwargs):
        prepared.append(kwargs)
        return _StubExperts()

    monkeypatch.setattr(experts_mod, "PreparedRoutedExperts", prepare)
    override = object()
    monkeypatch.setattr(OffloadedBvt33Layer, "launch_override", lambda _self, tokens: override if tokens == 2 else None)

    E = 8
    part_offsets = torch.zeros((4, E), dtype=torch.int64)
    bvt_lay = OffloadedBvt33Layer.__new__(OffloadedBvt33Layer)
    for k, v in {
        "slot_words": torch.zeros((2 * E,), dtype=torch.int64),
        "bound_offsets": torch.zeros((4, E), dtype=torch.int64),
        "part_offsets": part_offsets,
        "layer": 0,
    }.items():
        object.__setattr__(bvt_lay, k, v)
    bvt_layout = Bvt33SlabLayout.__new__(Bvt33SlabLayout)
    for k, v in {
        "atoms_per_expert": 0,
        "atom_bytes": 0,
        "sfb_aligned_bytes": 0,
        "i_atom": 0,
        "n64_repack": False,
    }.items():
        object.__setattr__(bvt_layout, k, v)
    cfg = SimpleNamespace(
        num_experts=E,
        hidden_size=64,
        intermediate_size=32,
        top_k=2,
        s_active_decode=E,
        s_active_prefill=E,
        s_active_max=E,
        max_decode_tokens=4,
        predictor_mode="none",
        router_score_code=0,
        max_bg_inflight=0,
    )
    rt = SimpleNamespace(
        config=cfg,
        layout=bvt_layout,
        stream_handle=0,
        is_trellis_p8=False,
        has_size_classes=True,
        is_bvt33=True,
        layer_scales=(bvt_lay,),
        bvt33_layer_experts=((object(), object()),),
        horizons_for_layer=lambda _l: (-1, -1),
        router_weights=(),
        router_biases=(),
        dir_meta=torch.zeros((16,), dtype=torch.int64),
        _state_reads=[],
        active_count=torch.zeros((1,), dtype=torch.int32),
        _active_reads=[],
        vram_slot_byte_off=torch.zeros((E,), dtype=torch.int64),
        expert_rate_all=torch.zeros((E,), dtype=torch.int32),
        rate_bytes=torch.zeros((1,), dtype=torch.int64),
        num_classes=1,
        feat_scratch=torch.zeros((1,), dtype=torch.int32),
        cache_dir="/tmp",
        device_pool=torch.zeros((16,), dtype=torch.uint8),
        trellis_unpack_scratch=None,
        ram_slot_byte_off=None,
    )
    x = torch.zeros((2, 64), dtype=torch.bfloat16)
    ids = torch.zeros((2, 2), dtype=torch.int32)
    wts = torch.ones((2, 2), dtype=torch.float32)
    out = torch.zeros((2, 64), dtype=torch.bfloat16)
    op = experts_mod.PreparedTieredRoutedExperts(
        x, rt, 0, ids, wts, out, session=None, name="bvt33_kw", workspace=None,
    )
    assert op.binding is None
    assert [kwargs["launch_override"] for kwargs in prepared] == [override, override]
    op._is_functional = True
    op(x, ids, wts)
    assert len(recorded) == 1
    args, kwargs = recorded[0]
    assert len(args) == 20
    assert args[14] is None  # device_pool slot must stay None, not receive part_offsets
    assert kwargs.get("part_offsets") is part_offsets


def test_bvt33_failed_and_concurrent_rebuild_preserves_published(tmp_path):
    _sidecars(tmp_path, layers=2)
    source = _source(tmp_path, layers=2)
    extents_root = tmp_path / "extents"
    cfg = TieredMoeConfig(2, E, H, 2 * I, 2, extents_root)

    packer1 = TieredExpertExtentPacker(cfg)
    for i in range(2):
        ingest_bvt33_layer(packer1, source, i, swiglu_limit=10.0, device=CPU)
    dir1, segs1, layout1 = packer1.finalize()
    pub_dir = dir1.parent.parent.parent
    top_manifest = pub_dir / "extents_manifest.json"
    orig_dir_bytes = dir1.read_bytes()
    orig_seg_bytes = segs1[0].read_bytes()
    orig_manifest_bytes = top_manifest.read_bytes()
    assert len(orig_seg_bytes) == layout1.total_model_bytes

    # Keep an active reader open on generation 1 while a second writer fails before writing.
    with segs1[0].open("rb") as reader_seg, dir1.open("rb") as reader_dir:
        packer_fail0 = TieredExpertExtentPacker(cfg)
        with pytest.raises(RuntimeError, match="boom before write"):
            packer_fail0.ingest_bvt33_layer(0, layout1, lambda _out: (_ for _ in ()).throw(RuntimeError("boom before write")))
        assert segs1[0].stat().st_size == len(orig_seg_bytes)
        assert reader_seg.read() == orig_seg_bytes
        assert reader_dir.read() == orig_dir_bytes
        assert top_manifest.read_bytes() == orig_manifest_bytes
        assert not list((pub_dir / "generations").glob(".staging-*"))

        # Fail after layer 0 (incomplete finalize).
        packer_fail1 = TieredExpertExtentPacker(cfg)
        ingest_bvt33_layer(packer_fail1, source, 0, swiglu_limit=10.0, device=CPU)
        with pytest.raises(ValueError, match="incomplete PAIR8K"):
            packer_fail1.finalize()
        assert segs1[0].read_bytes() == orig_seg_bytes
        assert dir1.read_bytes() == orig_dir_bytes
        assert top_manifest.read_bytes() == orig_manifest_bytes
        assert not list((pub_dir / "generations").glob(".staging-*"))

        # Concurrent valid rebuild publishes a new immutable generation without harming reader 1.
        packer2 = TieredExpertExtentPacker(cfg)
        for i in range(2):
            ingest_bvt33_layer(packer2, source, i, swiglu_limit=10.0, device=CPU)
        dir2, segs2, layout2 = packer2.finalize()
        assert dir2 != dir1 and segs2[0] != segs1[0]
        assert dir2.read_bytes() == orig_dir_bytes
        assert segs2[0].read_bytes() == orig_seg_bytes
        reader_seg.seek(0)
        assert reader_seg.read() == orig_seg_bytes
        new_manifest = json.loads(top_manifest.read_bytes())
        assert new_manifest["generation"] == dir2.parent.name
        assert new_manifest["directory"] == f"generations/{dir2.parent.name}/directory.bin"


def test_bvt33_payload_digest_rejects_code_gain_and_index_mutations(tmp_path):
    from safetensors import safe_open

    # 1. Mutating a code byte without updating index.json must fail before publication.
    d_code = tmp_path / "code_mut"
    folder = _sidecars(d_code, layers=1, tp=2)
    source = _source(d_code, world=1, layers=1)
    shard = folder / "layer-000-rank-0.safetensors"
    with safe_open(str(shard), framework="pt", device="cpu") as fh:
        meta = dict(fh.metadata() or {})
        tensors = {k: fh.get_tensor(k).clone() for k in fh.keys()}
    tensors["w1_codes"][0] = tensors["w1_codes"][0] ^ 0x01
    save_file(tensors, shard, metadata=meta)
    with pytest.raises(ValueError, match="digest mismatch"):
        load_rank(source, 0, 0, H, I, E)

    # 2. Mutating a finite FP16 row gain without updating index.json must fail before publication.
    d_gain = tmp_path / "gain_mut"
    folder_g = _sidecars(d_gain, layers=1, tp=2)
    source_g = _source(d_gain, world=1, layers=1)
    shard_g = folder_g / "layer-000-rank-1.safetensors"
    with safe_open(str(shard_g), framework="pt", device="cpu") as fh:
        meta_g = dict(fh.metadata() or {})
        tensors_g = {k: fh.get_tensor(k).clone() for k in fh.keys()}
    tensors_g["w2_row_scales"][0, 0] = (tensors_g["w2_row_scales"][0, 0].float() + 0.5).half()
    save_file(tensors_g, shard_g, metadata=meta_g)
    with pytest.raises(ValueError, match="digest mismatch"):
        load_rank(source_g, 0, 1, H, I, E)

    # 3. Deleting index.json after planning must fail before publication.
    d_del = tmp_path / "del_idx"
    folder_d = _sidecars(d_del, layers=1, tp=2)
    source_d = _source(d_del, world=1, layers=1)
    (folder_d / "index.json").unlink()
    with pytest.raises(ValueError, match="index.json was removed"):
        load_rank(source_d, 0, 0, H, I, E)

    # 4. Planning without index.json hashes shards directly and rejects post-plan edits.
    d_noidx = tmp_path / "no_idx"
    folder_n = _sidecars(d_noidx, layers=1, tp=2)
    (folder_n / "index.json").unlink()
    source_n = _source(d_noidx, world=1, layers=1)
    assert not source_n.bvt33_has_index
    assert load_rank(source_n, 0, 0, H, I, E).rank == 0
    shard_n = folder_n / "layer-000-rank-0.safetensors"
    with safe_open(str(shard_n), framework="pt", device="cpu") as fh:
        meta_n = dict(fh.metadata() or {})
        tensors_n = {k: fh.get_tensor(k).clone() for k in fh.keys()}
    tensors_n["w1_codes"][0] = tensors_n["w1_codes"][0] ^ 0x01
    save_file(tensors_n, shard_n, metadata=meta_n)
    with pytest.raises(ValueError, match="digest mismatch"):
        load_rank(source_n, 0, 0, H, I, E)


@pytest.mark.parametrize("weights", ["pair8k", "hyb_e4m3"])
def test_bvt33_sm120_tp1_eviction_rebind_matches_tp2_sum_and_prefill(tmp_path, weights, hyb_table, request):
    import os

    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires FLARE_RUN_CUDA_TESTS=1 on SM120")
    from b12x.moe.fused_moe.trellismx_p8 import trellismx_p8_attachment

    # Unequal gains between source ranks 0 and 1.
    def scale_rank1(_meta, tensors):
        tensors["w1_row_scales"] = (tensors["w1_row_scales"].float() * 0.65).half()
        tensors["w2_row_scales"] = (tensors["w2_row_scales"].float() * 1.45).half()

    if weights == "hyb_e4m3":
        request.getfixturevalue("_hyb_runtime")
    _sidecars(tmp_path, layers=1, tp=2, edit=scale_rank1, hyb_table=hyb_table if weights == "hyb_e4m3" else None)
    dev = torch.device("cuda")
    source_tp2 = _source(tmp_path, world=2, layers=1)
    res_r0 = trellismx_p8_attachment(
        load_ds41_trellis_experts(
            source_tp2, layer=0, rank=0, world_size=2, hidden_size=H,
            global_intermediate_size=2 * I, num_experts=E, top_k=6,
            swiglu_limit=10.0, device=dev,
        )
    ).runtime
    res_r1 = trellismx_p8_attachment(
        load_ds41_trellis_experts(
            source_tp2, layer=0, rank=1, world_size=2, hidden_size=H,
            global_intermediate_size=2 * I, num_experts=E, top_k=6,
            swiglu_limit=10.0, device=dev,
        )
    ).runtime

    source_tp1 = _source(tmp_path, world=1, layers=1)
    cfg = TieredMoeConfig(1, E, H, 2 * I, 6, tmp_path / "extents")
    packer = TieredExpertExtentPacker(cfg)
    layer = ingest_bvt33_layer(packer, source_tp1, 0, swiglu_limit=10.0, device=dev)
    directory, segments, layout = packer.finalize()
    entries = list(struct.iter_unpack("<IIQQ", directory.read_bytes()))
    seg_bytes = torch.frombuffer(bytearray(segments[0].read_bytes()), dtype=torch.uint8)
    slab_len = seg_bytes.numel()
    pool = torch.empty(2 * slab_len, dtype=torch.uint8, device=dev)
    pool[:slab_len].copy_(seg_bytes)
    pool[slab_len:].fill_(0xAA)

    for e, (_seg, _flags, offset, _size) in enumerate(entries):
        layer.slot_words[2 * e] = offset // 4
    bind_part_offsets(layer.slot_words, layer.part_offsets, layer.bound_offsets)
    attached = layer.prepare_pool(pool)
    tp1_r0 = trellismx_p8_attachment(attached[0]).runtime
    tp1_r1 = trellismx_p8_attachment(attached[1]).runtime

    # Compare real TP1 after eviction/rebinding (with poisoned old pool & poisoned scratch)
    # against sum of independently executed TP2 ranks across decode (M=1,16) and 4,096-token prefill.
    rng = torch.Generator().manual_seed(4109)
    scratch_bytes = max(
        tp1_r0.scratch_specs(dev, 4096)[0].nbytes,
        res_r0.scratch_specs(dev, 4096)[0].nbytes,
    )
    scratch = torch.empty(scratch_bytes, dtype=torch.uint8, device=dev)

    # Capture decode graph (M=16) and prefill graph (M=2048 chunk), then evict + relocate + poison old region.
    x_dec = torch.randn(16, H, generator=rng).bfloat16().cuda()
    ids_dec = torch.rand(16, E, generator=rng).topk(6).indices.int().cuda()
    w_dec = torch.randn(16, 6, generator=rng).softmax(-1).cuda()
    out_dec = torch.empty_like(x_dec)

    x_pf = torch.randn(4096, H, generator=rng).bfloat16().cuda()
    ids_pf = torch.rand(4096, E, generator=rng).topk(6).indices.int().cuda()
    w_pf = torch.randn(4096, 6, generator=rng).softmax(-1).cuda()
    out_pf = torch.empty_like(x_pf)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Warm up both regimes before capture.
        tp1_r0(x_dec, w_dec, ids_dec, out_dec, scratch=scratch)
        tp1_r1(x_dec, w_dec, ids_dec, out_dec, scratch=scratch, skip_zero_scatter=True)
        before_eviction = out_dec.clone()
        tp1_r0(x_pf[:2048], w_pf[:2048], ids_pf[:2048], out_pf[:2048], scratch=scratch)
        tp1_r1(x_pf[:2048], w_pf[:2048], ids_pf[:2048], out_pf[:2048], scratch=scratch, skip_zero_scatter=True)

        g_dec = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_dec, stream=stream):
            tp1_r0(x_dec, w_dec, ids_dec, out_dec, scratch=scratch)
            tp1_r1(x_dec, w_dec, ids_dec, out_dec, scratch=scratch, skip_zero_scatter=True)

        g_pf0 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_pf0, stream=stream):
            tp1_r0(x_pf[:2048], w_pf[:2048], ids_pf[:2048], out_pf[:2048], scratch=scratch)
            tp1_r1(x_pf[:2048], w_pf[:2048], ids_pf[:2048], out_pf[:2048], scratch=scratch, skip_zero_scatter=True)

        g_pf1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_pf1, stream=stream):
            tp1_r0(x_pf[2048:], w_pf[2048:], ids_pf[2048:], out_pf[2048:], scratch=scratch)
            tp1_r1(x_pf[2048:], w_pf[2048:], ids_pf[2048:], out_pf[2048:], scratch=scratch, skip_zero_scatter=True)

        # Simulate eviction & rebinding to the second half of the pool; poison old pool and scratch.
        pool[slab_len:].copy_(pool[:slab_len])
        pool[:slab_len].fill_(0xFF)
        layer.slot_words[::2].add_(slab_len // 4)
        bind_part_offsets(layer.slot_words, layer.part_offsets, layer.bound_offsets)

        # Alternate decode and chunked 4,096-token prefill graphs with poisoned scratch between launches.
        scratch.fill_(0xA5)
        out_dec.fill_(float("nan"))
        g_dec.replay()
        scratch.fill_(0x5A)
        out_pf.fill_(float("nan"))
        g_pf0.replay()
        scratch.fill_(0xC3)
        g_pf1.replay()
        scratch.fill_(0x3C)
        g_dec.replay()
    torch.cuda.current_stream().wait_stream(stream)

    # Independent resident TP2 sum reference.
    ref_dec = res_r0(x_dec, w_dec, ids_dec, scratch=scratch)
    res_r1(x_dec, w_dec, ids_dec, ref_dec, scratch=scratch, skip_zero_scatter=True)
    assert torch.isfinite(ref_dec).all()
    assert torch.equal(before_eviction, ref_dec)
    assert torch.equal(out_dec, ref_dec)

    # The prefill kernels group each expert's tokens per call, so use the captured call sizes.
    ref_pf = torch.empty_like(x_pf)
    for part in (slice(0, 2048), slice(2048, 4096)):
        res_r0(x_pf[part], w_pf[part], ids_pf[part], ref_pf[part], scratch=scratch)
        res_r1(x_pf[part], w_pf[part], ids_pf[part], ref_pf[part], scratch=scratch, skip_zero_scatter=True)
    assert torch.isfinite(ref_pf).all()
    # Decode is bitwise repeatable. Prefill adds routes with FP32 atomics in any order, so bound each token's error:
    # bytes from a wrong expert or slot change a token far more than this.
    error = (out_pf.float() - ref_pf.float()).norm(dim=1) / ref_pf.float().norm(dim=1)
    assert error.max() < 0.01, (error.max(), error.argmax())


@pytest.mark.parametrize("weights", ["pair8k", "hyb_e4m3"])
def test_bvt33_sm120_prepared_tiered_small_pool_replacement_and_bf16_sum(tmp_path, weights, hyb_table, request):
    """Exercise real PreparedTieredRoutedExperts small-pool eviction, reload, and separate-BF16 TP1 sum."""
    import os
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeRuntime
    from tests.components.test_tiered_moe_offload_cuda import _VarRateHostTransferWorker

    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires FLARE_RUN_CUDA_TESTS=1 on SM120")
    from b12x.moe.fused_moe.trellismx_p8 import trellismx_p8_attachment

    # Unequal gains between source ranks 0 and 1.
    def scale_rank1(_meta, tensors):
        tensors["w1_row_scales"] = (tensors["w1_row_scales"].float() * 0.65).half()
        tensors["w2_row_scales"] = (tensors["w2_row_scales"].float() * 1.45).half()

    if weights == "hyb_e4m3":
        request.getfixturevalue("_hyb_runtime")
    _sidecars(tmp_path, layers=1, tp=2, edit=scale_rank1, hyb_table=hyb_table if weights == "hyb_e4m3" else None)
    dev = torch.device("cuda:0")
    source_tp2 = _source(tmp_path, world=2, layers=1)
    res_r0 = trellismx_p8_attachment(
        load_ds41_trellis_experts(
            source_tp2, layer=0, rank=0, world_size=2, hidden_size=H,
            global_intermediate_size=2 * I, num_experts=E, top_k=6,
            swiglu_limit=10.0, device=dev,
        )
    ).runtime
    res_r1 = trellismx_p8_attachment(
        load_ds41_trellis_experts(
            source_tp2, layer=0, rank=1, world_size=2, hidden_size=H,
            global_intermediate_size=2 * I, num_experts=E, top_k=6,
            swiglu_limit=10.0, device=dev,
        )
    ).runtime

    source_tp1 = _source(tmp_path, world=1, layers=1)
    min_bypass = 6
    cfg = TieredMoeConfig(
        num_layers=1,
        num_experts=E,
        hidden_size=H,
        intermediate_size=2 * I,
        top_k=6,
        extents_dir=tmp_path / "extents_rt",
        predictor_mode="none",
        s_active_decode=min_bypass,
        s_active_prefill=min_bypass,
        max_decode_tokens=2,
    )
    packer = TieredExpertExtentPacker(cfg)
    ingest_bvt33_layer(packer, source_tp1, 0, swiglu_limit=10.0, device=dev)
    packer.finalize()

    routers = (torch.randn((E, H), dtype=torch.bfloat16, device=dev) * 0.05,)
    biases = (torch.zeros((E,), dtype=torch.float32, device=dev),)
    rt = TieredMoeRuntime(
        cfg,
        packer,
        router_weights=routers,
        router_biases=biases,
        device=dev,
        kernel_cache=tmp_path / "kcache",
        core_storage=None,
    )
    assert rt.has_size_classes

    seg_raw = [seg.read_bytes() for seg in rt.seg_paths]
    dir_raw = rt.dir_path.read_bytes()
    disk_extents = []
    for idx in range(E):
        seg_idx, _flags, off, nb = struct.unpack_from("<IIQQ", dir_raw, idx * 24)
        disk_extents.append(torch.frombuffer(bytearray(seg_raw[seg_idx][off : off + nb]), dtype=torch.uint8))
    total_model_bytes = sum(int(t.numel()) for t in disk_extents)

    # Size the VRAM pool to hold bypass slots plus roughly half the model so eviction is forced.
    max_slab = int(rt.layout.max_slab_bytes)
    persistent_budget = sum(int(t.numel()) for t in disk_extents[: max(2, E // 2)])
    small_pool_bytes = ((min_bypass * max_slab + persistent_budget + 4095) // 4096) * 4096
    # A pool that holds the whole model keeps every expert resident and evicts nothing.
    # A large layer gets only part of its size during preparation, so stay inside that too.
    flat_pool = rt.device_pool.view(-1)
    small_pool_bytes = min(small_pool_bytes, total_model_bytes - 4096, flat_pool.numel() - 4096)
    assert small_pool_bytes < flat_pool.numel(), (small_pool_bytes, flat_pool.numel())
    small_pool = flat_pool[:small_pool_bytes]
    assert small_pool.data_ptr() == flat_pool.data_ptr()

    worker = _VarRateHostTransferWorker(
        control=rt.control_region,
        device_pool=small_pool,
        device_completions=rt.device_completions,
        disk_extents=disk_extents,
        host_pool_bytes=total_model_bytes,
        ring_capacity=cfg.ring_capacity,
        completion_slots=cfg.completion_slots,
        use_device_completions=True,
    )
    compute_stream = torch.cuda.Stream(device=dev)
    worker.start()
    try:
        compute_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(compute_stream):
            rt.mod.tiered_moe_init_varrate(
                rt.control_tensor, rt.device_completions, rt.dir_meta,
                rt.layer_weights, rt.priority_order,
                rt.expert_rate_all, rt.rate_bytes,
                rt.vram_slot_byte_off, rt.ram_slot_byte_off,
                rt.vram_slot, rt.ram_slot,
                rt.inflight_slot, rt.inflight_is_bypass, rt.inflight_comp, rt.inflight_cookie,
                rt.ram_inflight_slot, rt.ram_inflight_comp, rt.ram_inflight_cookie,
                rt.admit_score,
                rt.vram_owner, rt.vram_last_use, rt.vram_pin_step, rt.vram_slot_comp, rt.vram_slot_cookie,
                rt.ram_owner, rt.ram_last_use, rt.ram_slot_comp, rt.ram_slot_cookie,
                rt.init_status,
                1, E, rt.num_classes, rt.max_vram_slots, rt.max_ram_slots,
                min_bypass, min_bypass,
                rt.vram_slot_n_cmds, rt.ram_slot_n_cmds,
                rt.inflight_n_cmds, rt.ram_inflight_n_cmds,
                rt.ram_slot_format, rt.vram_slot_needs_unpack,
                rt.device_pool, rt.trellis_unpack_scratch,
                rt.atoms_per_expert, H, 1,
                rt.comp_slot_expected,
            )
        compute_stream.synchronize()
        worker.wait_idle(timeout_s=60.0)  # every expert is read once here
        assert int(rt.init_status.item()) == 0

        v_init = rt.vram_slot.cpu().tolist()
        r_init = rt.ram_slot.cpu().tolist()
        rates = rt.expert_rate_all.cpu().tolist()
        residents = [e for e, s in enumerate(v_init) if s >= 0]
        cold = [e for e, s in enumerate(v_init) if s < 0]
        assert residents and cold, (v_init, small_pool_bytes)
        assert all(r_init[e] >= 0 for e in range(E)), r_init

        # Find a cold expert whose size class also has at least one initial resident.
        target_cold = next(e for e in cold if any(rates[r] == rates[e] for r in residents))
        same_class_res = [r for r in residents if rates[r] == rates[target_cold]]
        assert same_class_res

        rng = torch.Generator().manual_seed(9604)
        x_dec = torch.randn(1, H, generator=rng).bfloat16().cuda()
        # Pick 6 distinct experts for token 0; keep room to swap target_cold / victim in position 0.
        other_five = [e for e in residents if e != same_class_res[0]][:5]
        while len(other_five) < 5:
            cand = next(e for e in range(E) if e != target_cold and e not in same_class_res and e not in other_five)
            other_five.append(cand)
        ids_buf = torch.tensor([[target_cold, *other_five]], dtype=torch.int32, device=dev)
        wts_buf = torch.randn(1, 6, generator=rng).softmax(-1).cuda()
        out_buf = torch.empty_like(x_dec)

        with RecordedPreparationSession(
            device=dev,
            checkpoint="bvt33-small-pool-replace",
            workload_schema="bvt33-offload",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(dev)
            session.register_scratch(arena)
            off_op = PreparedRoutedExperts(
                x_dec,
                rt.layer_scales[0],
                ids_buf,
                wts_buf,
                out_buf,
                session=session,
                name="bvt33_off_l0",
                workspace=arena,
            ).functional(session=session)
            assert getattr(off_op, "_is_tiered_routed_experts", False)
            session.tune(show_progress=False)
            session.freeze()

            ref_scratch = torch.empty(
                max(res_r0.scratch_specs(dev, 16)[0].nbytes, res_r1.scratch_specs(dev, 16)[0].nbytes),
                dtype=torch.uint8,
                device=dev,
            )

            def _separate_bf16_ref(x_in, ids_in, wts_in):
                y0 = res_r0(x_in, wts_in, ids_in, scratch=ref_scratch)
                y1 = res_r1(x_in, wts_in, ids_in, scratch=ref_scratch)
                return y0 + y1

            # Warmup capture graph using a resident-only route so initial owner map stays intact.
            ids_buf.copy_(torch.tensor([[same_class_res[0], *other_five]], dtype=torch.int32, device=dev))
            compute_stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(compute_stream):
                y_warm = off_op(x_dec, ids_buf, wts_buf)
            compute_stream.synchronize()
            worker.wait_idle()
            assert torch.isfinite(y_warm).all()
            assert torch.equal(y_warm, _separate_bf16_ref(x_dec, ids_buf, wts_buf))

            out_cap = torch.empty_like(x_dec)
            g_dec = torch.cuda.CUDAGraph()
            with torch.cuda.stream(compute_stream):
                with torch.cuda.graph(g_dec, stream=compute_stream):
                    out_cap.copy_(off_op(x_dec, ids_buf, wts_buf))
            compute_stream.synchronize()
            worker.wait_idle()

            owner_before = rt.vram_owner.cpu().tolist()
            vslot_before = rt.vram_slot.cpu().tolist()

            # Replay 1 & 2: demand target_cold repeatedly until admitted, forcing real VRAM replacement.
            ids_buf.copy_(torch.tensor([[target_cold, *other_five]], dtype=torch.int32, device=dev))
            ref_cold = _separate_bf16_ref(x_dec, ids_buf, wts_buf)
            evicted = []
            for _ in range(16):
                out_cap.fill_(float("nan"))
                compute_stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(compute_stream):
                    g_dec.replay()
                compute_stream.synchronize()
                worker.wait_idle()
                assert torch.equal(out_cap, ref_cold)
                vslot_now = rt.vram_slot.cpu().tolist()
                evicted = [e for e in residents if vslot_before[e] >= 0 and vslot_now[e] < 0]
                if vslot_now[target_cold] >= 0 and evicted:
                    break

            owner_after_evict = rt.vram_owner.cpu().tolist()
            vslot_after_evict = rt.vram_slot.cpu().tolist()
            assert owner_after_evict != owner_before, "expected vram_owner to change after replacement"
            assert vslot_after_evict[target_cold] >= 0, (target_cold, vslot_after_evict)
            assert evicted, (vslot_before, vslot_after_evict)
            victim = evicted[0]

            # Replay 3+: demand the displaced victim expert until reloaded from RAM back into VRAM.
            ids_buf.copy_(torch.tensor([[victim, *other_five]], dtype=torch.int32, device=dev))
            ref_victim = _separate_bf16_ref(x_dec, ids_buf, wts_buf)
            reloaded = False
            for _ in range(16):
                out_cap.fill_(float("nan"))
                compute_stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(compute_stream):
                    g_dec.replay()
                compute_stream.synchronize()
                worker.wait_idle()
                assert torch.equal(out_cap, ref_victim)
                if int(rt.vram_slot[victim].item()) >= 0:
                    reloaded = True
                    break

            assert reloaded, f"displaced expert {victim} did not reload into VRAM"
            assert rt.vram_owner.cpu().tolist() != owner_after_evict
    finally:
        worker.stop()


def test_hyb_tp2_sidecar_reaches_the_live_pool_on_one_gpu(tmp_path, hyb_table, _hyb_runtime):
    from b12x.moe.fused_moe.trellismx_p8 import trellismx_p8_attachment

    _sidecars(tmp_path, layers=2, hyb_table=hyb_table)
    source = _source(tmp_path, layers=2)
    assert source.bvt33_format == "bvt4_hyb_e4m3" and source.needs_tp2_to_tp1_merge
    assert source.predictor_model_tag == "deepseek41-bvt4-hyb-e4m3"
    cfg = TieredMoeConfig(2, E, H, 2 * I, 2, tmp_path / "extents")
    packer = TieredExpertExtentPacker(cfg)
    layers = [ingest_bvt33_layer(packer, source, i, swiglu_limit=10.0, device=CPU) for i in range(2)]
    directory, segments, layout = packer.finalize()
    assert layout.format_id == "bvt4_hyb_e4m3" and 1 <= layout.num_classes <= 8
    params = TieredMoeOffloadParameters(enabled=True, offload_only=True, predictor_mode="none")
    assert TieredMoeAttachment(params, cfg, packer).identity_fields()["tiered_moe_format"] == "bvt4_hyb_e4m3"
    entries = list(struct.iter_unpack("<IIQQ", directory.read_bytes()))
    pool = torch.frombuffer(bytearray(segments[0].read_bytes()), dtype=torch.uint8).clone()
    for i, layer in enumerate(layers):
        attached = layer.prepare_pool(pool)
        for e, (_seg, _flags, offset, _size) in enumerate(entries[i * E:(i + 1) * E]):
            layer.slot_words[2 * e] = offset // 4
        bind_part_offsets(layer.slot_words, layer.part_offsets, layer.bound_offsets)
        for half, payload in enumerate(_ranks(source, i)):
            runtime = trellismx_p8_attachment(attached[half]).runtime
            assert (runtime.tile_layout, runtime.sign_xor_mode) == ("hyb_n32k64", "hash_msb_d2")
            assert runtime.rate_s_bits == (11, 11, 11, 10, 9, 8)
            assert runtime.codebook_lut_sha256 == hashlib.sha256(hyb_table.numpy().tobytes()).hexdigest()
            for name, blocks in (("w1", 64), ("w2", 32)):
                rates = payload.tensors[f"{name}_expert_rates"].tolist()
                assert 0 in rates
                starts = payload.tensors[f"{name}_expert_offsets"].tolist()
                for e, base in enumerate(getattr(runtime, f"{name}_expert_offsets").tolist()):
                    nbytes = blocks * HYB_BLOCK_BYTES[rates[e]]
                    expected = payload.tensors[f"{name}_codes"][starts[e]:starts[e] + nbytes]
                    assert torch.equal(pool[base:base + nbytes], expected)


@pytest.mark.parametrize("field,value", [
    ("tile_layout", "n16k128"), ("sign_xor_mode", "pair_msb"), ("codec_contract", "bvt_v5"),
    ("rate_k_step", "4,5,6,7,8,9"), ("rate_ids", ""), ("w2_output_h512_fused", "1"), ("tp_size", "1"),
])
def test_hyb_header_is_checked_before_packing(tmp_path, hyb_table, field, value):
    _sidecars(tmp_path, hyb_table=hyb_table, edit=lambda meta, _: meta.update({field: value}))
    with pytest.raises(ValueError, match="HYB-E4M3"):
        _source(tmp_path)


def test_hyb_needs_the_published_table_in_every_shard(tmp_path, hyb_table, _hyb_runtime):
    _sidecars(tmp_path / "none", hyb_table=hyb_table, edit=lambda _, tensors: tensors.pop("pair8k_lut_u16"))
    with pytest.raises(ValueError, match="requires its pair table"):
        _source(tmp_path / "none")
    _sidecars(tmp_path / "other", hyb_table=hyb_table, edit=lambda _, tensors: tensors.update(
        pair8k_lut_u16=tensors["pair8k_lut_u16"].flip(0),
    ))
    with pytest.raises(ValueError, match="noncanonical HYB-E4M3"):
        _ranks(_source(tmp_path / "other"))


def test_formats_with_equal_bytes_have_different_store_identities(hyb_table):
    fmt = bvt33_offload._FORMATS[HYB_E4M3.format_id]
    assert store_identity(b"i", b"r") != store_identity(b"i", b"r", fmt)


def test_runtime_metadata_writes_integer_lists_as_json():
    meta = runtime_metadata({"rate_ids": "0,1,3", "rate_k_step": "[3,4]", "rate_s_bits": "", "rank": "0"})
    assert meta == {"rate_ids": "[0,1,3]", "rate_k_step": "[3,4]", "rate_s_bits": "", "rank": "0"}
