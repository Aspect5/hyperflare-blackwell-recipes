# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Test the two-atom BVT33 offload table, route expansion and live pool rebinding."""

import os

import pytest
import torch

from b12x.moe import fused_moe
from b12x.preparation import DeviceIdentity
from hyperflare_recipes.components.bvt_moe import get_bvt33_external_runtime_classes
from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.components.tiered_moe.experts import _bvt33_atom_routes
from hyperflare_recipes.components.tiered_moe.packer import (
    BVT33_N32K64_RATE_IDS,
    BVT33_N32K64_RATE_K_STEP,
    Bvt33SlabLayout,
    OffloadedBvt33Layer,
    TieredMoeConfig,
    bvt33_rate_w1_w2_bytes,
)
from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeRuntime, _bvt33_pool_tables
from ignition.preparation.tuning import RecordedPreparationSession


def _pool_tables(n, device, atoms=2):
    hidden, inter = 512, 128
    one, two = bvt33_rate_w1_w2_bytes(hidden, inter, 3, 3, gated=True)
    atom_size = one + two
    size = atoms * atom_size
    layout = Bvt33SlabLayout(
        rate_classes=((3, 3),), rate_w1_bytes=(one,), rate_w2_bytes=(two,),
        rate_atom_bytes=(atom_size,), rate_bytes=(size,), max_slab_bytes=size,
        total_model_bytes=n * size, atoms_per_expert=atoms, atom_intermediate_size=inter,
    )
    meta = {
        "codec_contract": "bvt_pair_e4m3_v1", "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2", "gated": "1", "activation": "silu",
        "apply_h128_in": "1", "apply_h128_mid": "1", "tp_size": "2",
        "rate_ids": str(list(BVT33_N32K64_RATE_IDS)),
        "rate_k_step": str(list(BVT33_N32K64_RATE_K_STEP)),
    }
    g = torch.Generator().manual_seed(937)
    pool = torch.randint(0, 256, (n * size,), dtype=torch.uint8, generator=g).to(device)
    rates = torch.full((n,), 3, dtype=torch.uint8, device=device)
    # Use finite E4M3 pairs and different scale values for every atom and expert.
    lut = torch.randn(4096, 2, generator=g).to(torch.float8_e4m3fn).view(torch.uint16).flatten().to(device)
    layer = OffloadedBvt33Layer(
        w1_expert_rates=rates, w2_expert_rates=rates, expert_rate_cls=torch.zeros_like(rates),
        w1_row_scales_atoms=(torch.rand(atoms, n, inter * 2, generator=g) * 0.04).half().to(device),
        w2_row_scales_atoms=(torch.rand(atoms, n, hidden, generator=g) * 0.07).half().to(device),
        lut_u16=lut, rate_classes=layout.rate_classes, rate_w1_bytes=(one,),
        rate_atom_bytes=(atom_size,), bvt_meta=meta, atoms_per_expert=atoms, num_experts=n,
        hidden_size=hidden, intermediate_size=atoms * inter, global_intermediate_size=2 * inter,
        top_k=6, swiglu_limit=7.0, layer=0,
    )
    native, _, _ = get_bvt33_external_runtime_classes()
    separate, both = _bvt33_pool_tables(layer, layout, pool, meta, native)
    for index, atom in enumerate(separate):
        starts = torch.arange(n, dtype=torch.int64, device=device) * size + index * atom_size
        atom.w1_expert_offsets.copy_(starts)
        atom.w2_expert_offsets.copy_(starts + one)
    return separate, both, layer, layout


def _pool(n, device, atoms=2):
    return _pool_tables(n, device, atoms)[:2]


def _inputs(n, rows, device):
    g = torch.Generator().manual_seed(42 + rows)
    x = (torch.randn(rows, 512, generator=g) * 0.25).bfloat16()
    ids = torch.rand(rows, n, generator=g).topk(6).indices.int()
    ids[0] = torch.tensor([n - 1, 0, 1, 2, 3, -1])
    weights = torch.rand(rows, 6, generator=g).softmax(-1)
    return x.to(device), ids.to(device), weights.to(device)


def test_joined_atom_routes_preserve_weights_and_inactive_ids():
    ids = torch.tensor([[0, 383, -1], [12, 12, -1]], dtype=torch.int32)
    weights = torch.tensor([[0.5, 0.25, 0.0], [0.125, 0.875, 0.0]])
    first, second = _bvt33_atom_routes(ids, weights, 384)
    assert first.dtype == ids.dtype and second.dtype == weights.dtype
    assert first.tolist() == [[0, 383, -1, 384, 767, -1], [12, 12, -1, 396, 396, -1]]
    assert torch.equal(second[:, :3], weights) and torch.equal(second[:, 3:], weights)


def test_bvt33_atom_views_follow_the_live_pool():
    halves, both = _pool(384, torch.device("cpu"))
    assert both is not None
    assert both.experts == 768 and both.topk == 12
    for k, atom in enumerate(halves):
        for matrix in ("w1", "w2"):
            assert getattr(atom, f"{matrix}_codes").data_ptr() == getattr(both, f"{matrix}_codes").data_ptr()
            for name in ("row_scales", "expert_rates", "expert_offsets"):
                part = getattr(atom, f"{matrix}_{name}")
                span = getattr(both, f"{matrix}_{name}").chunk(2)[k]
                assert torch.equal(part, span)
                if name != "expert_rates":
                    assert part.data_ptr() == span.data_ptr()
            offsets = getattr(atom, f"{matrix}_expert_offsets")
            offsets[-1] = (65 << 30) + 128 * k
            assert getattr(both, f"{matrix}_expert_offsets")[384 * (k + 1) - 1] == offsets[-1]
    single, other = _pool(16, torch.device("cpu"), atoms=1)
    assert len(single) == 1 and other is None


def test_bvt33_joined_precision_at_preparation():
    _, both = _pool(384, torch.device("cpu"))
    _, _, attach = get_bvt33_external_runtime_classes()
    experts = attach(both, top_k=12, global_intermediate_size=256)
    card = DeviceIdentity(vendor="nvidia", compute_capability=(12, 0), sm_count=188, product_name="gb202")
    for rows in (*range(1, 9), 16):
        plan = fused_moe.plan_execution(
            experts=experts,
            capacity=fused_moe.ExecutionCapacity(
                max_tokens=rows, top_k=12, route_num_experts=0, warmup_token_counts=(),
            ),
        )
        assert plan.query.regime0_max_r == 96 and plan.query.num_experts == 768
        assert plan.query.joined_half_topk == 6
        arms = {config.arm for _, config in plan.contract.choices(plan.query, card)}
        assert plan.contract.default_config(plan.query, card).arm in arms
        if rows <= 8:
            assert arms == {"dec_n16"}
        else:
            assert arms <= {"m16_8w", "m16_4w"}


def _tiered_pool():
    atoms, joined, layer, layout = _pool_tables(32, torch.device("cpu"))
    _, multi, attach = get_bvt33_external_runtime_classes()
    physical = multi(atoms=atoms, tp_rank=0, world_size=1)
    physical.bind_external_stream_pool(atoms[0].w1_codes)
    layer.bind_bvt33_runtime(physical, {})
    rt = TieredMoeRuntime.__new__(TieredMoeRuntime)
    rt.stream_handle = 0
    rt.layout, rt.layer_scales = layout, (layer,)
    rt.is_bvt33 = rt.is_varrate = True
    rt.k_dma, rt.k_nvme = 2, 4
    rt.router_weights = rt.router_biases = ()
    rt.bvt33_layer_experts = (attach(physical, top_k=6, global_intermediate_size=256),)
    rt.bvt33_joined_experts = (
        attach(joined, top_k=12, global_intermediate_size=256) if joined is not None else None,
    )
    layer.bind_runtime(rt)
    return rt, layer


def test_tiered_bvt33_prepares_one_pass_within_the_active_list(tmp_path):
    rt, layer = _tiered_pool()
    session = RecordedPreparationSession(
        device="cpu", checkpoint="synthetic", workload_schema="bvt33", numerical_policy="bf16",
    )
    # The small graph needs six physical slots per row even when the expert plan
    # addresses twelve atom routes. Wider graphs keep the decode capacity.
    for rows, decode, prefill, tiled in (
        (1, 6, 6, False), (2, 6, 12, False), (3, 6, 18, False), (4, 6, 24, False),
        (4, 6, 23, True), (5, 6, 32, True), (5, 32, 32, False), (8, 48, 48, False),
    ):
        rt.config = TieredMoeConfig(1, 32, 512, 256, 6, tmp_path, s_active_decode=decode, s_active_prefill=prefill)
        x, ids, weights = _inputs(32, rows, "cpu")
        op = PreparedRoutedExperts(
            x, layer, ids, weights, torch.empty_like(x), session=session, name=f"experts.{rows}.{decode}.{prefill}",
        )
        assert op.is_tiled_prefill is tiled
        assert op.s_active <= rt.config.s_active_max
        if not tiled:
            assert op.s_active >= min(32, 6 * rows)
        use_both = rt.bvt33_joined_experts[0] is not None and rows <= 4 and not tiled
        assert op.plan.query.top_k == (12 if use_both else 6)
        assert op.plan.query.num_experts == (64 if use_both else 32)
        assert op.staged.experts is (rt.bvt33_joined_experts if use_both else rt.bvt33_layer_experts)[0]
        if use_both:
            assert op.plan.query.joined_half_topk == 6


@pytest.mark.parametrize("mode", ["direct", "learned", "none"])
def test_tiered_bvt33_decode_graphs(tmp_path, mode):
    """Trace the actual demand, predictor, binding and b12x operators with one live row."""
    from torch.fx.experimental.proxy_tensor import make_fx

    rt, layer = _tiered_pool()
    rt.router_weights = tuple(torch.empty(32, 512, dtype=torch.bfloat16) for _ in range(5))
    rt.cache_dir = str(tmp_path)
    rt.has_ctx_predictor = False
    rt.layer_pred_weights = {}
    rt.dir_meta = torch.zeros(64, dtype=torch.int64)
    rt.active_count = torch.zeros(1, dtype=torch.int32)
    rt.feat_scratch = torch.empty(32, dtype=torch.bfloat16)
    rt._active_reads = [torch.zeros(64, dtype=torch.int32) for _ in range(5)]
    rt._state_reads = [torch.zeros(64, dtype=torch.int32) for _ in range(28)]
    rt._pred_reads = [torch.zeros(32) for _ in range(5)]
    rt.vram_slot_byte_off = torch.arange(32, dtype=torch.int64)
    rt.ram_slot_byte_off = rt.vram_slot_byte_off.clone()
    rt.expert_rate_all = torch.zeros(160, dtype=torch.int32)
    rt.rate_bytes = torch.tensor(rt.layout.rate_bytes)
    rt.rate_w1_bytes = torch.tensor(rt.layout.rate_w1_bytes)
    rt.rate_atom_bytes = torch.tensor(rt.layout.rate_atom_bytes)
    rt.num_rates = 1
    session = RecordedPreparationSession(
        device="cpu", checkpoint="synthetic", workload_schema="bvt33", numerical_policy="bf16",
    )
    rt.config = TieredMoeConfig(
        5, 32, 512, 256, 6, tmp_path, s_active_decode=64, s_active_prefill=64,
        predictor_mode=mode, predictor_weights_path=tmp_path / "pred" if mode == "learned" else None,
    )
    flare = torch.ops.flare
    wait = flare.tiered_moe_wait_and_bind_bvt33.default
    for rows in (1, 2, 3, 4, 5, 8, 9):
        x, ids, weights = _inputs(32, rows, "cpu")
        op = PreparedRoutedExperts(
            x, layer, ids, weights, torch.empty_like(x), session=session, name=f"experts.{rows}",
        ).functional(session=session)
        # Fake execution needs the output and scratch layouts, without tuning a CUDA plan.
        op.staged.workspace_nbytes = 256
        op.staged.scale_layouts = ()
        op.staged.scale_inputs = []
        op.staged.supports_preinit_scatter = True

        def forward(x, ids, weights, valid):
            return op(x, ids, weights, num_valid_tokens=valid)

        graph = make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=True)(
            x, ids, weights, torch.tensor([1], dtype=torch.int32),
        )
        # b12x registers the operator when the first expert plan loads its binding.
        moe = torch.ops.b12x.prepared_moe_out.default
        calls = [n.target for n in graph.graph.nodes if getattr(n.target, "namespace", None) in ("flare", "b12x")]
        expected = [flare.tiered_moe_demand_and_remap.default]
        predict = mode != "none" and 4 < rows <= 8
        if predict:
            expected.append(flare.tiered_moe_fork_direct_prefetch.default if mode == "direct"
                            else flare.tiered_moe_fork_predict_shadow_recur_handle.default)
        if rows > 4:
            expected.extend([flare.tiered_moe_bind_bvt33_hits.default, moe])
        expected.extend([wait, moe])
        if predict:
            expected.append(flare.tiered_moe_join_predict.default)
        assert calls == expected


def _require_sm120():
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1 and CUDA")
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")


def _check_sum(out, parts):
    # Both halves and the combined output round to BF16. Include the additional
    # variation from splitting the first projection across a different number of CTAs.
    a, b = (t.float() for t in parts)
    c = out.float()
    assert all(torch.isfinite(v).all() for v in (a, b, c))
    assert a.abs().max() > 0 and b.abs().max() > 0
    scale = torch.maximum(a.abs().max(), b.abs().max())
    error = (c - a - b).abs()
    bound = (a.abs() + b.abs() + c.abs()) * (2 ** -8) + 1e-4 * scale
    assert (error <= bound).all(), (int((error > bound).sum()), float((error / bound).max()))


@pytest.mark.parametrize("n,rows", [(16, m) for m in (1, 2, 3, 4, 5, 6, 8, 16)] + [(384, m) for m in (3, 5, 8, 16)])
def test_bvt33_joined_sum(n, rows):
    _require_sm120()
    device = torch.device("cuda", 0)
    halves, both = _pool(n, device)
    x, ids, weights = _inputs(n, rows, device)
    wide, repeated = _bvt33_atom_routes(ids, weights, n)
    scratch = torch.empty(
        max(r.scratch_specs(device, rows)[0].nbytes for r in (*halves, both)), dtype=torch.uint8, device=device,
    )
    parts = [r(x, weights, ids, scratch=scratch, skip_negative_offsets=True).clone() for r in halves]
    outputs = []
    for poison in (0xA5, 0x3C):
        scratch.fill_(poison)
        outputs.append(both(x, repeated, wide, scratch=scratch, skip_negative_offsets=True).clone())
    _check_sum(outputs[0], parts)
    assert torch.equal(*outputs)


@pytest.mark.parametrize("rows", [3, 16])
def test_bvt33_joined_slot_replacement(rows):
    _require_sm120()
    device = torch.device("cuda", 0)
    n = 384
    halves, both = _pool(n, device)
    x, ids, weights = _inputs(n, rows, device)
    wide, repeated = _bvt33_atom_routes(ids, weights, n)
    scratch = torch.empty(
        max(r.scratch_specs(device, rows)[0].nbytes for r in (*halves, both)), dtype=torch.uint8, device=device,
    )

    def run():
        out = both(x, repeated, wide, scratch=scratch, skip_negative_offsets=True).clone()
        parts = [r(x, weights, ids, scratch=scratch, skip_negative_offsets=True).clone() for r in halves]
        _check_sum(out, parts)
        return out

    base = run()
    offsets = [getattr(r, f"{m}_expert_offsets") for r in halves for m in ("w1", "w2")]
    original = [o.clone() for o in offsets]
    for o in offsets:
        o[n - 1] = -1
    miss = run()
    assert not torch.equal(miss, base)
    for o in offsets:
        o[n - 1] = o[n - 2]
    rebound = run()
    assert not torch.equal(rebound, miss) and not torch.equal(rebound, base)
    for o, saved in zip(offsets, original, strict=True):
        o.copy_(saved)
    assert torch.equal(run(), base)
    for o in offsets:
        o.fill_(-1)
    accum = base.clone()
    both(x, repeated, wide, output=accum, scratch=scratch, accumulate_output=True, skip_negative_offsets=True)
    assert torch.equal(accum, base)
