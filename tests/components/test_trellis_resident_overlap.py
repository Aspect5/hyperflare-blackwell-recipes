# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the TrellisMX P8 resident-first decode schedule."""

from __future__ import annotations

import warnings
from dataclasses import replace

import pytest
import torch

from hyperflare_recipes.components.tiered_moe.experts import PreparedTieredRoutedExperts


def _experts(source, ids, weights, **kwargs):
    values = (ids + 1).float() * weights
    return (source.float() * values.sum(dim=-1, keepdim=True)).bfloat16()


class _State:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class _Decode(torch.nn.Module):
    def __init__(self, rows, predictor, atoms=2, *, direct=True):
        super().__init__()
        self.args = rows, predictor, atoms
        self.ordered = direct and 2 <= rows <= 8

    def _experts(self, p):
        """Let another weight format change the prepared experts."""

    def forward(self, source, ids, weights, valid, *, packed=None):
        rows, predictor, atoms = self.args
        p = PreparedTieredRoutedExperts.__new__(PreparedTieredRoutedExperts)
        i32, i64 = torch.int32, torch.int64
        config = _State(num_experts=8, predictor_mode=predictor, router_score_code=0, max_bg_inflight=4)
        p.runtime = _State(
            config=config, cache_dir="", num_rates=2,
            dir_meta=torch.zeros(64, dtype=i64), _state_reads=[torch.zeros(1) for _ in range(28)],
            active_count=torch.zeros(1, dtype=i32), _active_reads=[torch.zeros(16) for _ in range(5)],
            feat_scratch=torch.zeros(1), _pred_reads=[torch.zeros(1) for _ in range(4)],
            vram_slot_byte_off=torch.zeros(16, dtype=i64), ram_slot_byte_off=torch.zeros(16, dtype=i64),
            expert_rate_all=torch.zeros(16, dtype=i32), rate_bytes=torch.zeros(2, dtype=i64),
            device_pool=torch.zeros(64, dtype=torch.uint8), trellis_unpack_scratch=torch.zeros(2, 32, dtype=torch.uint8),
            prefill_active_flag=torch.zeros(1, dtype=i32), vram_slot_needs_unpack=torch.zeros(16, dtype=torch.uint8),
        )
        p._is_trellis_p8 = True
        p._is_functional = True
        p._atoms_per_expert, p._atom_bytes, p._sfb_bytes = atoms, 64, 0
        p._hidden_size, p._slab_bytes, p._layer_handle = 64, 0, 0
        p.tokens, p.s_active, p.top_k = rows, 32, 2
        p.is_tiled_prefill = p._use_direct_pool_decode = False
        p._layer_w13_base_upload, p._layer_w2_base = torch.zeros(16, dtype=i64), torch.zeros(8, dtype=i64)
        p._has_tl_dma = True
        p._w_router_dma, p._bias_dma = torch.zeros(8, 64), None
        p._w_router_nvme = p._bias_nvme = None
        p._tl_dma_handle, p._tl_nvme_handle, p._m_dma, p._m_nvme = 1, 0, 2, 0
        p._w_eff, p.stream_handle = 1, 42
        p._pred_params_handle, p._is_layer_zero = 3, True
        p._shadow_shared_weights = [torch.zeros(1)]
        p._pred_weights_list = [torch.zeros(1), None]
        p.staged = _experts
        p._ordered_plan = self.ordered
        if self.ordered:
            p.staged = _State(workspace_nbytes=8192, plan=_State(handle=41))
        self._experts(p)
        out, pending = p(
            source, ids, weights, num_valid_tokens=valid, defer_join=True, prequant_a_values=packed,
        )
        return out, pending


def _argument(node, name):
    if name in node.kwargs:
        return node.kwargs[name]
    return node.kwargs["_all_bases"][node.kwargs[f"_{name}_base_index"]]


def _depends_on(node, dependency):
    todo = [node]
    seen = set()
    while todo:
        current = todo.pop()
        if current == dependency:
            return True
        if current not in seen:
            seen.add(current)
            todo.extend(current.all_input_nodes)
    return False


@pytest.mark.parametrize("rows,direct,predictor,atoms", [
    (1, True, "none", 1),
    (2, True, "none", 2),
    (3, True, "none", 1),
    (4, False, "direct", 2),
    (4, True, "learned", 1),
    (5, True, "learned", 2),
    (6, True, "direct", 2),
    (7, True, "none", 1),
    (8, True, "direct", 2),
    (9, True, "none", 1),
])
def test_export_order(rows, direct, predictor, atoms):
    module = _Decode(rows, predictor, atoms, direct=direct)
    args = (
        torch.ones(rows, 64, dtype=torch.bfloat16),
        torch.zeros(rows, 2, dtype=torch.int32),
        torch.ones(rows, 2),
        torch.tensor([rows], dtype=torch.int32),
    )
    want = ["demand_and_remap"]
    if predictor == "direct":
        want.append("fork_direct_prefetch")
    if predictor == "learned":
        want.append("fork_predict_shadow_recur_handle")
    split = direct and 2 <= rows <= 8
    wait_name = "wait_and_bind_p8_late" if split else "wait_and_bind_p8"
    if split:
        want.extend(("split_p8", "start_p8_routes", wait_name, "finish_p8_routes"))
    else:
        want.append(wait_name)
    for strict in (False, True):
        ep = torch.export.export(module, args, strict=strict)
        graph = ep.run_decompositions().graph
        nodes = [n for n in graph.nodes if "auto_functionalized" in str(n.target)]
        names = [str(n.args[0]).split("tiered_moe_")[-1].split(".")[0] for n in nodes]
        assert names == want
        for prev, curr in zip(nodes[:-1], nodes[1:], strict=True):
            assert _depends_on(curr, prev)
        wait = nodes[names.index(wait_name)]
        assert wait.kwargs["enable_ram_writeback"] == int(atoms > 1 and predictor == "none")
        if split:
            partition, start, wait, finish = nodes[-4:]
            assert start.kwargs["plan_handle"] == finish.kwargs["plan_handle"] == 41
            assert _argument(start, "arena").meta["val"].numel() == 8192 + rows * 2 * 64 * 4
            assert wait.kwargs["resident_dep"] is _argument(finish, "arena")
            assert _depends_on(wait.kwargs["resident_dep"], start)
            assert _depends_on(_argument(finish, "ids"), wait)
            assert _depends_on(_argument(finish, "weights"), wait)
            assert _depends_on(finish.kwargs["w13"], wait)
            assert _depends_on(finish.kwargs["w2"], wait)
            assert finish.kwargs["ready_ids"] is start.kwargs["ids"]
            assert finish.kwargs["ready_weights"] is start.kwargs["weights"]
            assert _depends_on(start.kwargs["ids"], partition)
            assert (partition.kwargs["needs_unpack"] is not None) == (atoms > 1)
        else:
            assert "resident_dep" not in wait.kwargs


@pytest.fixture
def spec():
    from b12x.moe._shared.p8.plan import P8ProgramSpec
    from hyperflare_recipes.recipes.deepseek41.trellismx import ds41_inline_csf_options

    return P8ProgramSpec.from_options(
        ds41_inline_csf_options(local_intermediate=2304),
        rate_set=("k2", "p25", "k3", "k4"), experts=384, hidden=5120, intermediate=2304,
        topk=6, swiglu_limit=10.0, full_coupled=True,
    )


@pytest.mark.parametrize("rows,tiled,share,active_max,eligible", [
    (1, False, False, 128, False), (2, False, False, 128, True), (5, False, False, 128, True),
    (8, False, False, 128, True), (9, False, False, 128, False),
    # Shared slots wait for every copy before a narrow step splits.
    (8, False, True, 128, False),
    # A tiled step qualifies when one wave holds all of its misses: 6 routes per row.
    (1, True, True, 128, False), (4, True, True, 128, True), (9, True, True, 128, True), (16, True, True, 128, True),
    (16, True, False, 128, True), (17, True, True, 128, False), (16, True, True, 64, False),
])
def test_schedule_uses_the_final_plan(monkeypatch, spec, rows, tiled, share, active_max, eligible):
    from b12x.moe._shared.p8.plan import p8_scratch_layout_for
    from hyperflare_recipes.components.tiered_moe import experts, ordered_p8

    owner, workspace = object(), object()
    calls = []

    def register(session, callback, *, workspace):
        assert session is owner and workspace is p.preparation_arena
        calls.append(callback)

    def prepare(*, session):
        assert session is owner
        calls.append("prepared")

    monkeypatch.setattr(experts, "register_finalizer", register)
    p = PreparedTieredRoutedExperts.__new__(PreparedTieredRoutedExperts)
    p.staged = _State(functional=prepare, plan=_State(handle=42))
    p._is_trellis_p8, p.is_tiled_prefill, p.tokens = True, tiled, rows
    p._atoms_per_expert = 1
    p.runtime = _State(
        prefill_wave_cap=active_max // 2,
        config=_State(num_experts=384, s_active_max=active_max, share_expert_slots=share),
    )
    p.preparation_arena = workspace
    p.top_k, p._hidden_size = spec.topk, spec.hidden
    p._layer_w13_base_upload, p._layer_w2_base = object(), object()
    with warnings.catch_warnings(record=True) as prepared:
        warnings.simplefilter("always")
        p.functional(session=owner)
    assert not p._ordered_plan and calls.pop(0) == "prepared"
    assert len(prepared) == (tiled and not eligible and 2 <= rows <= 16)
    if not eligible:
        assert not calls
        return

    finalize, = calls
    size = p8_scratch_layout_for(spec, rows).nbytes
    for plan, nbytes, expected in (
        (spec, size, True),
        (replace(spec, arm="grouped"), size, False),
        (spec, size - 1, False),
        (spec, size, True),
    ):
        monkeypatch.setattr(ordered_p8, "_prepared", lambda *args, spec=plan: (None, None, spec))
        p.staged.workspace_nbytes = nbytes
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            finalize()
        assert p._ordered_plan is expected
        # Only a tiled step adds rounded results without this method. A narrow step then runs one pass.
        assert len(caught) == (tiled and not expected)
        assert all(f"steps of {rows} rows do NOT" in str(w.message) for w in caught)


@pytest.mark.parametrize("rows", [*range(2, 10), 16])
def test_p8_route_storage(spec, rows):
    from b12x.moe._shared.p8.plan import p8_scratch_layout_for
    from hyperflare_recipes.components.tiered_moe.ordered_p8 import _windows, ordered_p8_layout

    assert ordered_p8_layout(spec, 1) is None and ordered_p8_layout(spec, 17) is None
    size = p8_scratch_layout_for(spec, rows).nbytes
    extra = rows * spec.topk * spec.hidden * 4
    slab = torch.full((size + extra + 512,), 13, dtype=torch.uint8)
    arena = slab[256:-256]
    first, second, ready, late = _windows(spec, rows, arena)
    assert first.nbytes == second.nbytes == size
    assert ready.shape == late.shape == (rows * spec.topk, spec.hidden)
    assert ready.data_ptr() == late.data_ptr() + extra == second.data_ptr() + size
    first.fill_(42)
    second.fill_(53)
    assert (ready.view(torch.uint8) == 42).all()
    assert (late.view(torch.uint8) == 53).all()
    assert (slab[:256] == 13).all() and (slab[-256:] == 13).all()
    for bad in (arena[:-1], slab[1:], arena[::2], arena.view(torch.int32)):
        with pytest.raises(ValueError, match="aligned scratch"):
            _windows(spec, rows, bad)
    for bad in (replace(spec, arm="grouped"), replace(spec, csf_inline_scales=False, deterministic_output=False)):
        assert ordered_p8_layout(bad, rows) is None
        with pytest.raises(ValueError, match="deterministic"):
            _windows(bad, rows, arena)


def test_ordered_inputs_rejected_before_demand():
    module = _Decode(4, "none")
    source = torch.ones(4, 64, dtype=torch.bfloat16)
    ids = torch.zeros(4, 2, dtype=torch.int32)
    weights = torch.ones(4, 2)
    valid = torch.tensor([4], dtype=torch.int32)
    for bad in (source.float(), source[:2], torch.ones(64, 4, dtype=source.dtype).T):
        with pytest.raises(ValueError, match="BF16 source"):
            module(bad, ids, weights, valid)
    with pytest.raises(ValueError, match="BF16 source"):
        module(source, ids, weights, valid, packed=source)
    for bad_ids, bad_weights in ((ids.long(), weights), (ids, weights.half()), (ids, weights[:, :1])):
        with pytest.raises(ValueError, match="int32 IDs"):
            module(source, bad_ids, bad_weights, valid)
