# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for running BVT experts in two passes around a transfer wait."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.tiered_moe import ordered_bvt
from tests.components.test_trellis_resident_overlap import _argument, _Decode, _depends_on, _State

E, H, K = 8, 64, 2


class _Runtime:
    """Stands in for FlashInfer's BVT runtime with a rule simple enough to check by hand."""

    topk, hidden = K, H

    def __init__(self, bound, half, calls, log):
        self.w1_expert_offsets, self.w2_expert_offsets = bound[half], bound[calls + half]
        self.name, self.log, self.arm = half, log, "auto"
        self.settled = {}

    def launch_spec(self, config):
        return SimpleNamespace(arm=self.arm, regime1_max_m=16)

    def run_routed_fc1_fc2(self, weights, ids, *, scratch, config, reserve_sms, prepacked_input, route_output, x=None):
        assert weights is None and scratch.data_ptr() % 256 == 0
        self.log.append(("run", self.name, prepacked_input))
        if not prepacked_input:
            scratch[: x.nbytes].view(torch.bfloat16).copy_(x.flatten())
        packed = scratch[: ids.size(0) * H * 2].view(torch.bfloat16).view(-1, 1, H)
        live = ids >= 0
        gain = (self.w1_expert_offsets + 3 * self.w2_expert_offsets)[ids.clamp(min=0)] / 512
        route_output.copy_(torch.where(live[..., None], packed.float() * gain[..., None], 0))

    def reduce_routes(self, plane, ids, weights, output, *, config):
        self.log.append(("reduce", self.name))
        output.copy_((plane.float() * torch.where(ids >= 0, weights, 0)[..., None]).sum(1))
        return output


def _restore(ready_ids, ready_weights, ready, ids, weights, late):
    keep = ready_ids >= 0
    late[keep.flatten()] = ready[keep.flatten()]
    ids[keep], weights[keep] = ready_ids[keep], ready_weights[keep]


def _aligned(nbytes):
    raw = torch.full((nbytes + 256,), 0x5A, dtype=torch.uint8)
    return raw[-raw.data_ptr() % 256:][:nbytes]


def _setup(monkeypatch, calls):
    log = []
    part_offsets = torch.arange(2 * calls * E).view(2 * calls, E) * 64
    bound = torch.zeros_like(part_offsets)
    runtimes = [_Runtime(bound, half, calls, log) for half in range(calls)]
    monkeypatch.setattr(ordered_bvt, "_prepared", lambda handle, rows, device: (
        SimpleNamespace(config=None, reserve_sms=0), runtimes[handle],
    ))
    monkeypatch.setattr(ordered_bvt, "_restore", _restore)
    return part_offsets, bound, runtimes, log


@pytest.mark.parametrize("calls", [1, 2])
@pytest.mark.parametrize("rows", [2, 3, 8, 16])
@pytest.mark.parametrize("ready_share", [0.0, 0.6, 1.0])
def test_two_passes_match_one_pass(monkeypatch, rows, calls, ready_share):
    part_offsets, bound, runtimes, log = _setup(monkeypatch, calls)
    handles = list(range(calls))
    rng = torch.Generator().manual_seed(927)
    source = torch.randn((rows, H), generator=rng).bfloat16()
    ids = torch.rand((rows, E), generator=rng).topk(K).indices.int()
    weights = torch.rand((rows, K), generator=rng)
    final_slots = torch.arange(2 * E) * 1024
    is_ready = (torch.rand(E, generator=rng) < ready_share)

    plane = rows * K * H * 2
    ordered_bvt._bind(final_slots, part_offsets, bound)
    expected = torch.zeros((rows, H), dtype=torch.bfloat16)
    for half, rt in enumerate(runtimes):
        scratch, routes = _aligned(4096), torch.zeros((rows, K, H), dtype=torch.float16)
        rt.run_routed_fc1_fc2(None, ids, scratch=scratch, config=None, reserve_sms=0,
                              prepacked_input=False, route_output=routes, x=source)
        part = torch.empty_like(expected)
        rt.reduce_routes(routes, ids, weights, part, config=None)
        expected = part if not half else expected + part
    log.clear()

    # Late experts still point at another expert's slot while the ready ones run.
    slots = torch.where(is_ready.repeat_interleave(2), final_slots, final_slots.flip(0))
    ready_mask = is_ready[ids.long()]
    ready_ids, late_ids = torch.where(ready_mask, ids, -1), torch.where(ready_mask, -1, ids)
    ready_weights, late_weights = torch.where(ready_mask, weights, 0), torch.where(ready_mask, 0, weights)
    arena = _aligned(4096 + 2 * calls * plane)
    ordered_bvt._op_start_bvt_routes(source, ready_ids, slots, part_offsets, bound, arena, handles)
    out = torch.empty_like(source)
    ordered_bvt._op_finish_bvt_routes(
        ready_ids, ready_weights, late_ids, late_weights, final_slots, part_offsets, bound, arena, out, handles,
    )
    assert torch.equal(out, expected)
    assert torch.equal(late_ids, ids) and torch.equal(late_weights, weights)
    assert log[:2 * calls] == [("run", h, not first or h > 0) for first in (True, False) for h in handles]
    assert log[2 * calls:] == [("reduce", h) for h in handles]


def test_failed_copy_adds_nothing(monkeypatch):
    part_offsets, bound, _, _ = _setup(monkeypatch, 1)
    source = torch.ones((2, H), dtype=torch.bfloat16)
    slots = torch.arange(2 * E) * 1024
    ready_ids, ready_weights = torch.tensor([[1, -1], [2, 3]]).int(), torch.tensor([[1.0, 0], [1, 1]])
    arena = _aligned(4096 + 2 * 2 * K * H * 2)
    ordered_bvt._op_start_bvt_routes(source, ready_ids, slots, part_offsets, bound, arena, [0])
    ids, weights = torch.full((2, K), -1).int(), torch.zeros(2, K)  # what the wait leaves after a failure
    out = torch.empty_like(source)
    ordered_bvt._op_finish_bvt_routes(
        ready_ids, ready_weights, ids, weights, slots, part_offsets, bound, arena, out, [0],
    )
    gain = lambda e: float(bound[0, e] + 3 * bound[1, e]) / 512
    assert torch.equal(out[0], torch.full((H,), gain(1)).bfloat16())
    assert torch.equal(out[1], torch.full((H,), gain(2) + gain(3)).bfloat16())


def test_schedule_follows_the_final_plan(monkeypatch):
    part_offsets, bound, runtimes, _ = _setup(monkeypatch, 2)
    experts = [_State(plan=_State(handle=h)) for h in range(2)]
    choose = lambda rows=4, k=K, h=H: ordered_bvt.use_ordered_bvt(experts, rows, k, h, part_offsets, bound)
    assert choose() and choose(rows=16)
    assert not choose(rows=1) and not choose(rows=17) and not choose(k=K + 1) and not choose(h=2 * H)
    runtimes[1].arm = "ws_fp16"
    assert not choose()
    runtimes[1].arm = "auto"
    runtimes[1].w2_expert_offsets = bound[3].clone()
    with pytest.raises(ValueError, match="bound by the transfer"):
        choose()
    monkeypatch.delattr(_Runtime, "reduce_routes")
    assert not choose()
    with pytest.raises(ValueError, match="every prepared call"):
        ordered_bvt.use_ordered_bvt(experts[:1], 4, K, H, part_offsets, bound)


def test_arena_is_checked():
    plane = 2 * K * H * 2
    good = _aligned(1024 + 2 * plane)
    scratch, planes = ordered_bvt._windows(good, 2, K, H, 1)
    assert scratch.numel() == 1024 and planes.shape == (1, 2, 2, K, H)
    for bad in (good[1:], good[:-16], good[: 2 * plane], good.view(torch.int32)):
        with pytest.raises(ValueError, match="aligned scratch"):
            ordered_bvt._windows(bad, 2, K, H, 1)


class _BvtDecode(_Decode):
    def _experts(self, p):
        p._part_offsets = torch.zeros((2, 8), dtype=torch.int64)
        p._layer_w2_base = torch.zeros((2, 8), dtype=torch.int64)


@pytest.mark.parametrize("rows", [2, 8])
@pytest.mark.parametrize("predictor", ["none", "learned"])
def test_export_order(rows, predictor):
    args = (
        torch.ones(rows, 64, dtype=torch.bfloat16), torch.zeros(rows, 2, dtype=torch.int32),
        torch.ones(rows, 2), torch.tensor([rows], dtype=torch.int32),
    )
    for strict in (False, True):
        ep = torch.export.export(_BvtDecode(rows, predictor, 1), args, strict=strict)
        nodes = [n for n in ep.run_decompositions().graph.nodes if "auto_functionalized" in str(n.target)]
        names = [str(n.args[0]).split("tiered_moe_")[-1].split(".")[0] for n in nodes]
        assert names[-4:] == ["split_p8", "start_bvt_routes", "wait_and_bind_p8_late", "finish_bvt_routes"]
        for prev, curr in zip(nodes[:-1], nodes[1:], strict=True):
            assert _depends_on(curr, prev)
        _, start, wait, finish = nodes[-4:]
        assert start.kwargs["plan_handles"] == finish.kwargs["plan_handles"] == [41]
        assert _argument(start, "arena").meta["val"].numel() == 8192 + 2 * rows * 2 * 64 * 2
        assert _depends_on(wait.kwargs["resident_dep"], start)
        for name in ("ids", "weights"):
            assert _depends_on(_argument(finish, name), wait)
        assert _depends_on(finish.kwargs["slot_words"], wait)
