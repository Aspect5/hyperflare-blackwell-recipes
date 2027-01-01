# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA test for shared expert slots under BVT v4.1 (BVT33) decode and prompt steps.

Decode runs resident experts first, then waits for its misses and runs those. Each pass must see
exactly its own experts, with every byte of both parts in place. ``_SlowWorker`` clears a
destination and copies it in two delayed halves, so an early read or an early reuse is visible.
"""

from __future__ import annotations

import os
import time

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA slot-sharing tests", allow_module_level=True)

from hyperflare_recipes.components.tiered_moe_kernel import (
    initialize as init_tiered_kernel,
)
from tests.components import test_expert_slot_sharing_cuda as base


@pytest.fixture(scope="module")
def kernel_cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("slot_sharing_bvt_kernel_cache")


@pytest.fixture(scope="module")
def kernel_mod(kernel_cache_dir):
    return init_tiered_kernel(kernel_cache_dir)


class _BvtHarness(base._Harness):
    two_passes = True

    def __init__(self, mod, share: bool, parts: int):
        self._set_parts(parts)
        super().__init__(mod, share)

    def _set_parts(self, parts: int):
        # Two parts need a tile count, sizes that split into 4 KiB parts, and one disk extent for each part.
        self.parts, self.init_args = parts, {"atoms_per_expert": parts, "needs_unpack": 0, "hidden_size": 64}
        device = torch.device("cuda:0")
        part = torch.tensor(base.RATE_BYTES, dtype=torch.int64, device=device) // parts
        self.part_bytes, self.w1_bytes = part, part * 2 // 3
        self.bypassed = self.passes = 0

    def _extents(self):
        return [part for w in self.weights for part in w.chunk(self.parts)]

    def _tables(self):
        return [torch.full((base.EXPERTS,), -1, dtype=torch.int64, device=self.device) for _ in range(2 * self.parts)]

    def _bind(self, layer: int, tables, misses_only: int = 0, **early):
        # The base class loads the kernel through this call before the copy worker starts.
        t = tables if len(tables) == 2 * self.parts and tables[0].numel() == base.EXPERTS else self._tables()
        s, a, c = self.state, self.active, self.canon
        self.mod.tiered_moe_wait_and_bind_bvt33(
            *s[:7], s[9], s[10], s[13], s[16], s[18], s[20], *a[:5],
            self.vram_off, self.rates, self.w1_bytes, self.part_bytes, t[0], t[1], layer, base.EXPERTS,
            *(t[2:] or (None, None)), *c[:4], a[5], misses_only, s[14], s[17], s[21], **early)
        if t is not tables:
            self._bind_hits(0, self._tables())
            for x in tables:
                x.zero_()

    def _bind_hits(self, layer: int, t):
        a = self.active
        self.mod.tiered_moe_bind_bvt33_hits(
            self.state[2], *a[:4], self.vram_off, self.rates, self.w1_bytes, self.part_bytes,
            t[0], t[1], layer, base.EXPERTS, *(t[2:] or (None, None)))

    def _snapshot(self, tables):
        return self.pool.clone(), [t.clone() for t in tables]

    def _bound(self, snapshot) -> list[int]:
        return [e for e, v in enumerate(snapshot[1][0].tolist()) if v >= 0]

    def _check(self, layer: int, experts, snapshot, what: str):
        pool, tables = snapshot[0].cpu(), [t.tolist() for t in snapshot[1]]
        for e in experts:
            want = self.weights[layer * base.EXPERTS + e]
            at, rate = 0, int(self.rates[layer * base.EXPERTS + e])
            w1 = int(self.w1_bytes[rate])
            for i, size in enumerate([w1, want.numel() // self.parts - w1] * self.parts):
                start = tables[i][e]
                assert start >= 0, f"{what}: layer {layer} expert {e} piece {i} is not bound"
                assert torch.equal(pool[start : start + size], want[at : at + size]), f"{what}: layer {layer} expert {e} piece {i}"
                at += size
            assert at == want.numel()

    def launch_demand(self, layer: int, rows):
        ids = torch.tensor(rows, dtype=torch.int32, device=self.device)
        weights = torch.rand(ids.shape, device=self.device) + 0.1
        out_ids, out_weights = torch.full_like(ids, -1), torch.zeros_like(weights)
        a = self.active
        self.mod.tiered_moe_demand_and_remap(
            *self.state, ids, weights, None, out_ids, out_weights, *a[:5], layer, base.EXPERTS, base.ACTIVE, -1, 0,
            *self.canon, a[5], self.parts, 0, 0, self.expected, self.vram_off, self.ram_off, self.rates, self.rate_bytes,
            len(base.RATE_BYTES), 1, int(self.share))
        return ids, weights, out_ids, out_weights

    def direct(self, layer: int, rows: list[list[int]]):
        """One decode step: hits, wait, misses. Every other step waits once for all of them."""
        wanted = sorted({e for row in rows for e in row})
        resident = self.resident()
        hits = [e for e in wanted if layer * base.EXPERTS + e in resident]
        self.passes += 1
        two = self.two_passes and self.passes % 3 != 0
        tables = self._tables()
        with torch.cuda.stream(self.stream):
            ids, weights, out_ids, out_weights = self.launch_demand(layer, rows)
            if two:
                self._bind_hits(layer, tables)
                first = self._snapshot(tables)
                hit_tables = [t.clone() for t in tables]
            self._bind(layer, tables, int(two))
            second = self._snapshot(tables)
            last = self._snapshot(hit_tables if two else tables)
            slots = self.active[2].clone()
        self.stream.synchronize()
        assert torch.equal(out_ids, ids) and torch.equal(out_weights, weights)
        if two:
            assert self._bound(first) == hits
            self._check(layer, hits, first, "first pass")
            self._check(layer, hits, last, "hit after the misses landed")
        misses = [e for e in wanted if e not in hits]
        assert self._bound(second) == (misses if two else wanted)
        self._check(layer, misses if two else wanted, second, "second pass")
        self.bypassed += int((slots[: len(wanted)] >= int(self.state[2][5])).sum())
        self._check_idle()

    def _check_idle(self):
        """No ticket or pending mark outlives its step, and nothing asks to be unpacked."""
        if not self.share:
            return
        assert (self.state[5] < 0).all() and (self.state[16] < 0).all()
        assert not self.canon[5].any()

    def tiled(self, layer: int, rows: list[list[int]]):
        zeros = lambda n, t: torch.zeros((n,), dtype=t, device=self.device)
        ids = torch.tensor(rows, dtype=torch.int32, device=self.device)
        weights = torch.rand(ids.shape, device=self.device) + 0.1
        hit_ids, hit_weights = torch.full_like(ids, -1), torch.zeros_like(weights)
        n = 2 * base.WAVE
        cold, cold_count, flag = zeros(base.EXPERTS, torch.int32), zeros(1, torch.int32), zeros(1, torch.int32)
        wave = [zeros(n, torch.int32) - 1, zeros(n, torch.int32) - 1, zeros(n, torch.int64), zeros(n, torch.int32) - 1]
        wave_cmds, tables = zeros(n, torch.uint8), self._tables()
        sizes = (self.vram_off, self.ram_off, self.rates, self.rate_bytes, self.w1_bytes, self.part_bytes)
        second_part = tuple(tables[2:]) or (None, None)
        s, c, views = self.state, self.canon, []
        with torch.cuda.stream(self.stream):
            self.mod.tiered_moe_bvt33_tiled_plan(
                *s, ids, weights, None, hit_ids, hit_weights, cold, cold_count, *wave, *sizes, *tables[:2],
                layer, base.EXPERTS, base.WAVE, *second_part, *c[:4], wave_cmds, self.parts, self.expected)
            first = self._snapshot(tables)
            hit_tables = [t.clone() for t in tables]
            for w in range((base.EXPERTS + base.WAVE - 1) // base.WAVE):
                out_ids, out_weights = torch.full_like(ids, -1), torch.zeros_like(weights)
                self.mod.tiered_moe_bvt33_tiled_wave_prepare(
                    *s[:7], *s[13:22], ids, weights, None, out_ids, out_weights, flag, *self.active[:3],
                    cold, cold_count, *wave, *sizes, *tables[:2], layer, base.EXPERTS, w, base.WAVE, *second_part,
                    *c[:3], wave_cmds, self.parts, self.expected)
                views.append((out_ids, out_weights, self._snapshot(tables)))
            last = self._snapshot(hit_tables)
        self.stream.synchronize()
        hits = sorted({e for e in hit_ids.flatten().tolist() if e >= 0})
        self._check(layer, hits, first, "hit after plan")
        self._check(layer, hits, last, "hit after the last wave")
        seen, total = (hit_ids >= 0).int(), hit_weights.clone()
        for out_ids, out_weights, view in views:
            seen, total = seen + (out_ids >= 0).int(), total + out_weights
            self._check(layer, sorted({e for e in out_ids.flatten().tolist() if e >= 0}), view, "wave")
        assert (seen == 1).all(), "an expert was left out or used twice"
        assert torch.equal(total, weights)
        self._check_idle()


def _sizes(parts: int) -> list[int]:
    return [12288 * parts, 24576 * parts]


@pytest.fixture(params=[1, 2], ids=["one_part", "two_parts"])
def parts(request, monkeypatch):
    monkeypatch.setattr(base, "RATE_BYTES", _sizes(request.param))
    return request.param


@pytest.mark.parametrize("delay", [0.0, 0.002])
@pytest.mark.parametrize("direct_every", [1, 3])
def test_shared_slots_supply_both_passes_while_moving_between_layers(kernel_mod, parts, delay, direct_every):
    """Decode only, and decode mixed with short prompt steps on the same layers."""
    h = _BvtHarness(kernel_mod, True, parts)
    h.worker.delay = delay
    try:
        assert base._traffic(h, 120, direct_every) > 0, "no slot changed layer"
    finally:
        h.close()


def test_first_pass_finishes_while_the_copy_is_held(kernel_mod, parts):
    """The demand kernel must return before its copies land, or the two passes no longer overlap."""
    h = _BvtHarness(kernel_mod, True, parts)
    try:
        resident = h.resident()
        hit = next(e for e in range(base.EXPERTS) if e in resident)
        miss = next(e for e in range(base.EXPERTS) if e not in resident)
        tables, done = h._tables(), torch.cuda.Event()
        h.worker.hold = True
        with torch.cuda.stream(h.stream):
            h.launch_demand(0, [[hit, miss]])
            h._bind_hits(0, tables)
            first = h._snapshot(tables)
            done.record()
        deadline = time.monotonic() + 20
        while not done.query() and time.monotonic() < deadline:
            time.sleep(0.001)
        overlapped = done.query() and h.worker.device_copies == 0
        h.worker.release.set()
        with torch.cuda.stream(h.stream):
            h._bind(0, tables, 1)
            second = h._snapshot(tables)
        h.stream.synchronize()
        assert overlapped, "the first pass waited for the copy"
        assert h._bound(first) == [hit] and h._bound(second) == [miss]
        h._check(0, [hit], first, "first pass")
        h._check(0, [miss], second, "second pass")
        assert miss in h.check_directory()
    finally:
        h.worker.release.set()
        h.close()


def test_same_layer_twice_hits_the_second_time(kernel_mod, parts):
    h = _BvtHarness(kernel_mod, True, parts)
    try:
        missing = [e for e in range(base.EXPERTS) if e not in h.resident()][:3]
        h.direct(0, [missing])
        h.worker.wait_idle()
        copies = h.worker.device_copies
        assert copies == len(missing), "one expert must be one copy, whatever its parts"
        h.direct(0, [missing])
        h.worker.wait_idle()
        assert h.worker.device_copies == copies
        h.check_directory()
    finally:
        h.close()


def test_shared_demand_preserves_sample_and_miss_order_across_warps(kernel_mod, parts, monkeypatch):
    """Every resident starts tied. Hits stay pinned and misses exhaust both 64-slot samples."""
    monkeypatch.setattr(base, "EXPERTS", 256)
    monkeypatch.setattr(base, "ACTIVE", 256)
    monkeypatch.setattr(base, "SLOTS", 72)
    h = _BvtHarness(kernel_mod, True, parts)
    try:
        resident = h.check_directory()
        pinned = {s for i, s in resident.items() if i < base.EXPERTS}
        directory = h.state[14].tolist()
        step = int(h.state[2][7]) + 1
        bypass = int(h.state[2][5])
        # Start at the last demand ticket. The batch must also cross
        # the smaller command ring without advancing the background cursor.
        capacity = h.expected.numel() // 2
        background = int(h.state[2][11]) & ~0xffffffff
        h.state[2][11] = background | (capacity - 1)
        issued = int(h.state[2][9])
        tickets = h.expected.tolist()
        start = ((step * 2654435769) % 2**32) >> 1
        candidates = []
        for bounds in directory[1 : 1 + len(base.RATE_BYTES)]:
            slots = directory[bounds >> 32 : bounds & 0xffffffff]
            assert len(slots) >= 64
            sample = (slots[(start + i * len(slots) // 64) % len(slots)] for i in range(64))
            candidates.append(iter([s for s in sample if s not in pinned]))

        expected, misses = [], 0
        for e, rate in enumerate(h.rates[:base.EXPERTS].tolist()):
            if e in resident:
                expected.append(resident[e])
            else:
                expected.append(next(candidates[rate], bypass + misses))
                tickets[(capacity - 1 + misses) % capacity] = issued + misses + 1
                misses += 1
        assert h.worker.ring_capacity < misses <= capacity
        # Reverse route order to distinguish it from the wide batch's expert order.
        h.direct(0, [list(range(i, i - 8, -1)) for i in range(base.EXPERTS - 1, 0, -8)])
        h.worker.wait_idle()
        assert h.active[1].tolist() == list(range(base.EXPERTS))
        assert h.active[2].tolist() == expected
        assert h.worker.device_copies == misses
        assert h.expected.tolist() == tickets
        assert int(h.state[2][9]) == issued + misses
        assert int(h.state[2][11]) == background | (misses - 1)
        h.check_directory()
    finally:
        h.close()


def test_misses_without_a_free_slot_use_temporary_ones(kernel_mod, parts):
    """All layers share six slots of each size, and this step uses eight experts of one size."""
    h = _BvtHarness(kernel_mod, True, parts)
    try:
        same_size = list(range(0, base.EXPERTS, 2))
        for _ in range(6):
            h.direct(0, [same_size[:4], same_size[4:]])
            h.check_directory()
        assert h.bypassed > 0
    finally:
        h.close()


def test_sharing_copies_less_than_fixed_slots(kernel_mod, parts):
    copies = {}
    for share in (False, True):
        h = _BvtHarness(kernel_mod, share, parts)
        try:
            base._traffic(h, 120, 1)
            h.worker.wait_idle()
            copies[share] = h.worker.device_copies
        finally:
            h.close()
    assert copies[True] < copies[False], copies


def _failed_copy(cache_dir, parts):
    base.RATE_BYTES = _sizes(parts)  # a fresh process, without the fixture
    h = _BvtHarness(init_tiered_kernel(cache_dir), True, parts)
    missing = next(e for e in range(base.EXPERTS) if e not in h.resident())
    h.worker.fail = True
    with pytest.raises(RuntimeError, match=r"(?i)illegal instruction|unspecified launch failure|launch failed"):
        h.direct(0, [[missing]])
    os._exit(17)  # the context is gone, so skip its teardown


def test_broken_copy_fails_the_launch(kernel_cache_dir, kernel_mod, parts):
    import multiprocessing

    child = multiprocessing.get_context("spawn").Process(target=_failed_copy, args=(kernel_cache_dir, parts))
    child.start()
    try:
        child.join(timeout=45)
        assert child.exitcode == 17
    finally:
        if child.is_alive():
            child.kill()
            child.join()
