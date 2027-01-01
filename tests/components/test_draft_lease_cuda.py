# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the real directory, copy commands and destination checks on a small pool."""

from __future__ import annotations

import os
import random
import threading
import time

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run draft lease tests", allow_module_level=True)

from hyperflare_recipes.components.tiered_moe.draft_lease import CHUNK_BYTES, page_checks
from hyperflare_recipes.components.tiered_moe_kernel import initialize
from tests.components import test_expert_slot_sharing_cuda as sharing
from tests.components.test_early_shared_slots_cuda import _EarlyHarness
from tests.components.test_expert_slot_sharing_cuda import ACTIVE, EXPERTS, _Harness, _SlowWorker
from tests.components.test_tiered_moe_offload_cuda import _alloc_varrate_harness, _VarRateHostTransferWorker

_SIZES = [12288 * n for n in (12, 13, 15, 16, 18, 19, 22, 24)]
_LAYERS = 32
_RING = 16
_TARGET = 64 * max(_SIZES)
_SIGNALS = 512
_OPEN = 32
_OTHER, _WIDE, _READER = range(3)
_STRAY = 8  # consecutive drafted graphs that end a loan


@pytest.fixture(autouse=True)
def _eight_rates(monkeypatch):
    # The inherited direct consumer reads the sharing harness's rate table.
    monkeypatch.setattr(sharing, "RATE_BYTES", _SIZES)


@pytest.fixture(scope="module")
def kernels(tmp_path_factory):
    return initialize(tmp_path_factory.mktemp("lease"))


class _Lease(_Harness):
    """Use the shared-slot consumer tests on a directory with an optional draft prefix."""

    def __init__(self, mod, mib, *, ram=None):
        self.mod = mod
        self.device = torch.device("cuda:0")
        self.stream = torch.cuda.Stream(device=self.device)
        n = _LAYERS * EXPERTS
        gen = torch.Generator().manual_seed(76547)
        rates = [(l + e) % len(_SIZES) for l in range(_LAYERS) for e in range(EXPERTS)]
        self.weights = [torch.randint(1, 255, (_SIZES[r],), dtype=torch.uint8, generator=gen) for r in rates]
        self.target_bytes = sum(w.numel() for w in self.weights)
        self.draft = torch.randint(256, (mib << 20,), dtype=torch.uint8, generator=gen)
        self.checks = (torch.from_numpy(page_checks(memoryview(self.draft.numpy()))).to(self.device)
                       if mib else None)
        self.lease = torch.full((4,), -1, dtype=torch.int32, device=self.device)
        (self.control, self.pool, self.status, self.layer_weights, self.order, self.vram_off,
         self.ram_off, self.state, self.canon, self.active) = _alloc_varrate_harness(
            device=self.device, L=_LAYERS, E=EXPERTS, num_rates=len(_SIZES),
            device_pool_bytes=_TARGET + self.draft.numel(), s_active=ACTIVE, ring_capacity=_RING)
        self.rates = torch.tensor(rates, dtype=torch.int32, device=self.device)
        self.rate_bytes = torch.tensor(_SIZES, dtype=torch.int64, device=self.device)
        self.expected = torch.zeros((_SIGNALS,), dtype=torch.int64, device=self.device)
        self.reads = [*self.state[:2], *self.state[3:], *self.canon, self.expected]
        self.ram = ram if ram is not None else self.target_bytes + self.draft.numel()
        worker = _SlowWorker if ram is None else _VarRateHostTransferWorker
        self.worker = worker(
            control=self.control, device_pool=self.pool, device_completions=self.state[1],
            disk_extents=self.weights + list(self.draft.split(CHUNK_BYTES) if mib else ()),
            host_pool_bytes=self.ram, ring_capacity=_RING, completion_slots=_SIGNALS)
        self.init_args = (
            *self.state[:3], self.layer_weights, self.order, self.rates, self.rate_bytes, self.vram_off, self.ram_off,
            *self.state[3:], self.status, _LAYERS, EXPERTS, len(_SIZES), n, n, 12, ACTIVE, *self.canon)
        # Load the consumer before the worker starts. CUDA module loading can
        # synchronize with a still-pending demand copy on a different stream.
        tables = [torch.ones((count,), dtype=torch.int64, device=self.device) for count in (2 * EXPERTS, EXPERTS)]
        torch.cuda.synchronize()
        with torch.cuda.stream(self.stream):
            self._bind(0, tables)
        self.stream.synchronize()
        self.worker.start()
        try:
            self.initialize()
        except BaseException:
            self.close()
            raise

    def initialize(self):
        with torch.cuda.stream(self.stream):
            self.mod.tiered_moe_init_varrate(
                *self.init_args, comp_slot_expected=self.expected, share_expert_slots=1,
                draft_bytes=self.draft.numel())
        self.stream.synchronize()
        self.worker.wait_idle()
        assert self.status.item() == 0
        if self.checks is not None:
            self.launch(_OTHER, init=True)
            self.sync()
            assert self.status.item() == 0
            self.check_prefix()
        self.start = int(self.state[2][3])
        self.share = int(self.state[14][0]) == -1

    def launch(self, step, *, init=False):
        with torch.cuda.stream(self.stream):
            self.mod.tiered_moe_draft_lease(
                self.state[2], self.reads, self.lease, self.pool, self.vram_off, self.rate_bytes,
                self.checks, self.target_bytes, step, self.status if init else None)

    def sync(self):
        self.stream.synchronize()
        self.worker.wait_idle()

    def check_prefix(self):
        assert torch.equal(self.pool[:self.draft.numel()].cpu(), self.draft)

    def check_all(self):
        self.sync()
        limit, base, count = (int(self.state[2][i]) for i in (3, 5, 6))
        pool, offsets = self.pool.cpu(), self.vram_off.cpu().tolist()
        owners, slots = self.state[13].cpu().tolist(), self.resident()
        for idx, s in slots.items():
            assert (0 <= s < base or self.start <= s < limit) and owners[s] == idx
            assert offsets[s + 1] - offsets[s] == self.weights[idx].numel()
            assert torch.equal(pool[offsets[s]:offsets[s + 1]], self.weights[idx])
        for s, owner in enumerate(owners[:limit]):
            if base <= s < base + count:
                assert owner == -1
            elif owner == -2:
                assert s >= self.start
            else:
                assert slots[owner] == s
        return slots

    def end_loan(self):
        for _ in range(_STRAY):
            self.launch(_READER)

    def wide(self, n=_OPEN):
        for _ in range(n):
            self.launch(_WIDE)
        self.sync()


def test_closed_capacity_matches_original_and_declined_loan_stays_closed(kernels):
    original = _Lease(kernels, 0)
    try:
        expected = original.check_all()
        offsets = original.vram_off[:original.start].cpu()
    finally:
        original.close()
    for mib in (2, 8):
        h = _Lease(kernels, mib)
        try:
            assert h.check_all() == expected
            assert torch.equal(h.vram_off[:h.start].cpu(), offsets + h.draft.numel())
            for _ in range(4):
                h.wide(_OPEN - 1)
                assert int(h.lease[0]) == _OPEN - 1
                h.launch(_OTHER)
                h.launch(_READER)
            h.sync()
            assert h.check_all() == expected
            h.wide()
            # Two MiB cannot hold both the slots and the two directory words per rate.
            assert int(h.lease[0]) == (-1 if mib == 2 else _OPEN)
            h.end_loan()
            h.sync()
            h.check_prefix()
        finally:
            h.close()


def test_direct_tiled_and_prompt_use_exact_bytes_through_return(kernels):
    h = _Lease(kernels, 8)
    try:
        h.wide()
        assert int(h.lease[0]) == _OPEN
        h.worker.delay = 0.0002
        for layer in range(8):
            h.direct(layer, [[x, x + 1] for x in range(8, 16, 2)])
            h.tiled(layer, [[x, x + 1] for x in range(0, 16, 2)])
        before = h.check_all()
        assert {int(h.rates[i]) for i, s in before.items() if s >= h.start} == set(range(8))
        rng = random.Random(234)
        h.tiled(11, [rng.sample(range(EXPERTS), 3) for _ in range(96)])
        assert h.check_all() == before
        h.end_loan()
        h.sync()
        h.check_prefix()
        assert h.check_all() == {i: s for i, s in before.items() if s < h.start}
        h.direct(0, [[0, 1], [4, 5], [8, 9], [11, 12]])
        h.check_prefix()
        h.check_all()
    finally:
        h.close()


def test_stray_drafted_rounds_leave_borrowed_slots_and_copies_alone(kernels):
    h = _Lease(kernels, 8)
    try:
        h.wide()
        for layer in range(8):
            h.direct(layer, [[x, x + 1] for x in range(0, 8, 2)])
            h.direct(layer, [[x, x + 1] for x in range(8, 16, 2)])
        before = h.check_all()
        assert any(s >= h.start for s in before.values())
        h.worker.device_copies = 0
        for _ in range(3):
            for _ in range(_STRAY - 1):
                h.launch(_READER)
                h.launch(_OTHER)
            h.sync()
            assert int(h.lease[0]) == _OPEN + _STRAY - 1
            h.launch(_WIDE)
        assert h.check_all() == before
        assert int(h.lease[0]) == _OPEN and h.worker.device_copies == 0
        h.end_loan()
        h.sync()
        assert int(h.lease[0]) == 0 and h.worker.device_copies == 2
        h.check_prefix()
        assert h.check_all() == {i: s for i, s in before.items() if s < h.start}
    finally:
        h.close()


def test_first_reader_waits_past_ring_wrap_and_reinitialization(kernels):
    # 17 transfers across a ring with 16 entries.
    h = _Lease(kernels, 68)
    try:
        h.wide()
        assert int(h.lease[0]) == _OPEN
        with torch.cuda.stream(h.stream):
            h.pool[:h.draft.numel()].zero_()
            seen = torch.empty_like(h.pool[:h.draft.numel()])
        for _ in range(_STRAY - 1):
            h.launch(_READER)
        h.sync()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=h.stream):
            h.launch(_READER)
            seen.copy_(h.pool[:h.draft.numel()])
        h.worker.started.clear()
        h.worker.hold = True
        h.worker.device_copies = 0

        def release():
            h.worker.started.wait(10)
            time.sleep(0.05)
            h.worker.release.set()

        releaser = threading.Thread(target=release)
        releaser.start()
        with torch.cuda.stream(h.stream):
            graph.replay()
        h.sync()
        releaser.join()
        assert h.worker.started.is_set() and h.worker.device_copies == 17
        assert torch.equal(seen.cpu(), h.draft)
        assert h.lease.tolist() == [0, 1, 0, h.checks.numel()]
        for _ in range(6):
            h.launch(_READER)
        h.sync()
        assert h.worker.device_copies == 17
        h.wide()
        h.direct(2, [[7, 8], [9, 10]])
        h.initialize()
        assert int(h.lease[0]) == 0
        h.check_all()
        h.check_prefix()
    finally:
        h.close()


class _EarlyLease(_EarlyHarness, _Lease):
    """Run whole tiled rounds with early copies on a directory that can borrow the draft prefix."""

    def __init__(self, mod, mib):
        self.kind, self.layers = "tiled", _LAYERS
        _Lease.__init__(self, mod, mib)
        assert self.share and int(self.state[2][6]) >= ACTIVE + 2
        self._start_early()


def test_early_copies_stay_in_borrowed_slots_until_the_memory_returns(kernels):
    h, rng = _EarlyLease(kernels, 8), random.Random(91)
    try:
        for loan in range(2):
            h.wide()
            assert int(h.lease[0]) == _OPEN
            h.worker.delay = 0.0002 * loan
            kept = 0
            for _ in range(6):
                needs = [rng.sample(range(EXPERTS), 3) for _ in range(_LAYERS)]
                guesses = [None]
                for layer in range(1, _LAYERS):
                    absent = h.absent(layer)
                    right = [e for e in needs[layer] if e in absent]
                    guesses.append(rng.choice(right if right and rng.random() < 0.6 else absent))
                h.round(needs, guesses)
                slots = h.check_all()
                kept += sum(slots.get(layer * EXPERTS + e, -1) >= h.start
                            for layer, e in enumerate(guesses) if e is not None and e in needs[layer])
            assert kept, "no early copy was kept in borrowed memory"
            before = h.check_all()
            h.end_loan()
            h.sync()
            h.check_prefix()
            assert h.check_all() == {i: s for i, s in before.items() if s < h.start}
            h.round([rng.sample(range(EXPERTS), 3) for _ in range(_LAYERS)], [None] * _LAYERS)
            h.check_all()
            h.check_prefix()
    finally:
        h.close()


def test_small_host_pool_keeps_drafter_resident(kernels):
    h = _Lease(kernels, 8, ram=_TARGET)
    try:
        base = int(h.state[2][5])
        end = int(h.vram_off[base])
        assert end - h.draft.numel() <= h.ram < end
        assert not h.share
        h.wide(128)
        assert int(h.lease[0]) == -1
        h.direct(0, [[0, 1], [4, 5], [8, 9], [11, 12]])
        h.launch(_READER)
        h.sync()
        h.check_prefix()
    finally:
        h.close()


@pytest.mark.parametrize("fault,code", [("completion", 21), ("destination", 22)])
def test_startup_rejects_bad_draft_copy(kernels, fault, code):
    h = _Lease(kernels, 8)
    try:
        if fault == "completion":
            h.worker.fail = True
        else:
            h.worker.disk_extents[-1][-1] ^= 1
        h.launch(_OTHER, init=True)
        h.sync()
        assert h.status.item() == code
        assert int(h.lease[0]) == -2
    finally:
        h.close()


def test_closed_reader_graph_cost(kernels):
    h = _Lease(kernels, 8)
    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=h.stream):
            for _ in range(64):
                h.launch(_READER)
        start, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        with torch.cuda.stream(h.stream):
            graph.replay()
            start.record()
            for _ in range(32):
                graph.replay()
            finish.record()
        h.sync()
        print("closed reader entry in microseconds", start.elapsed_time(finish) * 1000 / (64 * 32))
        assert int(h.lease[0]) == 0
        h.check_prefix()
    finally:
        h.close()
