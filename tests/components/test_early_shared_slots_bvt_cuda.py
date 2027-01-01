# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA tests for early copies with shared expert slots under BVT v4.1 (BVT33) decode.

A BVT step runs resident experts first and accepts its early copy only in the bind kernel, so the next
layer's request runs while this layer's record is still open. The rounds are those of the TrellisMX test.
"""

from __future__ import annotations

import os
import struct
import time

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA early-copy tests", allow_module_level=True)

from hyperflare_recipes.components.tiered_moe_kernel import (
    initialize as init_tiered_kernel,
)
from tests.components import test_expert_slot_sharing_cuda as base
from tests.components.test_early_shared_slots_cuda import (
    LAYERS,
    _EarlyHarness,
    _quiet,
    test_a_late_wrong_guess_blocks_only_its_own_slot,  # noqa: F401 (collected here with this module's harness)
    test_a_resident_guess_copies_nothing,  # noqa: F401
    test_a_right_guess_crosses_the_link_once_and_can_stay,  # noqa: F401
    test_a_wrong_guess_changes_no_resident,  # noqa: F401
    test_random_rounds_supply_every_expert,  # noqa: F401
)
from tests.components.test_expert_slot_sharing_bvt_cuda import _BvtHarness, _sizes
from tests.components.test_expert_slot_sharing_cuda import ACTIVE, EXPERTS


@pytest.fixture(scope="module")
def kernel_mod(tmp_path_factory):
    return init_tiered_kernel(tmp_path_factory.mktemp("early_slots_bvt_kernel_cache"))


class _BvtEarlyHarness(_BvtHarness, _EarlyHarness):
    def __init__(self, mod, parts: int):
        self._set_parts(parts)
        _EarlyHarness.__init__(self, mod)

    def layer(self, layer: int, experts: list[int], guess: int | None):
        ids = torch.tensor([experts], dtype=torch.int32, device=self.device)
        weights = torch.rand(ids.shape, device=self.device) + 0.1
        out_ids, out_weights = torch.full_like(ids, -1), torch.zeros_like(weights)
        tables = self._tables()
        router, valid = self._ask(layer + 1, guess)
        s, c, a, last = self.state, self.canon, self.active, layer == LAYERS - 1
        assert not (last and guess is not None)
        keep = (s[2], self.pool, self.early, self.vram_off, layer, EXPERTS)
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.mod.tiered_moe_demand_and_remap(
                *s, ids, weights, None, out_ids, out_weights, *a[:5], layer, EXPERTS, ACTIVE, -1, 0,
                *c, a[5], self.parts, 0, 0, self.expected, self.vram_off, self.ram_off, self.rates, self.rate_bytes,
                2, 1, 1, early_state=self.early)
        if not last:
            self.aux.wait_stream(self.stream)
            with torch.cuda.stream(self.aux):
                self.mod.tiered_moe_direct_prefetch(
                    *s, self.hidden[:1], valid, self.scores, router, None, layer + 1, 1, None, None, -1, 0, 1, 2, 48,
                    *c, self.parts, 0, 0, self.expected, self.vram_off, self.ram_off, self.rates, self.rate_bytes, 2,
                    one_expert_top_k=1, early_state=self.early)
        with torch.cuda.stream(self.stream):
            self._bind_hits(layer, tables)
            first = self._snapshot(tables)
            self._bind(layer, tables, 1, early_state=self.early)
        if not last:
            self.aux.wait_stream(self.stream)
            with torch.cuda.stream(self.aux):
                self.mod.tiered_moe_early_keep(*keep)
        with torch.cuda.stream(self.stream):
            second = self._snapshot(tables)
            hits = self._snapshot(first[1])
            if last:
                self.mod.tiered_moe_early_keep(*keep)
            else:
                self.stream.wait_stream(self.aux)
            self.mod.tiered_moe_early_publish(
                s[0], s[1], s[2], s[3], s[4], s[13], s[15], s[16], s[17], s[18], s[20], s[21],
                c[0], c[1], self.expected, self.early, layer, EXPERTS, int(last))

        def check(_held=(tables, router, valid)):
            assert torch.equal(out_ids, ids) and torch.equal(out_weights, weights)
            one, two = self._bound(first), self._bound(second)
            assert not set(one) & set(two) and sorted(one + two) == sorted(experts), (layer, one, two, experts)
            self._check(layer, one, first, "first pass")
            self._check(layer, one, hits, "hit during the second pass")
            self._check(layer, two, second, "second pass")

        return check


@pytest.fixture(params=[1, 2], ids=["one_part", "two_parts"])
def harness(kernel_mod, request, monkeypatch):
    monkeypatch.setattr(base, "RATE_BYTES", _sizes(request.param))
    h = _BvtEarlyHarness(kernel_mod, request.param)
    yield h
    h.close()


def test_a_held_early_copy_does_not_delay_the_first_pass(harness):
    """Layer 1 starts while its early copy is still on the link. Its resident expert must not wait for it."""
    h = harness
    hit, guess = h.residents(1)[0], h.absent(1)[0]
    h.worker.hold = True
    first_layer = h.layer(0, _quiet(h)[0], guess)
    tables, done = h._tables(), torch.cuda.Event()
    ids = torch.tensor([[hit, guess]], dtype=torch.int32, device=h.device)
    weights, out_ids, out_weights = torch.ones((1, 2), device=h.device), torch.zeros_like(ids), torch.zeros((1, 2), device=h.device)
    h.stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(h.stream):
        h.mod.tiered_moe_demand_and_remap(
            *h.state, ids, weights, None, out_ids, out_weights, *h.active[:5], 1, EXPERTS, ACTIVE, -1, 0,
            *h.canon, h.active[5], h.parts, 0, 0, h.expected, h.vram_off, h.ram_off, h.rates, h.rate_bytes,
            2, 1, 1, early_state=h.early)
        h._bind_hits(1, tables)
        first = h._snapshot(tables)
        done.record()
    assert h.worker.started.wait(20)
    deadline = time.monotonic() + 20
    while not done.query() and time.monotonic() < deadline:
        time.sleep(0.001)
    overlapped = done.query() and h.worker.device_copies == 0
    h.worker.release.set()
    with torch.cuda.stream(h.stream):
        h._bind(1, tables, 1, early_state=h.early)
        second = h._snapshot(tables)
    h.stream.synchronize()
    first_layer()
    assert overlapped, "the first pass waited for the early copy"
    assert h._bound(first) == [hit] and h._bound(second) == [guess]
    h._check(1, [hit], first, "first pass")
    h._check(1, [guess], second, "second pass")


def test_the_next_request_goes_out_while_this_layers_copy_is_held(harness):
    """Layer 0 waits for its own miss. Layer 1's early copy is sent meanwhile, and both are used."""
    h, needs, guesses = harness, _quiet(harness), [None] * LAYERS
    miss, guess = h.absent(0)[0], h.absent(1)[0]
    needs[0], needs[1], guesses[1] = [*needs[0], miss], [*needs[1], guess], guess
    sent = lambda: struct.unpack_from("<Q", h.worker.host_buf, 64)[0]
    before = sent()
    h.worker.hold = True
    checks = [h.layer(0, needs[0], guess)]
    deadline = time.monotonic() + 20
    while sent() < before + 2 and time.monotonic() < deadline:
        time.sleep(0.001)
    both = sent() == before + 2 and h.worker.device_copies == 0
    h.worker.release.set()
    checks += [h.layer(l, needs[l], None) for l in range(1, LAYERS)]
    h.stream.synchronize()
    for check in checks:
        check()
    h.worker.wait_idle()
    assert both, "the early copy waited for this layer's own copy"
    assert h.worker.device_copies == 2
    assert not h.early.any()
    h.check_directory()
