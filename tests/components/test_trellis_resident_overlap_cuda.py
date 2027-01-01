# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TrellisMX decode over pinned slots, including cookies published after the first pass."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA overlap tests", allow_module_level=True)

from hyperflare_recipes.components.tiered_moe.experts import PreparedTieredRoutedExperts
from hyperflare_recipes.components.tiered_moe_kernel import initialize
from tests.components.test_tiered_moe_offload_cuda import (
    _alloc_varrate_harness,
    _VarRateHostTransferWorker,
)


@pytest.fixture(scope="module")
def kernel_cache(tmp_path_factory):
    cache = tmp_path_factory.mktemp("p8_overlap")
    initialize(cache)
    return str(cache)


class _Decode:
    """Run the production demand, split, bind, unpack and merge with a controlled copy."""

    def __init__(self, cache, rows, top_k, hidden, sizes, rates, atoms=1):
        device = torch.device("cuda:0")
        experts, routes = len(rates), rows * top_k
        offsets = [0]
        for rate in rates:
            offsets.append(offsets[-1] + sizes[rate])
        self.offsets = offsets
        (self.control, self.pool, _, _, _, vram, ram, state, canon, active) = _alloc_varrate_harness(
            device=device, L=1, E=experts, num_rates=len(sizes), device_pool_bytes=offsets[-1], s_active=routes,
        )
        # Initialize a valid mapped header. No worker thread or wait for a host callback is
        # required. Every route below is pinned or already in flight when demand starts.
        worker = _VarRateHostTransferWorker(
            control=self.control, device_pool=self.pool, device_completions=state[1],
            disk_extents=[], host_pool_bytes=0,
        )
        worker.stop()
        self.state, self.canon = state, canon
        vram.copy_(torch.tensor(offsets[:-1], dtype=torch.int64))
        state[2][:11] = torch.tensor([1, experts, max(sizes), experts, 0, experts, 0, 1, 0, 1 << 40, 1])
        state[2][17] = experts
        p = PreparedTieredRoutedExperts.__new__(PreparedTieredRoutedExperts)
        p.runtime = SimpleNamespace(
            config=SimpleNamespace(num_experts=experts, predictor_mode="none"),
            cache_dir=cache, num_rates=len(sizes), dir_meta=state[2],
            _state_reads=[*state[:2], *state[3:], *canon], active_count=active[0], _active_reads=active[1:],
            feat_scratch=torch.zeros(1, device=device), vram_slot_byte_off=vram, ram_slot_byte_off=ram,
            expert_rate_all=torch.tensor(rates, dtype=torch.int32, device=device),
            rate_bytes=torch.tensor(sizes, dtype=torch.int64, device=device), device_pool=self.pool,
            trellis_unpack_scratch=torch.empty((1, max(sizes)), dtype=torch.uint8, device=device),
            vram_slot_needs_unpack=canon[5], prefill_active_flag=torch.zeros(1, dtype=torch.int32, device=device),
        )
        p._is_trellis_p8 = p._is_functional = True
        p._atoms_per_expert, p._atom_bytes, p._sfb_bytes = atoms, 0, 0
        p._hidden_size, p._slab_bytes, p._layer_handle = hidden, 0, 0
        p.tokens, p.s_active, p.top_k = rows, routes, top_k
        p.is_tiled_prefill = p._use_direct_pool_decode = False
        p._layer_w13_base_upload = torch.zeros(2 * experts, dtype=torch.int64, device=device)
        p._layer_w2_base = torch.zeros(experts, dtype=torch.int64, device=device)
        self.layer = p

    def reset(self, pending, unpack=()):
        state = self.state
        state[1].zero_()
        for idx in (5, 7, 16):
            state[idx].fill_(-1)
        for idx in (6, 8, 17):
            state[idx].zero_()
        for buf in self.canon:
            buf.zero_()
        owned = torch.arange(state[3].numel(), dtype=torch.int32, device=self.pool.device)
        state[3].copy_(owned)
        state[13].copy_(owned)
        for e in pending:
            state[3][e] = state[13][e] = -1
            state[5][e] = e
            state[7][e] = state[16][e] = 2 * e
            state[8][e] = state[17][e] = 71
            self.canon[0][e] = self.canon[2][e] = 2
        for e in unpack:
            self.canon[5][e] = 1
        self.layer._layer_w13_base_upload.zero_()
        self.layer._layer_w2_base.zero_()


def _p8_inputs(path, experts):
    from hyperflare_recipes.recipes.deepseek41.trellismx import (
        load_trellismx_layer_payload,
        resolve_trellismx_source,
    )
    from tests.recipes.test_deepseek41_persistent_decode_cuda import _write_synthetic_trellismx_sidecar

    _write_synthetic_trellismx_sidecar(path, num_layers=1, num_experts=experts)
    source = resolve_trellismx_source(path, world_size=1, num_layers=1)
    assert source is not None
    tensors, meta = load_trellismx_layer_payload(source, layer=0, rank=0)
    keys = meta["rate_set"].split(",")
    rates = tensors["expert_rate_u8"].tolist()
    slots = tensors["expert_slot_u16"].tolist()
    sizes = [3 * tensors[f"w2_trellis_{key}"][0].nbytes for key in keys]
    slabs = []
    for r, s in zip(rates, slots, strict=True):
        gate, up = tensors[f"w13_trellis_{keys[r]}"][:, s]
        down = tensors[f"w2_trellis_{keys[r]}"][s]
        buf = torch.cat([t.reshape(-1).view(torch.uint8) for t in (gate, up, down)])
        assert buf.numel() == sizes[r]
        slabs.append(buf)
    return tensors, meta, rates, sizes, slabs


def test_ordered_overlap_native_p8(kernel_cache, tmp_path, monkeypatch):
    """Replay delayed copies and compare every output bit to one call of the same prepared plan.

    Above eight rows, production splits the routes in the tiled planner. The two passes and the sum are these.
    """
    from b12x.moe.fused_moe.trellismx_p8 import prepare_trellismx_p8_external_experts
    from b12x.moe.fused_moe.trellismx_p8_runtime import P8NativeTPMoE, P8TensorSource, in_tree_p8_backend
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.tiered_moe import experts as dispatch
    from hyperflare_recipes.recipes.deepseek41.trellismx import ds41_inline_csf_options

    experts, top_k, hidden, inter = 16, 6, 5120, 2304
    tensors, meta, rates, sizes, slabs = _p8_inputs(tmp_path, experts)
    h = _Decode(kernel_cache, 16, top_k, hidden, sizes, rates)
    device = h.pool.device
    try:
        p = h.layer
        cpu = torch.cat(slabs).pin_memory()
        h.pool.copy_(cpu, non_blocking=True)
        pool = P8NativeTPMoE(
            P8TensorSource(tensors, meta), layer=0, tp_rank=0, world_size=1, device=device,
            topk=top_k, hidden=hidden, intermediate=inter, swiglu_limit=10.0, external_stream_pool=h.pool,
            options=ds41_inline_csf_options(local_intermediate=inter),
        )
        p._layer_w13_base_upload, p._layer_w2_base = pool.w13_expert_base_upload, pool.w2_expert_base
        attached = prepare_trellismx_p8_external_experts(
            pool, meta, top_k=top_k, global_intermediate_size=inter, backend=in_tree_p8_backend(),
        )
        h.reset(())
        gen = torch.Generator(device=device).manual_seed(2938)
        source = (torch.randn(16, hidden, device=device, generator=gen) * 0.125).bfloat16()
        ids = (torch.arange(16 * top_k, dtype=torch.int32, device=device) % experts).reshape(16, top_k)
        weights = torch.randn((16, top_k), device=device, generator=gen).softmax(dim=1)
        valid = torch.full((1,), 8, dtype=torch.int32, device=device)
        start = dispatch._op_start_p8_routes

        def publish_after_ready(*args):
            start(*args)
            if boundary < cpu.numel():
                h.pool[boundary:].copy_(cpu[boundary:], non_blocking=True)
                h.state[1].fill_(71)

        monkeypatch.setattr(dispatch, "_op_start_p8_routes", publish_after_ready)
        split = dispatch._op_split_p8

        def split_any_rows(*args):
            """The split kernel takes up to eight rows, so split a wider step in two halves."""
            routes, flag = args[9:13], args[13]
            count = routes[0].shape[0]
            if count <= 8:
                return split(*args)
            halves = []
            for part in (slice(0, count // 2), slice(count // 2, count)):
                split(*args[:9], *(t[part] for t in routes), *args[13:])
                halves.append(flag.clone())
            flag.copy_(torch.maximum(*halves))

        monkeypatch.setattr(dispatch, "_op_split_p8", split_any_rows)
        with RecordedPreparationSession(
            device=device, checkpoint="trellismx-p8-synthetic", workload_schema="ordered-resident",
            numerical_policy="default", autotune_effort="off", compile_workers=1,
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            plans = {
                rows: PreparedRoutedExperts(
                    source[:rows], attached, ids[:rows], weights[:rows], torch.empty_like(source[:rows]),
                    session=session, name=f"ordered_{rows}", workspace=arena,
                ).functional(session=session)
                for rows in (*range(2, 9), 9, 12, 16)
            }
            session.tune(show_progress=False)
            session.freeze()
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for rows, staged in plans.items():
                    p.tokens, p.staged = rows, staged
                    inputs = (source[:rows], ids[:rows], weights[:rows])
                    for cutoff in (experts, 3, 0):
                        boundary = h.offsets[cutoff]
                        p._finalize_ordered_p8()
                        assert p._ordered_plan
                        valid.fill_(rows)
                        h.reset(range(cutoff, experts))
                        h.pool[boundary:].zero_()
                        p(*inputs, num_valid_tokens=valid)
                        h.reset(range(cutoff, experts))
                        graph = torch.cuda.CUDAGraph()
                        with session.capture(), torch.cuda.graph(graph, stream=stream):
                            actual = p(*inputs, num_valid_tokens=valid)
                        # Capture fixes the overlap schedule. The control uses the
                        # original wait and the same plan, source and route tensors.
                        p._ordered_plan = False
                        for count in (rows, 1, 0, rows):
                            source.normal_(std=0.125, generator=gen)
                            valid.fill_(count)
                            h.reset(())
                            expected = p(*inputs, num_valid_tokens=valid)
                            h.reset(range(cutoff, experts))
                            h.pool[boundary:].zero_()
                            graph.replay()
                            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                            assert torch.isfinite(expected).all()
                            assert bool(expected.any()) == (count > 0)
                            assert p.runtime.prefill_active_flag.item() == int(count > 0 and cutoff < experts)
    finally:
        torch.cuda.synchronize(device)
        h.control.close()


@pytest.fixture(scope="module")
def review_decode(kernel_cache, tmp_path_factory):
    """One prepared eight-row plan for both the control and the captured split."""
    from b12x.moe.fused_moe.trellismx_p8 import prepare_trellismx_p8_external_experts
    from b12x.moe.fused_moe.trellismx_p8_runtime import P8NativeTPMoE, P8TensorSource, in_tree_p8_backend
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.recipes.deepseek41.trellismx import ds41_inline_csf_options

    rows, experts, top_k, hidden, inter = 8, 16, 6, 5120, 2304
    path = tmp_path_factory.mktemp("review_p8")
    tensors, meta, rates, sizes, slabs = _p8_inputs(path, experts)
    h = _Decode(kernel_cache, rows, top_k, hidden, sizes, rates, atoms=2)
    device = h.pool.device
    try:
        p = h.layer
        canonical = torch.cat(slabs).to(device)
        h.pool.copy_(canonical)
        pool = P8NativeTPMoE(
            P8TensorSource(tensors, meta), layer=0, tp_rank=0, world_size=1, device=device,
            topk=top_k, hidden=hidden, intermediate=inter, swiglu_limit=10.0, external_stream_pool=h.pool,
            options=ds41_inline_csf_options(local_intermediate=inter),
        )
        p._layer_w13_base_upload, p._layer_w2_base = pool.w13_expert_base_upload, pool.w2_expert_base
        attached = prepare_trellismx_p8_external_experts(
            pool, meta, top_k=top_k, global_intermediate_size=inter, backend=in_tree_p8_backend(),
        )
        h.reset(())
        gen = torch.Generator(device=device).manual_seed(2938)
        source = (torch.randn(rows, hidden, device=device, generator=gen) * 0.125).bfloat16()
        # Three separate rows per expert, with both ready and late routes in the same row.
        ids = (torch.arange(rows * top_k, dtype=torch.int32, device=device) % experts).reshape(rows, top_k)
        weights = torch.randn((rows, top_k), device=device, generator=gen).softmax(dim=1)
        with RecordedPreparationSession(
            device=device, checkpoint="trellismx-p8-synthetic", workload_schema="ordered-resident",
            numerical_policy="default", autotune_effort="off", compile_workers=1,
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            p.staged = PreparedRoutedExperts(
                source, attached, ids, weights, torch.empty_like(source),
                session=session, name="ordered_review", workspace=arena,
            ).functional(session=session)
            session.tune(show_progress=False)
            session.freeze()
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                yield h, session, slabs, canonical, source, ids, weights, gen
    finally:
        torch.cuda.synchronize(device)
        h.control.close()


def _two_atoms(slab, hidden):
    """Invert the independent CPU reference. Gate and up interleave by K tile, down by atom."""
    from tests.components.test_tiered_moe_offload_cuda import _ref_unpack_trellismx_atoms

    gate, up, down = slab.chunk(3)
    tiles = hidden // 16
    raw = torch.cat([
        gate.reshape(tiles, 2, -1).transpose(0, 1).reshape(2, -1),
        up.reshape(tiles, 2, -1).transpose(0, 1).reshape(2, -1),
        down.reshape(2, -1),
    ], dim=1).flatten()
    assert not torch.equal(raw, slab)
    assert torch.equal(_ref_unpack_trellismx_atoms(raw, atoms_per_expert=2, hidden_size=hidden), slab)
    return raw


def _check_split(model, patch, *, unpack=(), pending=(), failed=(), missing=()):
    from hyperflare_recipes.components.tiered_moe import experts as dispatch

    h, session, slabs, canonical, source, ids, weights, gen = model
    p = h.layer
    p._atoms_per_expert = 2 if unpack else 1
    p._finalize_ordered_p8()
    assert p._ordered_plan
    stream = torch.cuda.current_stream()
    valid = torch.full((1,), ids.size(0), dtype=torch.int32, device=ids.device)
    raw = {e: _two_atoms(slabs[e], source.size(1)).to(ids.device) for e in unpack}
    start, finish, split = dispatch._op_start_p8_routes, dispatch._op_finish_p8_routes, dispatch._op_split_p8
    before, after = {}, {}
    dropped = (*failed, *missing)
    assert set(failed) <= set(pending)
    assert not (set(unpack) & set(pending) or set(missing) & set(pending))

    def region(e):
        return slice(h.offsets[e], h.offsets[e + 1])

    def reset():
        # Unpack works in place. Restore bytes, tickets and flags even before replays.
        h.reset(pending, unpack)
        h.pool.copy_(canonical)
        for e, data in raw.items():
            h.pool[region(e)].copy_(data)
        for e in pending:
            h.pool[region(e)].zero_()
        for e in missing:
            # No binding, inflight slot, bypass ring or eligible replacement in this rate bucket.
            h.state[3][e] = h.state[13][e] = -1
        for e in dropped:
            h.pool[region(e)].fill_(0xA5)
            # Poison the previous binding with a valid, different expert of the same size.
            other = e - 4
            assert other >= 0 and slabs[other].numel() == slabs[e].numel()
            base, stride = h.offsets[other] // 4, slabs[other].numel() // 12
            p._layer_w13_base_upload[2 * e] = base
            p._layer_w13_base_upload[2 * e + 1] = base + stride
            p._layer_w2_base[e] = base + 2 * stride
        p.runtime.prefill_active_flag.fill_(-1)

    def observe_split(*args):
        active = p.runtime._active_reads
        before["demand"] = tuple(t.clone() for t in active[:3])
        split(*args)
        before["late"] = (args[11].clone(), args[12].clone())

    def publish(*args):
        start(*args)
        for e in pending:
            if e not in failed:
                h.pool[region(e)].copy_(canonical[region(e)])
            # Publish on this stream only after the split and the resident kernels.
            # Fail just the second ticket in the two-command group.
            # Scalar subscript assignment can stage an unpinned CPU scalar during capture.
            h.state[1][2 * e].fill_(71)
            h.state[1][2 * e + 1].fill_(71 - (1 << 63) if e in failed else 71)

    def observe_finish(*args):
        # Finish merges in place, so take separate snapshots on entry and exit.
        after["ready"] = (args[1].clone(), args[2].clone())
        after["late"] = (args[3].clone(), args[4].clone())
        finish(*args)
        after["merged"] = (args[3].clone(), args[4].clone())

    def omit(experts):
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for e in experts:
            mask |= ids == e
        return ids.masked_fill(mask, -1), weights.masked_fill(mask, 0.0)

    def check_routes(actual, expected):
        assert torch.equal(actual[0], expected[0])
        assert torch.equal(actual[1].view(torch.int32), expected[1].view(torch.int32))

    patch.setattr(dispatch, "_op_split_p8", observe_split)
    patch.setattr(dispatch, "_op_start_p8_routes", publish)
    patch.setattr(dispatch, "_op_finish_p8_routes", observe_finish)
    reset()
    p(source, ids, weights, num_valid_tokens=valid)
    reset()
    graph = torch.cuda.CUDAGraph()
    with session.capture(), torch.cuda.graph(graph, stream=stream):
        actual = p(source, ids, weights, num_valid_tokens=valid)
    p._ordered_plan = False
    late = set(unpack) | set(pending)
    all_experts = set(range(len(slabs)))
    control = omit(dropped)
    for _ in range(2):
        source.normal_(std=0.125, generator=gen)
        # Ordinary one-pass execution with good weights and only the dropped routes masked.
        h.reset(())
        h.pool.copy_(canonical)
        expected = p(source, *control, num_valid_tokens=valid)
        reset()
        graph.replay()
        assert p.runtime.prefill_active_flag.item() == int(bool(late))
        assert not h.canon[5].any()
        if unpack:
            assert (h.state[4] == -1).all()
            assert torch.equal(h.pool, canonical)
        active, slots, tickets = before["demand"]
        assert h.layer.runtime.active_count.item() == len(slabs)
        for e in missing:
            u, = (active[:len(slabs)] == e).nonzero().flatten().tolist()
            assert slots[u].item() == tickets[u].item() == -1
        for e in dropped:
            assert h.state[3][e].item() == h.state[5][e].item() == -1
        check_routes(before["late"], omit(all_experts - late))
        check_routes(after["ready"], omit(late | set(missing)))
        check_routes(after["late"], omit(all_experts - (late - set(failed))))
        check_routes(after["merged"], control)
        assert torch.isfinite(expected).all() and expected.any()
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_two_atom_resident_unpack(review_decode, monkeypatch):
    """Two flagged hits overflow one scratch slot, alone and beside delayed copies."""
    for pending in ((), (12, 15)):
        with monkeypatch.context() as patch:
            _check_split(review_decode, patch, unpack=(1, 6), pending=pending)


def test_copy_failure_after_split(review_decode, monkeypatch):
    """Two multi-row experts fail together, first beside good copies and then by themselves."""
    for pending in ((8, 9, 12, 15), (8, 9)):
        with monkeypatch.context() as patch:
            _check_split(review_decode, patch, pending=pending, failed=(8, 9))


def test_unsubmitted_demand(review_decode, monkeypatch):
    """A demand with neither slot nor ticket must never read the previous binding."""
    _check_split(review_decode, monkeypatch, missing=(10,), pending=(12,))
