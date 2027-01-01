# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Keep per-route expert results across a transfer wait and reduce in the original route order."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from b12x.preparation.types import plan_from_handle, require_prepared

# FlashInfer's direct P8 kernels keep one FP32 result per route up to this many rows by default.
MAX_ORDERED_ROWS = 16


@triton.jit
def _restore_routes(ready_ids, ready_weights, ready_words, ids, weights, words, HIDDEN: tl.constexpr):
    # A program owns up to 1024 consecutive elements of one route. The first
    # program for a ready route also restores its expert ID and weight bits.
    tiles: tl.constexpr = tl.cdiv(HIDDEN, 1024)
    pid = tl.program_id(0)
    route = pid // tiles
    expert = tl.load(ready_ids + route)
    if expert >= 0:
        column = (pid % tiles) * 1024 + tl.arange(0, 1024)
        offset = route * HIDDEN + column
        data = tl.load(ready_words + offset, mask=column < HIDDEN, other=0)
        tl.store(words + offset, data, mask=column < HIDDEN)
        if pid % tiles == 0:
            tl.store(weights + route, tl.load(ready_weights + route))
            tl.store(ids + route, expert)


def _restore(ready_ids, ready_weights, ready, ids, weights, late):
    if (
        ids.ndim != 2 or ids.dtype != torch.int32 or weights.shape != ids.shape or weights.dtype != torch.float32
        or late.ndim != 2 or late.shape[0] != ids.numel() or late.dtype not in (torch.float32, torch.float16)
        or late.shape[1] * late.element_size() % 4
        or ready_ids.shape != ids.shape or ready_ids.dtype != torch.int32
        or ready_weights.shape != weights.shape or ready_weights.dtype != torch.float32
        or ready.shape != late.shape or ready.dtype != late.dtype
    ):
        raise ValueError("the two P8 passes require matching route tensors")
    buffers = (ready_ids, ready_weights, ready, ids, weights, late)
    if any(t.device != late.device or not t.is_contiguous() or t.data_ptr() % 4 for t in buffers):
        raise ValueError("P8 route buffers must be contiguous and word aligned on the same device")
    spans = sorted((t.data_ptr(), t.data_ptr() + t.nbytes) for t in buffers)
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError("P8 route buffers must be disjoint")
    # Copy bits without loading masked ready rows or adding zeros to valid results.
    words = [t.view(torch.int32) for t in buffers]
    hidden = words[-1].size(1)
    grid = (ids.numel() * triton.cdiv(hidden, 1024),)
    _restore_routes[grid](*words, hidden, num_warps=4)


def ordered_p8_layout(spec, rows):
    """Return the two reusable workspace regions for deterministic direct P8 plans."""
    from b12x.moe._shared.p8.plan import p8_scratch_layout_for, select_arm

    if not (
        2 <= rows <= MAX_ORDERED_ROWS and spec.full_coupled and spec.deterministic_output
        and select_arm(spec, rows) == (True, True)
    ):
        return None
    layout = p8_scratch_layout_for(spec, rows)
    plane = layout.region("route_output")
    if (
        plane.dtype != "float32" or plane.shape != (rows * spec.topk, spec.hidden)
        or plane.nbytes != rows * spec.topk * spec.hidden * 4 or plane.nbytes % 16
        or plane.offset + plane.nbytes != layout.nbytes
    ):
        return None
    return layout, plane


def _windows(spec, rows, arena):
    regions = ordered_p8_layout(spec, rows)
    if regions is None:
        raise ValueError("ordered overlap requires deterministic direct P8 with a final FP32 route plane")
    layout, plane = regions
    if (
        arena.dtype != torch.uint8 or arena.ndim != 1 or not arena.is_contiguous()
        or arena.data_ptr() % 16 or arena.numel() < layout.nbytes + plane.nbytes
    ):
        raise ValueError("ordered P8 overlap needs aligned scratch for the plan and one extra route plane")
    # Shift the first window up by one plane. The second call can then clear
    # its entire window, including masked routes, without touching ready results.
    first = arena.narrow(0, plane.nbytes, layout.nbytes)
    second = arena.narrow(0, 0, layout.nbytes)
    return first, second, layout.view(first, "route_output"), layout.view(second, "route_output")


def _prepared(plan_handle, rows, w13, w2):
    state = require_prepared(plan_from_handle(plan_handle), "moe.decode", w13.device)
    if hasattr(state, "for_tokens"):
        state = state.for_tokens(rows)
    if rows > state.max_tokens:
        raise ValueError("ordered overlap exceeds the prepared P8 capacity")
    entry = state.attachment
    entry.check_runtime()
    runtime = entry.runtime
    if (
        runtime.w13_expert_base_upload.data_ptr() != w13.data_ptr()
        or runtime.w2_expert_base.data_ptr() != w2.data_ptr()
    ):
        raise ValueError("the P8 plan must use the expert bases bound by the transfer kernels")
    return state, runtime, runtime.launch_spec(state.config)


def use_ordered_p8(staged, rows, top_k, hidden, w13, w2):
    """Choose the schedule after tuning, before warmup or graph export."""
    _, _, spec = _prepared(staged.plan.handle, rows, w13, w2)
    regions = ordered_p8_layout(spec, rows)
    return (
        regions is not None and spec.topk == top_k and spec.hidden == hidden
        and staged.workspace_nbytes >= regions[0].nbytes
    )


def _run_routes(source, ids, weights, w13, w2, arena, plan_handle, *, first):
    rows = source.size(0)
    state, runtime, spec = _prepared(plan_handle, rows, w13, w2)
    upper, lower, ready, late = _windows(spec, rows, arena)
    result, fp16 = runtime.run_routed_fc1_fc2(
        weights, ids, scratch=upper if first else lower, x=source, prepacked_input=False,
        config=state.config, reserve_sms=state.reserve_sms,
    )
    expected = ready if first else late
    if (
        fp16 or result.dtype != torch.float32 or result.shape != expected.shape
        or not result.is_contiguous() or result.data_ptr() != expected.data_ptr()
    ):
        raise ValueError("the prepared P8 kernel must write the planned FP32 route plane")
    return runtime, ready, late


@torch.library.custom_op("flare::tiered_moe_start_p8_routes", mutates_args=("arena",))
def _op_start_p8_routes(
    source: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    arena: torch.Tensor,
    plan_handle: int,
) -> None:
    _run_routes(source, ids, weights, w13, w2, arena, plan_handle, first=True)


@_op_start_p8_routes.register_fake
def _fake_start_p8_routes(source, ids, weights, w13, w2, arena, plan_handle) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_finish_p8_routes", mutates_args=("ids", "weights", "arena", "output"),
)
def _op_finish_p8_routes(
    source: torch.Tensor,
    ready_ids: torch.Tensor,
    ready_weights: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    arena: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
) -> None:
    from b12x.moe._shared.p8 import p8_native_kernel as p8

    if (
        output.shape != source.shape or output.device != source.device
        or output.dtype != torch.bfloat16 or not output.is_contiguous() or output.data_ptr() % 16
    ):
        raise ValueError("ordered P8 overlap requires an aligned contiguous BF16 output")
    runtime, ready, late = _run_routes(source, ids, weights, w13, w2, arena, plan_handle, first=False)
    _restore(ready_ids, ready_weights, ready, ids, weights, late)
    # The prepared P8 runtime installs its reducer before capture. Use the same
    # arguments as the single-pass direct arm, including the original row count.
    reduce = runtime._compile_full_coupled_reducer(accumulate_output=False)
    reduce(
        p8._gptr(p8.cutlass.Float32, late),
        p8._gptr(p8.cutlass.Float32, weights.reshape(-1), 4),
        p8._gptr(p8.cutlass.Int32, ids.reshape(-1), 4),
        p8._gptr(p8.cutlass.BFloat16, output),
        source.size(0),
        p8.current_cuda_stream(),
    )


@_op_finish_p8_routes.register_fake
def _fake_finish_p8_routes(
    source, ready_ids, ready_weights, ids, weights, w13, w2, arena, output, plan_handle,
) -> None:
    pass
