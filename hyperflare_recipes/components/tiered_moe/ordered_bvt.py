# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Run BVT pair-table experts (PAIR8K and HYB-E4M3) in two passes around a transfer wait.

The split, the wait and the masking of failed copies are the TrellisMX ones and don't depend
on the weight format. Only the calls below know how BVT experts are bound and launched.
"""

from __future__ import annotations

import torch

from b12x.preparation.types import plan_from_handle, require_prepared

from hyperflare_recipes.components.tiered_moe.ordered_p8 import MAX_ORDERED_ROWS, _restore


def _bind(slot_words: torch.Tensor, part_offsets: torch.Tensor, bound_offsets: torch.Tensor) -> None:
    """Turn the first uint32 index of each expert's slot into a byte offset for every part."""
    torch.add(part_offsets, slot_words[::2], alpha=4, out=bound_offsets)


def _prepared(plan_handle, rows, device):
    state = require_prepared(plan_from_handle(plan_handle), "moe.decode", device)
    if hasattr(state, "for_tokens"):
        state = state.for_tokens(rows)
    if rows > state.max_tokens:
        raise ValueError("ordered overlap exceeds the prepared BVT capacity")
    state.attachment.check_runtime()
    return state, state.attachment.runtime


def use_ordered_bvt(experts, rows, top_k, hidden, part_offsets, bound_offsets) -> bool:
    """Choose the schedule after tuning, before warmup or graph export."""
    if part_offsets.shape != (2 * len(experts), part_offsets.size(-1)) or bound_offsets.shape != part_offsets.shape:
        raise ValueError("BVT overlap requires W1 and W2 byte offsets for every prepared call")
    for half, prepared in enumerate(experts):
        state, runtime = _prepared(prepared.plan.handle, rows, bound_offsets.device)
        if not hasattr(runtime, "reduce_routes"):
            return False  # TrellisMX, or a FlashInfer build without caller-owned route planes
        spec = runtime.launch_spec(state.config)
        if (
            not 2 <= rows <= MAX_ORDERED_ROWS or (runtime.topk, runtime.hidden) != (top_k, hidden) or hidden % 8
            or spec.arm in ("ws_fp16", "ws_f32") or rows > spec.regime1_max_m
        ):
            return False
        # A deserialized plan can hold copies. The passes must read the bases bound here.
        for part, offsets in ((half, runtime.w1_expert_offsets), (len(experts) + half, runtime.w2_expert_offsets)):
            if offsets.data_ptr() != bound_offsets[part].data_ptr():
                raise ValueError("the BVT plan must use the part offsets bound by the transfer kernels")
    return True


def _windows(arena, rows, top_k, hidden, calls):
    """Split the arena into the shared scratch and a ready and a late FP16 plane for each call."""
    plane = rows * top_k * hidden * 2
    size = arena.numel() - 2 * calls * plane
    if (
        arena.dtype != torch.uint8 or arena.ndim != 1 or not arena.is_contiguous()
        or arena.data_ptr() % 256 or size <= 0 or size % 256
    ):
        raise ValueError("ordered BVT overlap needs 256-byte aligned scratch and two route planes for each call")
    planes = arena[size:].view(torch.float16).view(calls, 2, rows, top_k, hidden)
    return arena[:size], planes


@torch.library.custom_op("flare::tiered_moe_start_bvt_routes", mutates_args=("bound_offsets", "arena"))
def _op_start_bvt_routes(
    source: torch.Tensor,
    ids: torch.Tensor,
    slot_words: torch.Tensor,
    part_offsets: torch.Tensor,
    bound_offsets: torch.Tensor,
    arena: torch.Tensor,
    plan_handles: list[int],
) -> None:
    rows, top_k = ids.shape
    scratch, planes = _windows(arena, rows, top_k, source.size(1), len(plan_handles))
    _bind(slot_words, part_offsets, bound_offsets)
    for call, handle in enumerate(plan_handles):
        state, runtime = _prepared(handle, rows, source.device)
        # Calls share the scratch and the input, so only the first one packs it.
        runtime.run_routed_fc1_fc2(
            None, ids, scratch=scratch, config=state.config, reserve_sms=state.reserve_sms,
            x=source, prepacked_input=call > 0, route_output=planes[call, 0],
        )


@_op_start_bvt_routes.register_fake
def _fake_start_bvt_routes(source, ids, slot_words, part_offsets, bound_offsets, arena, plan_handles) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_finish_bvt_routes", mutates_args=("ids", "weights", "bound_offsets", "arena", "output"),
)
def _op_finish_bvt_routes(
    ready_ids: torch.Tensor,
    ready_weights: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    slot_words: torch.Tensor,
    part_offsets: torch.Tensor,
    bound_offsets: torch.Tensor,
    arena: torch.Tensor,
    output: torch.Tensor,
    plan_handles: list[int],
) -> None:
    rows, top_k = ids.shape
    scratch, planes = _windows(arena, rows, top_k, output.size(1), len(plan_handles))
    _bind(slot_words, part_offsets, bound_offsets)
    calls = [_prepared(handle, rows, output.device) for handle in plan_handles]
    for (state, runtime), (_, late) in zip(calls, planes, strict=True):
        runtime.run_routed_fc1_fc2(
            None, ids, scratch=scratch, config=state.config, reserve_sms=state.reserve_sms,
            prepacked_input=True, route_output=late,
        )
    # Restoring also puts the ready IDs and weights back, so every late pass is launched before it.
    for call, ((state, runtime), (ready, late)) in enumerate(zip(calls, planes, strict=True)):
        _restore(ready_ids, ready_weights, ready.flatten(0, 1), ids, weights, late.flatten(0, 1))
        part = torch.empty_like(output) if call else output
        runtime.reduce_routes(late, ids, weights, part, config=state.config)
        if call:
            output.add_(part)


@_op_finish_bvt_routes.register_fake
def _fake_finish_bvt_routes(
    ready_ids, ready_weights, ids, weights, slot_words, part_offsets, bound_offsets, arena, output, plan_handles,
) -> None:
    pass
