# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared BF16 router projection and top-k in one SM120 launch."""

from __future__ import annotations

import torch
from b12x.moe import fused_moe
from b12x.preparation.types import plan_from_handle, require_prepared
from ignition.preparation.persistent import persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

from hyperflare_recipes.components.moe import RouterScratch


def sm120_router_layout(source, weight, correction, *, top_k):
    """Check the BF16 layout and device before declaring either routing plan."""
    if (weight is None or correction is None or source.ndim != 2 or weight.ndim != 2
            or source.shape[1] != weight.shape[1]
            or source.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or not source.is_contiguous() or not weight.is_contiguous()
            or weight.device != source.device or correction.device != source.device
            or correction.shape != (weight.shape[0],) or not correction.is_contiguous()
            or correction.dtype not in (torch.float32, torch.bfloat16)):
        return False
    rows, hidden = source.shape
    return (
        fused_moe.supports_fused_router_topk(source.device, rows, hidden, weight.shape[0], top_k)
        and torch.cuda.get_device_capability(source.device) == (12, 0)
        and source.data_ptr() % 16 == weight.data_ptr() % 16 == 0
        and correction.data_ptr() % 16 == 0
    )


@torch.library.custom_op(
    "flare::fused_router_topk_out",
    mutates_args=("partials", "counters", "logits", "selected_logits", "ids", "weights"),
)
def _fused_router_topk_out(
    source: torch.Tensor, weight: torch.Tensor, correction: torch.Tensor, num_valid_tokens: torch.Tensor | None,
    partials: torch.Tensor, counters: torch.Tensor, logits: torch.Tensor, selected_logits: torch.Tensor,
    ids: torch.Tensor, weights: torch.Tensor, scale: float, plan_handle: int,
) -> None:
    state = require_prepared(plan_from_handle(plan_handle), "moe.fused_router_topk", source.device)
    state.run(
        source, weight, partials, counters, selected_logits, ids, weights, router_logits=logits,
        correction_bias=correction, num_valid_tokens=num_valid_tokens, routed_scaling_factor=scale,
    )


@_fused_router_topk_out.register_fake
def _fake_fused_router_topk_out(source, weight, correction, num_valid_tokens, partials, counters,
                               logits, selected_logits, ids, weights, scale, plan_handle):
    pass


class PreparedFusedRouter:
    """Use one prepared b12x router plan with private self-resetting split-K counters."""

    def __init__(self, source, weight, logits, scratch, *, session, name, score_func, renormalize,
                 routed_scaling_factor, correction_bias, num_valid_tokens):
        from b12x.moe._fused_router_topk import FusedRouterTopKQuery, plan_fused_router_topk

        record_numeric_tensor(weight)
        record_numeric_tensor(correction_bias)
        self.weight = weight
        self.correction = correction_bias
        self.scale = float(routed_scaling_factor)
        self.source_shape = tuple(source.shape)
        self.has_valid_tokens = num_valid_tokens is not None
        self.top_k = scratch.ids.shape[1]
        experts, hidden = weight.shape
        self.plan = plan_fused_router_topk(FusedRouterTopKQuery(
            hidden=hidden, experts=experts, top_k=self.top_k, max_rows=source.shape[0],
            score_func=score_func, renormalize=renormalize, has_correction_bias=True,
            bias_dtype=str(correction_bias.dtype).removeprefix("torch."), has_valid_tokens=self.has_valid_tokens,
        ))
        # Plans can be shared across layers. Each call site needs its own zero-initialized arrival state.
        self.counters = persistent_zeros(fused_moe.fused_router_topk_counter_shape(experts), torch.int32, source.device)

        def prepare_call(state):
            partials = torch.empty(state.partials_shape, device=source.device, dtype=torch.float32)
            return state.prepare_call(
                source, weight, partials, self.counters, scratch.selected_logits, scratch.ids, scratch.weights,
                router_logits=logits, correction_bias=correction_bias, num_valid_tokens=num_valid_tokens,
                routed_scaling_factor=self.scale,
            )

        declare(session, (self.plan.request(name=name, prepare_call=prepare_call),))

    def functional(self, *, session):
        # The selected DSMEM and global split-K configurations have different scratch requirements.
        register_finalizer(session, self._bind)
        return self

    def _bind(self):
        state = require_prepared(self.plan, "moe.fused_router_topk", self.weight.device)
        self.partials_shape = state.partials_shape

    def __call__(self, source, *, image_mask=None, num_valid_tokens=None):
        if (source.shape != self.source_shape or source.device != self.weight.device
                or source.dtype != torch.bfloat16 or not source.is_contiguous()):
            raise ValueError("fused router input must preserve the prepared BF16 layout and device")
        if image_mask is not None or (num_valid_tokens is not None) != self.has_valid_tokens:
            raise ValueError("fused router requires the prepared text routing options")
        if num_valid_tokens is not None and (
            num_valid_tokens.device != source.device or num_valid_tokens.dtype != torch.int32
            or num_valid_tokens.shape != (1,)
        ):
            raise ValueError("fused router valid-token count must be one device int32")
        rows = source.shape[0]
        partials = torch.empty(self.partials_shape, dtype=torch.float32, device=source.device)
        logits = torch.empty((rows, self.weight.shape[0]), dtype=torch.float32, device=source.device)
        route = RouterScratch(*(torch.empty((rows, self.top_k), dtype=dtype, device=source.device)
                                for dtype in (torch.float32, torch.int32, torch.float32)))
        _fused_router_topk_out(
            source, self.weight, self.correction, num_valid_tokens, partials, self.counters,
            logits, route.selected_logits, route.ids, route.weights, self.scale, self.plan.handle,
        )
        return logits, route
