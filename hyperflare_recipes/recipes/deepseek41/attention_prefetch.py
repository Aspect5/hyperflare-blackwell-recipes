# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Read-only L2 hints for the dense projections of short single-rank BVT target passes."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch

from hyperflare_recipes.components import side_streams
from hyperflare_recipes.components.collectives import order_barrier
from hyperflare_recipes.components.tiered_moe_kernel import initialize


def _projection_ranges(attention):
    """Return zero-copy physical views of the four MXFP8 matrices and their MMA scales."""
    from hyperflare_recipes.components._l2_prefetch_cute import extract_linear_prefetch_tensors

    output = attention.get("output")
    ranges = []
    for matrix, size in (
        (attention.get("qkv_a"), 5120 * 1792),
        (attention.get("q_b"), 1280 * 32768),
        (getattr(output, "wo_a", None), 8 * 4096 * 1024),
        (getattr(output, "wo_b", None), 8192 * 5120),
    ):
        pair = extract_linear_prefetch_tensors(matrix)
        if tuple(t.nbytes for t in pair) != (size, size // 32):
            return None
        values, scales = pair
        if values.dtype != torch.float8_e4m3fn or scales.element_size() != 1:
            return None
        if any(t.storage_offset() * t.element_size() % 16 for t in pair):
            return None
        ranges.extend(pair)
    return tuple(ranges[:6]), tuple(ranges[6:])


def _issue(launch, producer_stream, inputs, outputs):
    # Shared down and some query projections run on an auxiliary stream.
    # Wait there even when the main-stream callback fires at the indexer.
    if producer_stream is not None:
        device = inputs[0].device
        torch.cuda.current_stream(device).wait_stream(torch.cuda.ExternalStream(producer_stream, device=device))
    launch(inputs)


@dataclass(frozen=True)
class ProjectionPrefetch:
    task: side_streams.Task
    weights: tuple[torch.Tensor, ...]

    @classmethod
    def prepare(cls, launch, weights, *, producer_stream=None):
        purpose = "ds41-next-projections" if len(weights) == 6 else "ds41-output-b"
        task = side_streams.register(
            partial(_issue, launch, producer_stream), purpose, weights[0].device, low_priority=True,
        )
        return cls(task, weights)

    def start(self, anchor):
        token = torch.empty(1, dtype=torch.uint8, device=anchor.device)
        self.task.launch(anchor, self.weights, [token])
        order_barrier(anchor, [token])
        return token

    def finish(self, token, routed):
        # Join the issue kernel after the routed result. No projection waits
        # for cache fill and the hardware may ignore any hint.
        self.task.join(routed, self.weights, [token])
        order_barrier(routed, [token])


def prepare_attention_prefetch(layers, weights, runtime, *, mode):
    """Link adjacent target layers. Keep ordinary scheduling if any boundary is unsupported."""
    if (
        mode not in ("decode", "verify") or len(layers) < 2 or len(layers) != len(weights)
        or not getattr(runtime, "is_bvt33", False) or runtime.config.world_size != 1
        or not runtime.config.share_expert_slots or runtime.device.type != "cuda"
        or torch.cuda.get_device_capability(runtime.device) != (12, 0)
    ):
        return ()
    for layer in layers:
        if (
            not 1 <= layer.tokens <= 16 or layer.concurrent_shared is None
            or not getattr(layer.experts, "_shared_defer", False) or layer.experts.is_tiled_prefill
            or layer.pipelined_attn is not None or layer.pipelined_ffn or layer.persistent_decode is not None
        ):
            return ()
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prepare attention prefetch before CUDA graph capture")
    module = initialize(runtime.cache_dir)
    pairs = []
    for layer in weights[1:]:
        pair = _projection_ranges(layer.attention)
        if pair is None or not all(module.prepare_dense_l2(group) for group in pair):
            return ()
        pairs.append(pair)

    # Each pair belongs to the destination layer. The launch after shared
    # down is anchored on the producer in the preceding layer.
    plans = [None]
    for previous, current, (early, late) in zip(layers[:-1], layers[1:], pairs, strict=True):
        query = getattr(current.attention, "concurrent_query", None)
        plans.append((
            ProjectionPrefetch.prepare(
                module.prefetch_dense_l2, early, producer_stream=previous.concurrent_shared.stream_handle,
            ),
            ProjectionPrefetch.prepare(
                module.prefetch_dense_l2, late, producer_stream=getattr(query, "stream_handle", None),
            ),
        ))
    for layer in layers:
        # Issue demand before shared up/gate, with shared down on the same
        # branch. A deferred shared launch would miss the prefetch window.
        layer.concurrent_shared.defer_launch = False
        layer.shared_expert_schedule = layer.concurrent_shared.schedule
    return tuple(plans)
