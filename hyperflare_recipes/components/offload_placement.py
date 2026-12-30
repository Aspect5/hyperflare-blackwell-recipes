# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Startup placement for tiered experts, independent of the lookahead predictor."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def usage_profile_json(steps: Iterable[tuple[torch.Tensor, int]], *, num_experts: int) -> str:
    """Count distinct routed experts per layer and step in an offline CPU recording.

    Each step supplies integer IDs shaped [layers, rows, top_k] in packed layer
    order and the length of the valid row prefix. Exclude shared experts.
    """
    import torch

    if type(num_experts) is not int or num_experts <= 0:
        raise ValueError("num_experts must be a positive integer")
    counts = None
    for step, (ids, valid_rows) in enumerate(steps):
        if not isinstance(ids, torch.Tensor) or ids.device.type != "cpu" or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"step {step} requires CPU int32 or int64 routed expert IDs")
        if ids.ndim != 3 or not ids.shape[0] or not ids.shape[2]:
            raise ValueError(f"step {step} requires IDs shaped [layers, rows, top_k]")
        layers, rows, _ = ids.shape
        if type(valid_rows) is not int or not 0 <= valid_rows <= rows:
            raise ValueError(f"step {step} has an invalid row count")
        if counts is None:
            counts = torch.zeros((layers, num_experts), dtype=torch.int64, device="cpu")
            used = torch.empty_like(counts, dtype=torch.bool)
        elif layers != counts.shape[0]:
            raise ValueError(f"step {step} has a different layer count")
        if not valid_rows:
            continue
        active = ids[:, :valid_rows].flatten(1).long()
        if active.min() < 0 or active.max() >= num_experts:
            raise ValueError(f"step {step} has an out-of-range routed expert ID")
        # Several rows can use the same copy. Set a bit before counting the step.
        used.zero_().scatter_(1, active, True)
        counts.add_(used)
    if counts is None or not counts.any():
        raise ValueError("expected at least one valid row")
    return json.dumps({"format": "tiered-moe-usage-v1", "counts": counts.tolist()}, separators=(",", ":"))


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate placement field")
    return obj


@dataclass(frozen=True)
class PlacementProfile:
    sha256: str
    layer_weights: tuple[float, ...]
    priority_order: tuple[tuple[int, ...], ...]
    rate_sha256: str | None

    @classmethod
    def read(cls, path: str | Path) -> PlacementProfile:
        raw = Path(path).expanduser().read_bytes()
        data = json.loads(raw, object_pairs_hook=_unique_fields)
        if not isinstance(data, dict):
            raise ValueError("expected a placement object")
        if data.get("format") == "tiered-moe-usage-v1" and data.keys() == {"format", "counts"}:
            counts = data["counts"]
            if not isinstance(counts, list) or not counts or any(
                not isinstance(row, list) or not row or len(row) != len(counts[0])
                or any(type(n) is not int or n < 0 for n in row) or not any(row)
                for row in counts
            ):
                raise ValueError("expected a rectangular table of nonnegative integer counts with demand in every layer")
            # One transfer serves all requests for the same expert in a step. For
            # both uniform and variable sizes the avoided bytes per byte stored
            # are proportional to the number of steps that used the expert.
            order = [sorted(range(len(row)), key=row.__getitem__, reverse=True) for row in counts]
            weights = [sum(row) for row in counts]
            digest = None
        elif data.get("format") == "trellismx-placement-v1" and data.keys() == {
            "format", "rate_sha256", "layer_weights", "priority_order",
        }:
            digest = data["rate_sha256"]
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("invalid placement rate_sha256")
            weights = data["layer_weights"]
            order = data["priority_order"]
            if not isinstance(order, list) or not order or not isinstance(order[0], list):
                raise ValueError("expected priority_order rows")
            ids = list(range(len(order[0])))
            if not ids or any(
                not isinstance(row, list) or any(type(i) is not int for i in row) or sorted(row) != ids
                for row in order
            ):
                raise ValueError("priority_order must list every expert once per layer")
        else:
            raise ValueError("unsupported placement format or fields")

        if not isinstance(weights, list) or len(weights) != len(order) or any(
            type(w) not in (int, float) or not 0 < w < math.inf for w in weights
        ):
            raise ValueError("expected a positive finite weight for each layer")
        try:
            total = math.fsum(weights)
        except OverflowError as exc:
            raise ValueError("placement weight sum overflows") from exc
        shares = tuple(w / total for w in weights)
        # Fast math in directory initialization can flush subnormal shares to zero.
        if min(shares) < 2.0 ** -126:
            raise ValueError("normalized layer weights must be normal FP32 values")
        return cls(hashlib.sha256(raw).hexdigest(), shares, tuple(map(tuple, order)), digest)
