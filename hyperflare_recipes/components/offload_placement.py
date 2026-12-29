# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Startup placement for tiered experts, independent of the lookahead predictor."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re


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
