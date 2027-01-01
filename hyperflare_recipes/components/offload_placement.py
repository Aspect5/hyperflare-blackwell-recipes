# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Startup placement for tiered experts, independent of the lookahead predictor."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from typing import TYPE_CHECKING

from hyperflare_recipes.components.expert_placement import count_expert_steps, expert_size_digest as rate_digest

if TYPE_CHECKING:
    import torch


def usage_profile_json(steps: Iterable[tuple[torch.Tensor, int]], *, num_experts: int) -> str:
    """Count distinct routed experts per layer and step in an offline CPU recording.

    Each step supplies integer IDs shaped [layers, rows, top_k] in packed layer
    order and the length of the valid row prefix. Exclude shared experts.
    """
    counts = count_expert_steps(steps, num_experts=num_experts)
    return json.dumps({"format": "tiered-moe-usage-v1", "counts": counts.tolist()}, separators=(",", ":"))


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate placement field")
    return obj


def _read_table(raw: bytes) -> dict:
    """Read a standalone safetensors table and its metadata from the same bytes we hash."""
    from safetensors import SafetensorError
    from safetensors.numpy import load

    try:
        tensors = load(raw)
    except (SafetensorError, TypeError, KeyError) as exc:
        raise ValueError("invalid placement safetensors") from exc
    if tensors.keys() != {"knapsack.layer_weights", "knapsack.priority_order"}:
        raise ValueError("expected a standalone placement table. Use --offload-predictor-weights for a predictor")
    # load() validates the header but does not expose its metadata.
    length = int.from_bytes(raw[:8], "little")
    metadata = json.loads(raw[8:8 + length], object_pairs_hook=_unique_fields).get("__metadata__", {})
    return {
        "format": "safetensors",
        "rate_sha256": metadata.get("rate_sha256"),
        "layer_weights": tensors["knapsack.layer_weights"].tolist(),
        "priority_order": tensors["knapsack.priority_order"].tolist(),
    }


@dataclass(frozen=True)
class PlacementProfile:
    sha256: str
    layer_weights: tuple[float, ...]
    priority_order: tuple[tuple[int, ...], ...]
    rate_sha256: str | None

    @classmethod
    def read(cls, path: str | Path) -> PlacementProfile:
        path = Path(path).expanduser()
        raw = path.read_bytes()
        table = path.suffix == ".safetensors"
        data = _read_table(raw) if table else json.loads(raw, object_pairs_hook=_unique_fields)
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
        elif (table or data.get("format") in ("trellismx-placement-v1", "bvt33-placement-v1")) and data.keys() == {
            "format", "rate_sha256", "layer_weights", "priority_order",
        }:
            digest = data["rate_sha256"]
            if not (table and digest is None) and (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)):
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
        shares = tuple(struct.unpack("<f", struct.pack("<f", w / total))[0] for w in weights)
        # Fast math in directory initialization can flush subnormal shares to zero.
        if min(shares) < 2.0 ** -126:
            raise ValueError("normalized layer weights must be normal FP32 values")
        return cls(hashlib.sha256(raw).hexdigest(), shares, tuple(map(tuple, order)), digest)

    def check_rates(
        self, rate_bytes: Sequence[int], expert_rates: Sequence[Sequence[int]], *, world_size: int = 1,
    ) -> None:
        """Match full byte sizes, rate classes and packed order against equal per-rank slices."""
        if len(expert_rates) != len(self.layer_weights) or any(
            len(row) != len(self.priority_order[0]) for row in expert_rates
        ):
            raise ValueError("offload placement dimensions do not match the packed experts")
        if self.rate_sha256 is not None and self.rate_sha256 != rate_digest(
            rate_bytes, expert_rates, world_size=world_size,
        ):
            raise ValueError("offload placement rate_sha256 does not match the packed experts")
