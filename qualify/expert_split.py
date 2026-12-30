# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check a split expert projection before routing weights or row reduction.

One capture covers a single layer and step. Compare the same route in the
independent full projection, the worker, the merged plane and a worker replay.
A second replay with the reference down-projection input isolates the effect
of changing that input. The two effects can reinforce or cancel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def _tensor(value, name, dtypes, shape=None):
    if not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.layout != torch.strided:
        raise ValueError(f"{name} must be a strided CPU tensor")
    if value.dtype not in dtypes or not value.numel() or (shape is not None and value.shape != shape):
        raise ValueError(f"invalid {name} shape or dtype")
    return value


def _words(value):
    # Numeric equality loses the sign of zero and rejects matching poisoned padding.
    return value.view(torch.int32 if value.element_size() == 4 else torch.int16)


def _difference(actual, expected, denominator):
    delta = actual.double() - expected.double()
    norm = torch.linalg.vector_norm(delta).item()
    changed = _words(actual) != _words(expected)
    signs = ((actual < 0) & (expected > 0)) | ((actual > 0) & (expected < 0))
    return {
        "changed_words": changed.sum().item(),
        "opposite_signs": signs.sum().item(),
        "max_absolute": delta.abs().max().item(),
        "relative_l2": norm / denominator if denominator else (0.0 if not norm else None),
    }


def _check_routes(ids, valid_rows, experts, generation, layer, parts):
    _tensor(ids, "ids", (torch.int32, torch.int64))
    if ids.ndim != 2:
        raise ValueError("expected ids [rows, top_k]")
    if any(type(x) is not int for x in (generation, layer, valid_rows, experts)) or (
        not 0 <= generation < 2**63 or not 0 <= layer < 2**63 or experts <= 0
        or not 0 < valid_rows <= ids.shape[0] or parts < 2
    ):
        raise ValueError("invalid generation, layer, expert count, live rows or part count")


def plan_split(*, ids, valid_rows, experts, generation, layer, missed, part_bytes, device_parts):
    """Plan a device prefix and worker suffix for every missing expert.

    Return worker jobs in route order and weight transfers in miss order.
    A repeated expert shares the same weights but has distinct input rows.
    """
    _tensor(missed, "missed", (torch.int32, torch.int64))
    _tensor(part_bytes, "part_bytes", (torch.int64,))
    if missed.ndim != 1 or part_bytes.ndim != 2 or part_bytes.shape[0] != missed.numel():
        raise ValueError("expected missed [misses] and part_bytes [misses, parts]")
    parts = part_bytes.shape[1]
    _check_routes(ids, valid_rows, experts, generation, layer, parts)
    if type(device_parts) is not int or not 0 < device_parts < parts or (part_bytes <= 0).any():
        raise ValueError("expected a nonempty device prefix and worker suffix with positive part sizes")
    missing = set(missed.tolist())
    if len(missing) != missed.numel() or min(missing) < 0 or max(missing) >= experts:
        raise ValueError("missing expert IDs must be unique and in range")

    jobs = []
    routed = set()
    for row, routes in enumerate(ids[:valid_rows].tolist()):
        for route, expert in enumerate(routes):
            if expert in missing:
                routed.add(expert)
                for part in range(device_parts, parts):
                    jobs.append((generation, layer, part, row, route, expert))
    if routed != missing:
        raise ValueError("each missing expert must occur on a live route")
    transfers = [
        (generation, layer, expert, part, size)
        for expert, sizes in zip(missed.tolist(), part_bytes.tolist(), strict=True)
        for part, size in enumerate(sizes[:device_parts])
    ]
    return torch.tensor(jobs, dtype=torch.int64, device="cpu"), torch.tensor(transfers, dtype=torch.int64, device="cpu")


def _check_partition(ids, valid_rows, experts, generation, layer, parts, dispatched,
                     missed, part_bytes, device_parts, transfers):
    jobs, copies = plan_split(
        ids=ids, valid_rows=valid_rows, experts=experts, generation=generation, layer=layer,
        missed=missed, part_bytes=part_bytes, device_parts=device_parts,
    )
    if part_bytes.shape[1] != parts or sorted(dispatched.tolist()) != sorted(jobs.tolist()):
        raise ValueError("dispatches must cover every worker part of every missing route exactly once")
    _tensor(transfers, "transfers", (torch.int64,), copies.shape)
    if sorted(transfers.tolist()) != sorted(copies.tolist()):
        raise ValueError("transfers must cover each missing expert's device parts exactly once")
    return {
        "misses": missed.numel(),
        "transfers": copies.shape[0],
        "transferred_part_bytes": sum(copies[:, 4].tolist()),
        "full_part_bytes": sum(part_bytes.flatten().tolist()),
    }


def compare_split(*, ids, valid_rows, experts, generation, layer, dispatched, completed,
                  reference, merged, worker, replay, matched_input,
                  missed=None, part_bytes=None, device_parts=None, transfers=None):
    """Measure one capture. Worker rows follow completion order, replay rows follow dispatch order."""
    reference = _tensor(reference, "reference", (torch.float16, torch.bfloat16, torch.float32))
    if reference.ndim != 4:
        raise ValueError("expected reference [parts, rows, top_k, hidden]")
    parts, rows, top_k, hidden = reference.shape
    _check_routes(ids, valid_rows, experts, generation, layer, parts)
    if ids.shape != (rows, top_k):
        raise ValueError("ids and reference must have the same route shape")
    _tensor(merged, "merged", (reference.dtype,), reference.shape)
    _tensor(dispatched, "dispatched", (torch.int64,))
    if dispatched.ndim != 2 or dispatched.shape[1] != 6:
        raise ValueError("expected jobs [generation, layer, part, row, route, expert]")
    _tensor(completed, "completed", (torch.int64,), dispatched.shape)
    partition = None
    if any(x is not None for x in (missed, part_bytes, device_parts, transfers)):
        partition = _check_partition(
            ids, valid_rows, experts, generation, layer, parts, dispatched, missed, part_bytes, device_parts, transfers,
        )
    jobs = dispatched.shape[0]
    positions = {}
    for i, job in enumerate(dispatched.tolist()):
        epoch, target, part, row, route, expert = job
        if (epoch, target) != (generation, layer) or not (
            0 <= part < parts and 0 <= row < valid_rows and 0 <= route < top_k
            and 0 <= expert < experts and ids[row, route].item() == expert
        ):
            raise ValueError(f"invalid dispatch at index {i}")
        if tuple(job) in positions:
            raise ValueError(f"duplicate dispatch at index {i}")
        positions[tuple(job)] = i
    order = [positions.pop(tuple(job), None) for job in completed.tolist()]
    if positions or None in order:
        raise ValueError("completions must match dispatches exactly once")

    for name, result in (("worker", worker), ("replay", replay), ("matched_input", matched_input)):
        _tensor(result, name, (reference.dtype,), (jobs, hidden))
        if not result.isfinite().all():
            raise ValueError(f"nonfinite {name} output")
    live = (ids >= 0) & (ids < experts)
    live[valid_rows:] = False
    for name, result in (("reference", reference), ("merged", merged)):
        if not result[:, live].isfinite().all():
            raise ValueError(f"nonfinite {name} output on a live route")

    # A weight of zero, a later cancellation or a nearby expert with the same ID
    # must never hide a write to the wrong position.
    indices = tuple(completed[:, 2:5].unbind(dim=1))
    changed = _words(merged) != _words(reference)
    changed[indices] = False
    base = reference[indices]
    after = merged[indices]
    recalculated = replay[order]
    same_input = matched_input[order]
    denominator = torch.linalg.vector_norm(base.double()).item()
    different = _words(after) != _words(base)
    first = None
    if different.any():
        i, channel = different.nonzero()[0].tolist()
        first = {"completion": completed[i].tolist(), "channel": channel}
    return {
        "partition": partition,
        "first_merged_difference": first,
        "reference_l2": denominator,
        "jobs": jobs,
        "words": base.numel(),
        "other_words_changed": changed.sum().item(),
        "worker_vs_replay": _difference(worker, recalculated, denominator),
        "merged_vs_worker": _difference(after, worker, denominator),
        "merged_vs_replay": _difference(after, recalculated, denominator),
        "input_effect": _difference(recalculated, same_input, denominator),
        "projection_effect": _difference(same_input, base, denominator),
        "merged_vs_reference": _difference(after, base, denominator),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    capture = torch.load(args.capture, map_location="cpu", weights_only=True)
    report = compare_split(**capture)
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["other_words_changed"] or any(
        report[key]["changed_words"] for key in ("worker_vs_replay", "merged_vs_worker", "merged_vs_reference")
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
