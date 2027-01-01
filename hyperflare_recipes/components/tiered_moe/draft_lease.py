# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Storage shared by a speculative drafter and a tiered expert directory."""

from __future__ import annotations

from pathlib import Path
import struct
import tempfile

import numpy as np
import torch

CHUNK_BYTES = 4 << 20
PAGE_BYTES = 16 << 10
LEASE_OPEN = 32  # draft_lease.cuh: first state in which target experts use the prefix


def page_checks(data: memoryview) -> np.ndarray:
    """Compute the position-sensitive checks consumed by draft_lease_check."""
    if not data.nbytes or data.nbytes % PAGE_BYTES:
        raise ValueError("draft expert bytes must cover whole verification pages")
    words = PAGE_BYTES // 8
    x = np.frombuffer(data, dtype="<u8").reshape(-1, words)
    x = x + np.arange(1, words + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return (x ^ (x >> 31)).sum(axis=1, dtype=np.uint64).view(np.int64)


def append_draft_extents(
    prefix: torch.Tensor, directory: Path, segments: tuple[Path, ...], experts: int,
) -> tuple[Path, tuple[Path, ...], torch.Tensor]:
    """Write an independent directory and segment, preserving every existing extent ID."""
    if prefix.dtype != torch.uint8 or prefix.ndim != 1 or not prefix.is_contiguous():
        raise ValueError("draft experts require a contiguous byte prefix")
    if not prefix.numel() or prefix.numel() % PAGE_BYTES:
        raise ValueError("draft experts require whole verification pages")
    entry = struct.Struct("<IIQQ")
    entries = bytearray(directory.read_bytes())
    if len(entries) != experts * entry.size or not segments:
        raise ValueError("draft lending requires one extent per target expert")
    folder = Path(tempfile.mkdtemp(dir=directory.parent, prefix="draft-"))
    path, combined = folder / "draft.bin", folder / "directory.bin"
    checks = []
    with path.open("xb") as output:
        for offset, chunk in enumerate(prefix.split(CHUNK_BYTES)):
            data = memoryview(chunk.cpu().numpy())
            checks.append(page_checks(data))
            entries += entry.pack(len(segments), 0, offset * CHUNK_BYTES, data.nbytes)
            output.write(data)
    combined.write_bytes(entries)
    return combined, (*segments, path), torch.from_numpy(np.concatenate(checks))


def trellis_pool_units(config, layout) -> tuple[int, int, int]:
    """Return the VMM unit size and the target pool's capture and runtime bounds."""
    from .packer import trellis_min_dummy_pool_bytes

    unit = 2 << 20
    maximum = (layout.total_model_bytes + unit - 1) // unit
    staging = min(layout.total_model_bytes, max(config.startup_slots[1], 64) * layout.max_slab_bytes)
    dummy = trellis_min_dummy_pool_bytes(config.num_experts, config.hidden_size, config.intermediate_size)
    return unit, min(maximum, (max(staging, dummy) + unit - 1) // unit), maximum


def allocate_pool(storage, unit: int, units: int, maximum: int) -> torch.Tensor:
    """Reserve at most a quarter of the rank's VMM window for expert storage."""
    cap = min(192 << 30, storage.RESERVATION_BYTES // 4)
    return storage.device_allocate(
        "tiered_moe_device_pool", shape=(units, unit), dtype=torch.uint8, group="DEVICE_POOL",
        maximum=min(maximum, max(units, cap // unit)), units=units, minimum=units,
    )


class DraftLease:
    """Own the fixed pool prefix before the loader materializes the first draft matrix."""

    def __init__(self, storage, packer, nbytes: int, max_users: int):
        from .packer import TrellisSlabLayout

        if storage is None:
            raise ValueError("draft expert storage requires a core storage destination")
        _, _, layout = packer.finalize()
        if not isinstance(layout, TrellisSlabLayout) or layout.atoms_per_expert:
            raise ValueError("draft expert storage requires single-extent TrellisMX experts")
        unit, capture, maximum = trellis_pool_units(packer.config, layout)
        if nbytes <= 0 or nbytes % unit or max_users < 1:
            raise ValueError("draft expert storage requires complete pool units and a drafted graph")
        prefix = nbytes // unit
        self.pool = allocate_pool(storage, unit, capture + prefix, maximum + prefix)
        self.prefix = self.pool[:prefix].flatten()
        # Compile workers receive the lease without the runtime's packing layout.
        self.target_bytes = layout.total_model_bytes
        self.max_users = max_users
        self.cursor = 0

    def matrix(self, shape, *, dtype, device):
        from math import prod
        from ignition.preparation.persistent import tensor_from_pointer

        end = self.cursor + prod(shape)
        if dtype != torch.uint8 or end > self.prefix.numel() or self.prefix.device != torch.device(device):
            raise ValueError("draft expert matrix falls outside the reserved prefix")
        # The prepared expert packer consumes one zero-offset allocation per matrix.
        ptr = self.prefix.data_ptr() + self.cursor
        self.cursor = end
        return tensor_from_pointer(ptr, shape=shape, dtype=dtype, device=device, nbytes=prod(shape))

    def validate(self, matrices):
        """Reject a new packing that moves, duplicates or drops a draft matrix."""
        offset = 0
        for matrix in matrices:
            if not matrix.is_contiguous() or matrix.data_ptr() != self.prefix.data_ptr() + offset:
                raise ValueError("draft expert packing changed its fixed pool address")
            offset += matrix.nbytes
        if offset != self.cursor or offset != self.prefix.numel():
            raise ValueError("draft weights do not cover the reserved pool prefix")
