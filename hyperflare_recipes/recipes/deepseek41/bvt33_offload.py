# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 BVT E4M3 pair-table sidecars and whole-expert transfer extents.

Two tile formats share the tensors, the pair-table contract and the FlashInfer
runtime: BVT v3.3 PAIR8K and BVT v4 HYB-E4M3.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Mapping, Sequence

import torch
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor
from safetensors import safe_open

from hyperflare_recipes.components.tiered_moe.ops import bind_part_offsets
from hyperflare_recipes.components.tiered_moe.packer import (
    ALIGN_4K,
    Bvt33SlabLayout,
    OffloadedBvt33Layer,
    TieredExpertExtentPacker,
    bvt33_host_pool_bytes,
    layer_transient_scope,
)

if TYPE_CHECKING:
    from .trellismx import TrellisMxSource

# Eidonix BVT revision 11792af2, 4,096 little-endian pairs of E4M3 bytes.
PAIR_LUT_SHA256 = "4577dd925de45084fc0885bfc42762ebdeeb4ca0e9489630bc1db2ea4ee1cede"
SB_BYTES = {1: 512, 3: 640, 5: 768, 6: 896, 7: 1024}


@dataclass(frozen=True)
class PairFormat:
    """Tile geometry, rates and pair table of one BVT E4M3 weight format."""

    format_id: str
    label: str
    schema_prefix: str
    tile_rows: int
    tile_cols: int
    block_bytes: Mapping[int, int]
    lut_sha256: str
    # Header fields the shard must declare with exactly this value.
    required: Mapping[str, str] = dataclasses.field(default_factory=dict)
    # A shard without its own table uses FlashInfer's canonical one.
    needs_lut: bool = False


PAIR8K = PairFormat("bvt33_pair8k", "PAIR8K", "bvt33-", 16, 128, SB_BYTES, PAIR_LUT_SHA256)
# BVT revision dev/v4, spec/BVT_V4_ABI.md: 32 x 64 superblocks of 128 * k_step bytes and the P1_8K_D2 table.
HYB_E4M3 = PairFormat(
    "bvt4_hyb_e4m3", "HYB-E4M3", "bvt_v4.hyb_n32k64.", 32, 64, {0: 384, **SB_BYTES},
    "40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49",
    required={
        "codec_contract": "bvt_pair_e4m3_v1", "tile_layout": "hyb_n32k64", "sign_xor_mode": "hash_msb_d2",
        "rate_ids": "0,1,3,5,6,7", "rate_k_step": "3,4,5,6,7,8",
    },
    needs_lut=True,
)
_FORMATS = {f.format_id: f for f in (PAIR8K, HYB_E4M3)}
_INT_LISTS = ("rate_ids", "rate_k_step", "rate_s_bits")


def runtime_metadata(meta: Mapping[str, str]) -> dict[str, str]:
    """Write the integer lists of a shard header as JSON, which the FlashInfer runtime parses."""
    out = dict(meta)
    for key in _INT_LISTS:
        value = out.get(key, "").strip()
        if value and not value.startswith("["):
            out[key] = f"[{value}]"
    return out


_MATRIX_FIELDS = frozenset(
    f"{matrix}_{field}" for matrix in ("w1", "w2")
    for field in ("codes", "expert_offsets", "expert_rates", "row_scales")
)
# Optional copies of the pair table. Every copy must equal the canonical one.
_LUT_FIELDS = frozenset(("pair_lut", "pair8k_lut_u8", "pair8k_lut_u16"))


@cache
def _check_runtime_lut(format_id: str) -> None:
    """Refuse a FlashInfer build that cannot decode the format."""
    if format_id == HYB_E4M3.format_id:
        from b12x.moe._shared.p8.bvt33 import lut

        if "hyb_n32k64" not in getattr(lut, "TILE_LAYOUTS", ()):
            raise ValueError("this FlashInfer build has no HYB-E4M3 (hyb_n32k64) expert kernels")
        return
    from b12x.moe._shared.p8.bvt33.lut import build_canonical_pair8k_u16

    table = build_canonical_pair8k_u16()
    if table.nbytes != 8192 or hashlib.sha256(table.tobytes()).hexdigest() != PAIR_LUT_SHA256:
        raise ValueError("FlashInfer PAIR8K table differs from the canonical 8 KiB table")


def _validate_metadata(
    meta: Mapping[str, str], keys: Sequence[str], fmt: PairFormat, *, tp_size: int, rank: int, layer: int,
) -> None:
    if not meta.get("schema", "").startswith(fmt.schema_prefix):
        raise ValueError(f"expected a BVT {fmt.label} schema, got {meta.get('schema', '')!r}")
    for field, value in fmt.required.items():
        if meta.get(field) != value:
            raise ValueError(f"expected {fmt.label} {field}={value}, got {meta.get(field)!r}")
    if meta.get("w2_output_h512_fused", "0") != "0":
        raise ValueError(f"{fmt.label} offload does not support a fused W2 output rotation")
    if meta.get("tp_size", meta.get("world_size")) != str(tp_size):
        raise ValueError(f"{fmt.label} sidecar TP size does not match the source")
    for field, value in (("rank", rank), ("tp_rank", rank), ("layer", layer), ("scale_bytes", 0), ("sfb", 127)):
        if field in meta and meta[field] != str(value):
            raise ValueError(f"expected {fmt.label} {field}={value}, got {meta[field]!r}")
    if meta.get("pair_lut_sha256", fmt.lut_sha256) != fmt.lut_sha256:
        raise ValueError(f"{fmt.label} pair_lut_sha256 does not match the canonical 8 KiB table")
    if meta.get("scale_format", "fp16-row") not in ("fp16-row", "row_scale_fp16"):
        raise ValueError(f"{fmt.label} requires row_scale_fp16")
    if set(keys) - _LUT_FIELDS != _MATRIX_FIELDS:
        raise ValueError(
            f"{fmt.label} requires only W1/W2 codes, expert offsets, rates, row scales and an optional pair table"
        )
    if fmt.needs_lut and not _LUT_FIELDS & set(keys):
        raise ValueError(f"{fmt.label} requires its pair table in every shard")


def _rate_bytes(rates: torch.Tensor, fmt: PairFormat) -> tuple[int, ...]:
    if rates.dtype != torch.uint8 or rates.ndim != 1 or not rates.numel():
        raise ValueError(f"{fmt.label} expert rates must be a nonempty uint8 vector")
    try:
        return tuple(fmt.block_bytes[r] for r in rates.tolist())
    except KeyError as exc:
        raise ValueError(f"invalid {fmt.label} rate ID {exc.args[0]}") from None


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def plan_shard_digests(
    root_dir: Path, expected_files: Sequence[Path],
) -> tuple[bytes, tuple[tuple[str, str], ...], bool]:
    """Bind each shard to its planned SHA-256 digest."""
    index = root_dir / "index.json"
    if index.is_file():
        index_bytes = index.read_bytes()
        try:
            raw = json.loads(index_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"BVT index.json is not valid JSON: {exc}") from None
        mapping = raw["files"] if isinstance(raw, dict) and isinstance(raw.get("files"), dict) else raw
        if not isinstance(mapping, dict):
            raise ValueError("BVT index.json must map shard filenames to SHA-256 hex digests")
        digests: list[tuple[str, str]] = []
        for path in expected_files:
            val = mapping.get(path.name)
            if not isinstance(val, str) or len(val) != 64:
                raise ValueError(f"BVT index.json missing 64-hex SHA-256 digest for {path.name}")
            try:
                bytes.fromhex(val)
            except ValueError:
                raise ValueError(f"BVT index.json has invalid hex digest for {path.name}") from None
            digests.append((path.name, val.lower()))
        return index_bytes, tuple(digests), True
    computed = {path.name: _sha256_file(path) for path in expected_files}
    index_bytes = json.dumps(computed, sort_keys=True).encode("utf-8")
    return index_bytes, tuple((p.name, computed[p.name]) for p in expected_files), False


def store_identity(index: bytes, rates: bytes, fmt: PairFormat = PAIR8K) -> str:
    """Bind the format, index digest, ordered rate bytes and canonical pair table."""
    digest = hashlib.sha256(f"{fmt.format_id}\0".encode())
    digest.update(hashlib.sha256(index).digest())
    digest.update(rates)
    digest.update(bytes.fromhex(fmt.lut_sha256))
    return digest.hexdigest()


def read_rate_table(files: Sequence[Path], tp_size: int, fmt: PairFormat = PAIR8K) -> bytes:
    """Read [layer, rank, W1/W2, expert] without materializing the code banks."""
    table = bytearray()
    experts = None
    for i, path in enumerate(files):
        layer, rank = divmod(i, tp_size)
        with safe_open(path, framework="pt", device="cpu") as fh:
            meta = fh.metadata() or {}
            _validate_metadata(meta, fh.keys(), fmt, tp_size=tp_size, rank=rank, layer=layer)
            for prefix in ("w1", "w2"):
                rates = fh.get_tensor(f"{prefix}_expert_rates")
                _rate_bytes(rates, fmt)
                if experts is None:
                    experts = rates.numel()
                if rates.numel() != experts or int(meta.get("num_experts", experts)) != experts:
                    raise ValueError(f"inconsistent {fmt.label} expert count in {path}")
                table.extend(rates.numpy().tobytes())
    return bytes(table)


def plan_store(source: TrellisMxSource) -> TrellisMxSource:
    """Read every rate and pin every shard digest before the first extent is written."""
    files = [
        source.root_dir / f"layer-{layer:03d}-rank-{rank}.safetensors"
        for layer in range(source.num_layers) for rank in range(source.source_tp_size)
    ]
    fmt = _FORMATS[source.bvt33_format]
    rates = read_rate_table(files, source.source_tp_size, fmt)
    index, digests, has_index = plan_shard_digests(source.root_dir, files)
    return dataclasses.replace(
        source, manifest_sha256=store_identity(index, rates, fmt), bvt33_rates=rates,
        bvt33_shard_sha256s=digests, bvt33_has_index=has_index,
    )


def _part_lengths(rates: torch.Tensor, rows: int, cols: int, fmt: PairFormat) -> tuple[int, ...]:
    if rows <= 0 or cols <= 0 or rows % fmt.tile_rows or cols % fmt.tile_cols:
        raise ValueError(
            f"{fmt.label} requires {fmt.tile_rows} x {fmt.tile_cols} super-blocks, got {rows} x {cols}"
        )
    blocks = (rows // fmt.tile_rows) * (cols // fmt.tile_cols)
    return tuple(blocks * size for size in _rate_bytes(rates, fmt))


def _check_gains(gains: torch.Tensor, experts: int, rows: int) -> None:
    if gains.dtype != torch.float16 or gains.shape != (experts, rows) or not torch.isfinite(gains).all():
        raise ValueError(f"BVT row_scale_fp16 must be finite FP16 [{experts}, {rows}]")


@dataclass(frozen=True)
class Bvt33Rank:
    rank: int
    layer: int
    store_sha256: str
    tensors: dict[str, torch.Tensor]
    metadata: dict[str, str]
    lengths: tuple[tuple[int, ...], tuple[int, ...]]


def load_rank(
    source: TrellisMxSource, layer: int, rank: int, hidden: int, intermediate: int, experts: int,
) -> Bvt33Rank:
    """Validate one rank's packed streams against the rate table used for planning."""
    fmt = _FORMATS[source.bvt33_format]
    _check_runtime_lut(fmt.format_id)
    tp_size = source.source_tp_size
    if not 0 <= rank < tp_size or not 0 <= layer < source.num_layers:
        raise ValueError("BVT rank or layer outside the sidecar")
    start = (layer * tp_size + rank) * 2 * experts
    expected_rates = source.bvt33_rates[start:start + 2 * experts]
    path = source.root_dir / f"layer-{layer:03d}-rank-{rank}.safetensors"
    index = source.root_dir / "index.json"
    if source.bvt33_has_index:
        if not index.is_file():
            raise ValueError("BVT index.json was removed after planning the store")
        if store_identity(index.read_bytes(), source.bvt33_rates, fmt) != source.manifest_sha256:
            raise ValueError("BVT index changed after planning the store")
    elif index.is_file():
        raise ValueError("BVT index.json appeared after planning the store")
    expected_sha = dict(source.bvt33_shard_sha256s).get(path.name)
    if expected_sha is None:
        raise ValueError(f"BVT shard {path.name} is missing from the planned digests")
    actual_sha = _sha256_file(path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"BVT shard {path.name} digest mismatch: expected {expected_sha}, got {actual_sha}"
        )
    with safe_open(path, framework="pt", device="cpu") as fh:
        meta = dict(fh.metadata() or {})
        _validate_metadata(meta, fh.keys(), fmt, tp_size=tp_size, rank=rank, layer=layer)
        tensors = {name: fh.get_tensor(name) for name in fh.keys()}
    for key, value in (
        ("hidden_size", hidden), ("local_intermediate_size", intermediate),
        ("local_intermediate", intermediate), ("num_experts", experts),
    ):
        if key in meta and int(meta[key]) != value:
            raise ValueError(f"BVT {key} does not match the layer geometry")
    for name in _LUT_FIELDS & tensors.keys():
        table = tensors[name]
        if table.nbytes != 8192 or hashlib.sha256(table.numpy().tobytes()).hexdigest() != fmt.lut_sha256:
            raise ValueError(f"noncanonical {fmt.label} {name}")
    lengths = []
    for i, (prefix, rows, cols) in enumerate((("w1", 2 * intermediate, hidden), ("w2", hidden, intermediate))):
        rates = tensors[f"{prefix}_expert_rates"]
        sizes = _part_lengths(rates, rows, cols, fmt)
        if rates.shape != (experts,) or rates.numpy().tobytes() != expected_rates[i * experts:(i + 1) * experts]:
            raise ValueError(f"{prefix} BVT rates differ from the store identity")
        _check_gains(tensors[f"{prefix}_row_scales"], experts, rows)
        codes = tensors[f"{prefix}_codes"]
        offsets = tensors[f"{prefix}_expert_offsets"]
        if codes.dtype != torch.uint8 or codes.ndim != 1 or offsets.dtype != torch.int64 or offsets.shape != (experts,):
            raise ValueError(f"{prefix} requires flat uint8 codes and one int64 byte offset per expert")
        end = 0
        for offset, size in zip(offsets.tolist(), sizes, strict=True):
            if offset != end:
                raise ValueError(f"{prefix} BVT offsets must describe contiguous expert streams")
            end += size
        if end != codes.numel():
            raise ValueError(f"{prefix} BVT codes: expected {end} bytes, got {codes.numel()}")
        lengths.append(sizes)
    return Bvt33Rank(rank, layer, source.manifest_sha256, tensors, meta, (lengths[0], lengths[1]))


def _size_classes(sizes: Sequence[int], limit: int) -> tuple[int, ...]:
    if type(limit) is not int or not 1 <= limit <= 8:
        raise ValueError("expected 1 to 8 BVT size classes")
    counts = Counter((n + ALIGN_4K - 1) // ALIGN_4K * ALIGN_4K for n in sizes)
    strides = sorted(counts)
    if len(strides) <= limit:
        return tuple(strides)

    # Each class covers a contiguous interval of sorted sizes. Charge all
    # experts in that interval the largest stride and minimize the total.
    prefix = [0]
    for stride in strides:
        prefix.append(prefix[-1] + counts[stride])
    best = {0: (0, ())}
    for count in range(1, limit + 1):
        best = {
            end: min(
                (cost + stride * (prefix[end] - prefix[start]), classes + (stride,))
                for start, (cost, classes) in best.items() if start < end
            )
            for end, stride in enumerate(strides, 1) if end >= count
        }
    return best[len(strides)][1]


@dataclass(frozen=True)
class Bvt33OffloadDescriptor:
    """One layer in W1 rank order followed by W2 rank order, with resident FP16 gains."""

    class_bytes: tuple[int, ...]
    class_ids: tuple[int, ...]
    part_offsets: torch.Tensor
    part_bytes: torch.Tensor
    rate_ids: torch.Tensor
    row_scale_fp16: tuple[torch.Tensor, ...]
    store_sha256: str

    @property
    def total_bytes(self) -> int:
        return sum(self.class_bytes[c] for c in self.class_ids)

    @property
    def padding_bytes(self) -> int:
        return self.total_bytes - int(self.part_bytes.sum())

    def require_identity(self, expected: str) -> None:
        if self.store_sha256 != expected:
            raise ValueError("BVT store identity does not match the prepared core")

    def bind(self, slot_words: torch.Tensor) -> torch.Tensor:
        """Use the first int64 word index published for each live expert."""
        bound_offsets = torch.empty_like(self.part_offsets)
        bind_part_offsets(slot_words, self.part_offsets, bound_offsets)
        return bound_offsets


def pack_bvt33_tp2_to_tp1_extents(
    ranks: Sequence[Bvt33Rank],
    output: BinaryIO,
    *,
    store_sha256: str,
    max_host_pool_bytes: int = 0,
    max_classes: int = 8,
    class_bytes: tuple[int, ...] | None = None,
) -> Bvt33OffloadDescriptor:
    """Write whole, padded experts without combining the two ranks' row scales."""
    if len(ranks) not in (1, 2):
        raise ValueError("BVT packing requires one rank or both TP2 ranks")
    if len(ranks) == 2 and (ranks[0].rank, ranks[1].rank) != (0, 1):
        raise ValueError("BVT halves require TP2 rank order")
    if any(r.store_sha256 != ranks[0].store_sha256 or r.layer != ranks[0].layer for r in ranks):
        raise ValueError("BVT ranks do not match the requested store identity and layer")
    parts = [(rank, i, name) for i, name in enumerate(("w1", "w2")) for rank in ranks]
    lengths = torch.tensor([rank.lengths[i] for rank, i, _ in parts], dtype=torch.int64)
    sizes = lengths.sum(dim=0).tolist()
    if class_bytes is None:
        class_bytes = _size_classes(sizes, max_classes)
    elif (
        not class_bytes or any(type(b) is not int or b <= 0 for b in class_bytes)
        or _size_classes(class_bytes, max_classes) != class_bytes
    ):
        raise ValueError("invalid BVT class table")
    if max(sizes) > class_bytes[-1]:
        raise ValueError("BVT expert exceeds the largest class")
    descriptor = Bvt33OffloadDescriptor(
        class_bytes=class_bytes,
        class_ids=tuple(bisect_left(class_bytes, n) for n in sizes),
        part_offsets=lengths.cumsum(dim=0) - lengths,
        part_bytes=lengths,
        rate_ids=torch.stack([r.tensors[f"{p}_expert_rates"] for r, _, p in parts]),
        row_scale_fp16=tuple(r.tensors[f"{p}_row_scales"] for r, _, p in parts),
        store_sha256=ranks[0].store_sha256,
    )
    descriptor.require_identity(store_sha256)
    bvt33_host_pool_bytes(descriptor.total_bytes, max_host_pool_bytes)
    streams = [(memoryview(r.tensors[f"{p}_codes"].numpy()), r.tensors[f"{p}_expert_offsets"].tolist(),
                r.lengths[i]) for r, i, p in parts]
    for e, class_id in enumerate(descriptor.class_ids):
        for bank, offsets, sizes_per_expert in streams:
            start = offsets[e]
            output.write(bank[start:start + sizes_per_expert[e]])
        output.write(bytes(class_bytes[class_id] - sizes[e]))
    return descriptor


def _plan_layout(
    source: TrellisMxSource,
    ranks: tuple[int, ...],
    experts: int,
    hidden: int,
    intermediate: int,
    max_host_pool_bytes: int,
) -> Bvt33SlabLayout:
    """Choose one byte table for all layers before opening the first segment."""
    fmt = _FORMATS[source.bvt33_format]
    n = source.num_layers * source.source_tp_size * 2 * experts
    if len(source.bvt33_rates) != n:
        raise ValueError("BVT rate table does not match the model geometry")
    table = torch.frombuffer(bytearray(source.bvt33_rates), dtype=torch.uint8)
    table = table.reshape(source.num_layers, source.source_tp_size, 2, experts)
    shapes = ((2 * intermediate, hidden), (hidden, intermediate))
    lengths: list[list[int]] = [[] for _ in range(2 * len(ranks))]
    for layer in table:
        # Same order as pack_bvt33_tp2_to_tp1_extents: W1 of every rank, then W2 of every rank.
        parts = (_part_lengths(layer[rank, i], *shapes[i], fmt) for i in range(2) for rank in ranks)
        for row, part in zip(lengths, parts, strict=True):
            row.extend(part)
    offsets, ends = [], [0] * len(lengths[0])
    for row in lengths:
        offsets.append(tuple(ends))
        ends = [end + size for end, size in zip(ends, row, strict=True)]
    classes = _size_classes(ends, 8)
    class_ids = tuple(bisect_left(classes, size) for size in ends)
    total = sum(classes[c] for c in class_ids)
    bvt33_host_pool_bytes(total, max_host_pool_bytes)
    return Bvt33SlabLayout(
        rate_bytes=classes, max_slab_bytes=classes[-1], total_model_bytes=total,
        class_ids=class_ids, part_offsets=tuple(offsets), part_bytes=tuple(map(tuple, lengths)),
        store_sha256=source.manifest_sha256, format_id=fmt.format_id,
    )


def ingest_bvt33_layer(
    packer: TieredExpertExtentPacker,
    source: TrellisMxSource,
    layer: int,
    *,
    swiglu_limit: float,
    device: torch.device,
) -> OffloadedBvt33Layer:
    cfg = packer.config
    if cfg.num_layers != source.num_layers or not 0 <= cfg.rank < cfg.world_size:
        raise ValueError("BVT sidecar and offload configuration disagree")
    if cfg.world_size == 1 and source.source_tp_size == 2:
        ranks = (0, 1)
    elif cfg.world_size == source.source_tp_size:
        ranks = (cfg.rank,)
    else:
        raise ValueError("BVT offload requires native ranks or a TP2 to TP1 merge")
    intermediate, rem = divmod(cfg.intermediate_size, len(ranks))
    if rem or swiglu_limit != 10.0:
        raise ValueError("BVT requires equal intermediate shards and swiglu_limit=10")
    layout = packer.bvt33_layout or _plan_layout(
        source, ranks, cfg.num_experts, cfg.hidden_size, intermediate, cfg.max_host_pool_bytes,
    )
    if layout.store_sha256 != source.manifest_sha256:
        raise ValueError("BVT store identity differs from the first layer")

    def retain(tensor: torch.Tensor) -> torch.Tensor:
        dst = persistent_copy(tensor.to(device))
        record_numeric_tensor(dst)
        return dst

    def write_layer(output: BinaryIO) -> tuple[OffloadedBvt33Layer, tuple[int, ...]]:
        payloads = [
            load_rank(source, layer, rank, cfg.hidden_size, intermediate, cfg.num_experts)
            for rank in ranks
        ]
        desc = pack_bvt33_tp2_to_tp1_extents(
            payloads, output, class_bytes=layout.rate_bytes, store_sha256=layout.store_sha256,
        )
        start = layer * cfg.num_experts
        planned = torch.tensor(
            [row[start:start + cfg.num_experts] for row in layout.part_offsets], dtype=torch.int64,
        )
        if not torch.equal(desc.part_offsets, planned):
            raise ValueError("BVT part offsets differ from the planned layout")
        with layer_transient_scope():
            slot_words = persistent_zeros((2 * cfg.num_experts,), torch.int64, device)
            record_numeric_tensor(slot_words)
            retained = OffloadedBvt33Layer(
                layer=layer,
                part_offsets=retain(desc.part_offsets),
                rate_ids=retain(desc.rate_ids),
                row_scale_fp16=tuple(map(retain, desc.row_scale_fp16)),
                slot_words=slot_words,
                bound_offsets=retain(desc.part_offsets),
                metadata=tuple(runtime_metadata(p.metadata) for p in payloads),
                pair_table=next((payloads[0].tensors[n] for n in sorted(_LUT_FIELDS & payloads[0].tensors.keys())), None),
                ranks=ranks,
                world_size=source.source_tp_size,
                hidden_size=cfg.hidden_size,
                intermediate_size=intermediate,
                top_k=cfg.top_k,
                swiglu_limit=swiglu_limit,
            )
        return retained, desc.class_ids

    return packer.ingest_bvt33_layer(layer, layout, write_layer)
