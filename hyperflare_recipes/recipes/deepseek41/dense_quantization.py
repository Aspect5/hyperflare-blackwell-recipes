# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the B4_rest6 target projections from native E4M3FN checkpoint blocks."""

from dataclasses import dataclass

import torch
from b12x.gemm.blockscaled import NVFP4LinearWeight

from hyperflare_recipes.components.mxfp6 import MXFP6LinearWeight
from hyperflare_recipes.components.weights import MLPWeights
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container


@weight_container(("wo_a", "wo_b"))
@dataclass(frozen=True)
class B4Rest6OutputWeights:
    wo_a: MXFP6LinearWeight
    wo_b: NVFP4LinearWeight


def _scale_tiles(scales, groups=1):
    """Store row scales in the F8_128x4 order used by block-scaled MMA."""
    rows, blocks = scales.shape
    nt, kt = rows // (groups * 128), blocks // 4
    tiles = persistent_empty((groups, nt, kt, 32, 4, 4), torch.uint8, scales.device)
    tiles.copy_(scales.view(groups, nt, 4, 32, kt, 4).permute(0, 1, 4, 3, 2, 5))
    return tiles


def _check_blocks(values, scales, groups):
    if values.ndim != 2 or values.dtype != torch.float8_e4m3fn:
        raise ValueError("B4_rest6 requires E4M3FN checkpoint matrices")
    n, k = values.shape
    if min(n, k, groups) <= 0 or n % (128 * groups) or k % 128:
        raise ValueError("B4_rest6 requires complete 128-row and 128-column tiles per group")
    if scales.dtype != torch.uint8 or scales.shape != (n, k // 32):
        raise ValueError("B4_rest6 requires one UE8M0 byte per 32 columns per row")
    if ((values.view(torch.uint8) & 127).amax() == 127) | (scales.amax() > 245):
        raise ValueError("B4_rest6 requires finite E4M3FN weights and UE8M0 exponents at most 245")


def _e2m3_codes(values):
    # Dividing by 64 keeps the top three binades exact. Smaller values
    # round to multiples of eight in the source units, including signed zero.
    raw = values.view(torch.uint8)
    mag = raw & 127
    small = torch.round(values.float().abs() / 8).to(torch.uint8)
    return ((raw & 128) >> 2) | torch.where(mag >= 104, mag - 96, small)


def pack_e2m3(values, scales, *, groups=1):
    """Pack four consecutive K codes into three little-endian bytes."""
    _check_blocks(values, scales, groups)
    n, k = values.shape
    packed = persistent_empty((n, 3 * k // 4), torch.uint8, values.device)
    for start in range(0, n, 512):
        rows = slice(start, start + 512)
        a, b, c, d = _e2m3_codes(values[rows]).unflatten(-1, (-1, 4)).unbind(-1)
        dest = packed[rows].unflatten(-1, (-1, 3))
        dest[..., 0] = a | (b << 6)
        dest[..., 1] = (b >> 2) | (c << 4)
        dest[..., 2] = (c >> 4) | (d << 2)
    return MXFP6LinearWeight(packed, _scale_tiles(scales + 6, groups))


# Candidate order is significant. The first minimum wins, including exact ties.
_NVFP4_CANDIDATES = (1.6, 1.5, 1.42, 1.33, 1.26, 1.2, 1.1, 1.0, 0.92, 0.85, 0.78, 0.7)


def _round_e2m1(x):
    x = x.clamp(-6, 6)
    step = torch.where(x.abs() < 2, 0.5, torch.where(x.abs() < 4, 1.0, 2.0))
    return torch.round(x / step) * step


def _nvfp4_blocks(x, gain):
    top = x.abs().amax(-1, keepdim=True)
    best_error = None
    for factor in _NVFP4_CANDIDATES:
        s = (top / 6 * factor / gain).clamp_max(448).to(torch.float8_e4m3fn).float().clamp_min(2.0**-9)
        scale = s * gain
        rounded = _round_e2m1(x / scale)
        error = (x - rounded * scale).square().sum(-1, keepdim=True)
        if best_error is None:
            best_error, best_scale, best_values = error, s, rounded
        else:
            better = error < best_error
            best_values = torch.where(better, rounded, best_values)
            best_scale = torch.where(better, s, best_scale)
            best_error = torch.minimum(best_error, error)

    mag = best_values.abs()
    codes = torch.where(mag < 2, mag * 2, torch.where(mag < 4, mag + 2, mag / 2 + 4))
    codes = codes.to(torch.uint8) | (torch.signbit(best_values).to(torch.uint8) << 3)
    lo, hi = codes.unflatten(-1, (-1, 2)).unbind(-1)
    return (lo | (hi << 4)).flatten(-2), best_scale.squeeze(-1).to(torch.float8_e4m3fn).view(torch.uint8)


def pack_nvfp4(values, scales):
    """Search K16 scales in FP32 using one power-of-two gain for the entire matrix."""
    _check_blocks(values, scales, 1)
    n, k = values.shape
    source = values.unflatten(-1, (-1, 32))
    factors = torch.exp2(scales.float() - 127)
    # Positive E4M3 bit patterns are ordered. Reduce each K32 block before
    # converting to FP32 so the temporary peak buffer fits alongside the model.
    peaks = (source.view(torch.uint8) & 127).amax(-1).view(torch.float8_e4m3fn)
    top = (peaks.float() * factors).amax() / (6 * 448)
    mantissa, exponent = torch.frexp(top)
    gain = torch.ldexp(torch.ones_like(top), torch.where(mantissa == 0.5, exponent - 1, exponent))
    packed = persistent_empty((n, k // 2), torch.uint8, values.device)
    blocks = torch.empty((n, k // 16), dtype=torch.uint8, device=values.device)
    # Keep the twelve-candidate search bounded even for large output matrices.
    for start in range(0, n, 256):
        rows = slice(start, start + 256)
        x = source[rows].float() * factors[rows, :, None]
        packed[rows], blocks[rows] = _nvfp4_blocks(x.view(x.shape[0], -1, 16), gain)
    mma = _scale_tiles(blocks).view(torch.float8_e4m3fn).permute(3, 4, 1, 5, 2, 0)
    return NVFP4LinearWeight(packed, mma, persistent_copy(gain.reshape(1)), "multiplier", k, n)


def round_output_b_input(source):
    """Keep the K32 MXFP8 activation grid at the BF16-input NVFP4 projection."""
    blocks = source.float().unflatten(-1, (-1, 32))
    peak = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(peak * (1.0 / 448))))
    rounded = (blocks / scale).to(torch.float8_e4m3fn)
    return (rounded.float() * scale).flatten(-2).to(torch.bfloat16)


def load_b4_rest6(loader, layer):
    """Read only the eight target matrices, before the routed expert loader runs."""
    def read(*names):
        sources = [loader._dense_blocks(f"layers.{layer}.{name}", temporary=True) for name in names]
        loader._session.flush()
        values, scales = [], []
        for weight, scale, row_block, column_block in sources:
            values.append(weight)
            if row_block > 1:
                scale = scale.repeat_interleave(row_block, 0)
            if column_block > 32:
                scale = scale.repeat_interleave(column_block // 32, 1)
            scales.append(scale)
        if len(sources) == 1:
            return values[0], scales[0]
        return torch.cat(values), torch.cat(scales)

    attention = {
        "qkv_a": pack_e2m3(*read("attn.wq_a", "attn.wkv")),
        "q_b": pack_e2m3(*read("attn.wq_b")),
        "output": B4Rest6OutputWeights(
            pack_e2m3(*read("attn.wo_a"), groups=8),
            pack_nvfp4(*read("attn.wo_b")),
        ),
    }
    shared = MLPWeights(
        pack_e2m3(*read("ffn.shared_experts.w1", "ffn.shared_experts.w3")),
        pack_e2m3(*read("ffn.shared_experts.w2")),
    )
    return attention, shared
