# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused per-head unscaled QK-RMSNorm, NeoX RoPE, and paged/circular FP8/BF16 KV scatter for Muse-Glimmer."""

from __future__ import annotations

import contextlib

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


def _launch_device_context(device: torch.device):
    return (
        torch.cuda.device(device)
        if device.type == "cuda" and torch.cuda.is_available()
        else contextlib.nullcontext()
    )


def _block_config(num_tokens: int) -> tuple[int, int]:
    """Select (BLOCK_T, num_warps) to saturate SM121 SMs for small decode/verify batches and prefill chunks."""
    if num_tokens <= 32:
        return 1, 2
    if num_tokens <= 256:
        return 4, 4
    return 16, 4


def can_muse_glimmer_qk_norm_rope(
    projected: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
) -> bool:
    """Return whether projected QKVG layout is eligible for the fused Muse-Glimmer Triton kernel."""
    return (
        projected.is_cuda
        and projected.ndim == 2
        and projected.stride(1) == 1
        and projected.dtype == torch.bfloat16
        and type(num_q_heads) is int
        and type(num_kv_heads) is int
        and type(head_dim) is int
        and type(rotary_dim) is int
        and num_q_heads > 0
        and num_kv_heads > 0
        and head_dim >= 2
        and (head_dim & (head_dim - 1)) == 0
        and rotary_dim in (0, head_dim)
        and projected.shape[1] >= (num_q_heads + 2 * num_kv_heads) * head_dim
    )


@triton.jit
def _norm_and_optional_rope_halves(
    projected_ptr,
    proj_stride,
    positions_ptr,
    inv_freq_ptr,
    tokens,
    tok64,
    token_mask,
    mask,
    head,
    is_q,
    EPS: tl.constexpr,
    QUERY_FACTOR: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
):
    half: tl.constexpr = HEAD_DIM // 2
    half_cols = tl.arange(0, half)[None, :]
    row = projected_ptr + tok64 * proj_stride + head * HEAD_DIM

    x0 = tl.load(row + half_cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x1 = tl.load(row + half + half_cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    sum_sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
    inv_rms = tl.rsqrt(sum_sq / HEAD_DIM + EPS)[:, None]
    n0 = (x0 * inv_rms).to(tl.bfloat16)
    n1 = (x1 * inv_rms).to(tl.bfloat16)

    if QUERY_FACTOR != 1.0:
        if is_q:
            n0 = (n0.to(tl.float32) * QUERY_FACTOR).to(tl.bfloat16)
            n1 = (n1.to(tl.float32) * QUERY_FACTOR).to(tl.bfloat16)

    if APPLY_ROPE:
        pos = tl.maximum(tl.load(positions_ptr + tokens, mask=token_mask, other=0), 0).to(tl.float32)[:, None]
        inv = tl.load(inv_freq_ptr + half_cols).to(tl.float32)
        freq = pos * inv
        cos = libdevice.cos(freq).to(tl.bfloat16).to(tl.float32)
        sin = libdevice.sin(freq).to(tl.bfloat16).to(tl.float32)
        f0 = n0.to(tl.float32)
        f1 = n1.to(tl.float32)
        n0 = ((f0 * cos).to(tl.bfloat16).to(tl.float32) + ((-f1) * sin).to(tl.bfloat16).to(tl.float32)).to(
            tl.bfloat16
        )
        n1 = ((f1 * cos).to(tl.bfloat16).to(tl.float32) + (f0 * sin).to(tl.bfloat16).to(tl.float32)).to(
            tl.bfloat16
        )

    return n0, n1


@triton.jit
def _muse_glimmer_qk_norm_rope_qkv_kernel(
    projected_ptr,
    proj_stride,
    positions_ptr,
    inv_freq_ptr,
    q_out_ptr,
    q_out_stride,
    k_out_ptr,
    k_out_stride,
    v_out_ptr,
    v_out_stride,
    num_tokens,
    EPS: tl.constexpr,
    QUERY_FACTOR: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    head = tl.program_id(1)
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = tokens < num_tokens
    mask = token_mask[:, None]
    tok64 = tokens.to(tl.int64)[:, None]
    half: tl.constexpr = HEAD_DIM // 2
    half_cols = tl.arange(0, half)[None, :]

    if head >= NUM_Q_HEADS + NUM_KV_HEADS:
        v_head = (head - (NUM_Q_HEADS + NUM_KV_HEADS)).to(tl.int64)
        src = projected_ptr + tok64 * proj_stride + head * HEAD_DIM
        dst = v_out_ptr + tok64 * v_out_stride + v_head * HEAD_DIM
        v0 = tl.load(src + half_cols, mask=mask, other=0.0, eviction_policy="evict_first")
        v1 = tl.load(src + half + half_cols, mask=mask, other=0.0, eviction_policy="evict_first")
        tl.store(dst + half_cols, v0, mask=mask)
        tl.store(dst + half + half_cols, v1, mask=mask)
        return

    is_q = head < NUM_Q_HEADS
    n0, n1 = _norm_and_optional_rope_halves(
        projected_ptr,
        proj_stride,
        positions_ptr,
        inv_freq_ptr,
        tokens,
        tok64,
        token_mask,
        mask,
        head,
        is_q,
        EPS=EPS,
        QUERY_FACTOR=QUERY_FACTOR,
        HEAD_DIM=HEAD_DIM,
        APPLY_ROPE=APPLY_ROPE,
    )
    if is_q:
        q_dst = q_out_ptr + tok64 * q_out_stride + head.to(tl.int64) * HEAD_DIM
        tl.store(q_dst + half_cols, n0, mask=mask)
        tl.store(q_dst + half + half_cols, n1, mask=mask)
    else:
        k_head = (head - NUM_Q_HEADS).to(tl.int64)
        k_dst = k_out_ptr + tok64 * k_out_stride + k_head * HEAD_DIM
        tl.store(k_dst + half_cols, n0, mask=mask)
        tl.store(k_dst + half + half_cols, n1, mask=mask)


@triton.jit
def _compute_kv_slots(
    positions_ptr,
    token_page_table_ptr,
    table_stride,
    table_cols,
    requests_ptr,
    state_rows_ptr,
    window_row_stride,
    tokens,
    tok64_1d,
    token_mask,
    SLOT_MODE: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    WINDOW: tl.constexpr,
):
    pos_i64 = tl.load(positions_ptr + tokens, mask=token_mask, other=-1).to(tl.int64)
    valid_pos = token_mask & (pos_i64 >= 0)
    clamped_pos = tl.maximum(pos_i64, 0)
    if SLOT_MODE == 0:
        col = tl.minimum(clamped_pos // PAGE_TOKENS, table_cols - 1)
        page = tl.load(
            token_page_table_ptr + tok64_1d * table_stride + col,
            mask=valid_pos,
            other=-1,
        ).to(tl.int64)
        rem = clamped_pos - (clamped_pos // PAGE_TOKENS) * PAGE_TOKENS
        return tl.where(valid_pos & (page >= 0), page * PAGE_TOKENS + rem, -1)
    req_i64 = tl.load(requests_ptr + tokens, mask=valid_pos, other=0).to(tl.int64)
    safe_req = tl.where(valid_pos, tl.maximum(req_i64, 0), 0)
    srow = tl.load(state_rows_ptr + safe_req, mask=valid_pos, other=0).to(tl.int64)
    rem = clamped_pos - (clamped_pos // WINDOW) * WINDOW
    return tl.where(valid_pos, srow * window_row_stride * PAGE_TOKENS + rem, -1)


@triton.jit
def _muse_glimmer_qk_norm_rope_scatter_kernel(
    projected_ptr,
    proj_stride,
    positions_ptr,
    inv_freq_ptr,
    q_out_ptr,
    q_out_stride,
    k_cache_ptr,
    k_cache_s0,
    k_cache_s1,
    k_cache_s2,
    v_cache_ptr,
    v_cache_s0,
    v_cache_s1,
    v_cache_s2,
    k_scale_ptr,
    v_scale_ptr,
    token_page_table_ptr,
    table_stride,
    table_cols,
    requests_ptr,
    state_rows_ptr,
    window_row_stride,
    cache_capacity,
    num_tokens,
    EPS: tl.constexpr,
    QUERY_FACTOR: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    SLOT_MODE: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    WINDOW: tl.constexpr,
    KV_IS_FP8: tl.constexpr,
    HAS_K_SCALE: tl.constexpr,
    HAS_V_SCALE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    head = tl.program_id(1)
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = tokens < num_tokens
    mask = token_mask[:, None]
    tok64_1d = tokens.to(tl.int64)
    tok64 = tok64_1d[:, None]
    half: tl.constexpr = HEAD_DIM // 2
    half_cols = tl.arange(0, half)[None, :]

    if head >= NUM_Q_HEADS + NUM_KV_HEADS:
        v_head = (head - (NUM_Q_HEADS + NUM_KV_HEADS)).to(tl.int64)
        slots = _compute_kv_slots(
            positions_ptr,
            token_page_table_ptr,
            table_stride,
            table_cols,
            requests_ptr,
            state_rows_ptr,
            window_row_stride,
            tokens,
            tok64_1d,
            token_mask,
            SLOT_MODE=SLOT_MODE,
            PAGE_TOKENS=PAGE_TOKENS,
            WINDOW=WINDOW,
        )
        valid_slot = token_mask & (slots >= 0) & (slots < cache_capacity)
        if tl.sum(valid_slot.to(tl.int32), axis=0) == 0:
            return
        safe_slot = tl.where(valid_slot, slots, 0)
        page = (safe_slot // PAGE_TOKENS)[:, None]
        offset = (safe_slot - (safe_slot // PAGE_TOKENS) * PAGE_TOKENS)[:, None]
        slot_mask = valid_slot[:, None]
        src = projected_ptr + tok64 * proj_stride + head * HEAD_DIM
        v0 = tl.load(src + half_cols, mask=slot_mask, other=0.0, eviction_policy="evict_first")
        v1 = tl.load(src + half + half_cols, mask=slot_mask, other=0.0, eviction_policy="evict_first")
        v_dst = v_cache_ptr + page * v_cache_s0 + offset * v_cache_s1 + v_head * v_cache_s2
        if KV_IS_FP8:
            f0 = v0.to(tl.float32)
            f1 = v1.to(tl.float32)
            if HAS_V_SCALE:
                v_s = tl.load(v_scale_ptr).to(tl.float32)
                f0 = f0 / v_s
                f1 = f1 / v_s
            tl.store(v_dst + half_cols, tl.minimum(tl.maximum(f0, -448.0), 448.0).to(tl.float8e4nv), mask=slot_mask)
            tl.store(
                v_dst + half + half_cols,
                tl.minimum(tl.maximum(f1, -448.0), 448.0).to(tl.float8e4nv),
                mask=slot_mask,
            )
        else:
            tl.store(v_dst + half_cols, v0, mask=slot_mask)
            tl.store(v_dst + half + half_cols, v1, mask=slot_mask)
        return

    is_q = head < NUM_Q_HEADS
    if not is_q:
        slots = _compute_kv_slots(
            positions_ptr,
            token_page_table_ptr,
            table_stride,
            table_cols,
            requests_ptr,
            state_rows_ptr,
            window_row_stride,
            tokens,
            tok64_1d,
            token_mask,
            SLOT_MODE=SLOT_MODE,
            PAGE_TOKENS=PAGE_TOKENS,
            WINDOW=WINDOW,
        )
        valid_slot = token_mask & (slots >= 0) & (slots < cache_capacity)
        if tl.sum(valid_slot.to(tl.int32), axis=0) == 0:
            return
    else:
        slots = tokens.to(tl.int64)
        valid_slot = token_mask

    n0, n1 = _norm_and_optional_rope_halves(
        projected_ptr,
        proj_stride,
        positions_ptr,
        inv_freq_ptr,
        tokens,
        tok64,
        token_mask,
        mask,
        head,
        is_q,
        EPS=EPS,
        QUERY_FACTOR=QUERY_FACTOR,
        HEAD_DIM=HEAD_DIM,
        APPLY_ROPE=APPLY_ROPE,
    )
    if is_q:
        q_dst = q_out_ptr + tok64 * q_out_stride + head.to(tl.int64) * HEAD_DIM
        tl.store(q_dst + half_cols, n0, mask=mask)
        tl.store(q_dst + half + half_cols, n1, mask=mask)
        return

    k_head = (head - NUM_Q_HEADS).to(tl.int64)
    safe_slot = tl.where(valid_slot, slots, 0)
    page = (safe_slot // PAGE_TOKENS)[:, None]
    offset = (safe_slot - (safe_slot // PAGE_TOKENS) * PAGE_TOKENS)[:, None]
    slot_mask = valid_slot[:, None]
    k_dst = k_cache_ptr + page * k_cache_s0 + offset * k_cache_s1 + k_head * k_cache_s2
    if KV_IS_FP8:
        f0 = n0.to(tl.float32)
        f1 = n1.to(tl.float32)
        if HAS_K_SCALE:
            k_s = tl.load(k_scale_ptr).to(tl.float32)
            f0 = f0 / k_s
            f1 = f1 / k_s
        tl.store(k_dst + half_cols, tl.minimum(tl.maximum(f0, -448.0), 448.0).to(tl.float8e4nv), mask=slot_mask)
        tl.store(
            k_dst + half + half_cols,
            tl.minimum(tl.maximum(f1, -448.0), 448.0).to(tl.float8e4nv),
            mask=slot_mask,
        )
    else:
        tl.store(k_dst + half_cols, n0, mask=slot_mask)
        tl.store(k_dst + half + half_cols, n1, mask=slot_mask)


def muse_glimmer_qk_norm_rope_qkv(
    projected: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    query_factor: float = 1.0,
    positions: torch.Tensor | None = None,
    inv_freq: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused unscaled Q/K RMSNorm, optional NeoX RoPE, and contiguous Q/K/V extraction from packed QKVG."""
    apply_rope = inv_freq is not None and inv_freq.numel() > 0
    if not can_muse_glimmer_qk_norm_rope(
        projected,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rotary_dim=head_dim if apply_rope else 0,
    ):
        raise ValueError("Muse-Glimmer fused QK-norm/RoPE requires CUDA row-contiguous BF16 packed QKVG")
    num_tokens = projected.shape[0]
    device = projected.device
    if apply_rope:
        if positions is None or positions.ndim != 1 or positions.shape[0] < num_tokens or positions.device != device:
            raise ValueError("RoPE requires 1D positions on the same device with length >= num_tokens")
        if inv_freq.ndim != 1 or inv_freq.shape[0] != head_dim // 2 or inv_freq.dtype != torch.float32 or inv_freq.device != device:
            raise ValueError("RoPE requires contiguous FP32 [head_dim // 2] inverse frequencies on the same device")

    q_out = torch.empty((num_tokens, num_q_heads, head_dim), dtype=projected.dtype, device=device)
    k_out = torch.empty((num_tokens, num_kv_heads, head_dim), dtype=projected.dtype, device=device)
    v_out = torch.empty((num_tokens, num_kv_heads, head_dim), dtype=projected.dtype, device=device)
    if num_tokens == 0:
        return q_out, k_out, v_out

    block_t, num_warps = _block_config(num_tokens)
    grid = (triton.cdiv(num_tokens, block_t), num_q_heads + 2 * num_kv_heads)
    q_flat = q_out.view(num_tokens, num_q_heads * head_dim)
    k_flat = k_out.view(num_tokens, num_kv_heads * head_dim)
    v_flat = v_out.view(num_tokens, num_kv_heads * head_dim)
    with _launch_device_context(device):
        torch.library.wrap_triton(_muse_glimmer_qk_norm_rope_qkv_kernel)[grid](
            projected,
            projected.stride(0),
            positions if apply_rope else projected,
            inv_freq if apply_rope else projected,
            q_flat,
            q_flat.stride(0),
            k_flat,
            k_flat.stride(0),
            v_flat,
            v_flat.stride(0),
            num_tokens,
            EPS=float(eps),
            QUERY_FACTOR=float(query_factor),
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            APPLY_ROPE=apply_rope,
            BLOCK_T=block_t,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    return q_out, k_out, v_out


def muse_glimmer_qk_norm_rope_kv_scatter(
    projected: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    query_factor: float = 1.0,
    positions: torch.Tensor,
    inv_freq: torch.Tensor | None = None,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    token_page_table: torch.Tensor | None = None,
    requests: torch.Tensor | None = None,
    state_rows: torch.Tensor | None = None,
    window_row_stride: int = 0,
    window: int = -1,
) -> torch.Tensor:
    """Fused unscaled Q/K RMSNorm, optional NeoX RoPE, slot calculation, and FP8/BF16 KV cache scatter."""
    apply_rope = inv_freq is not None and inv_freq.numel() > 0
    if not can_muse_glimmer_qk_norm_rope(
        projected,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rotary_dim=head_dim if apply_rope else 0,
    ):
        raise ValueError("Muse-Glimmer fused QK-norm/RoPE scatter requires CUDA row-contiguous BF16 packed QKVG")
    num_tokens = projected.shape[0]
    device = projected.device
    if positions.ndim != 1 or positions.shape[0] < num_tokens or positions.device != device:
        raise ValueError("fused KV scatter requires 1D positions on the same device with length >= num_tokens")
    if apply_rope and (
        inv_freq.ndim != 1
        or inv_freq.shape[0] != head_dim // 2
        or inv_freq.dtype != torch.float32
        or inv_freq.device != device
    ):
        raise ValueError("RoPE requires contiguous FP32 [head_dim // 2] inverse frequencies on the same device")
    if (
        k_cache.ndim != 4
        or v_cache.ndim != 4
        or k_cache.shape != v_cache.shape
        or k_cache.stride(3) != 1
        or v_cache.stride(3) != 1
        or k_cache.shape[1] <= 0
        or k_cache.shape[2] != num_kv_heads
        or k_cache.shape[3] != head_dim
        or k_cache.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
        or v_cache.dtype != k_cache.dtype
        or k_cache.device != device
        or v_cache.device != device
    ):
        raise ValueError("fused KV scatter requires matching 4D FP8/BF16 [pages, page_size, Hkv, D] caches")

    is_window = window > 0
    if is_window:
        if (
            requests is None
            or state_rows is None
            or requests.ndim != 1
            or requests.shape[0] < num_tokens
            or state_rows.ndim != 1
            or requests.device != device
            or state_rows.device != device
            or window_row_stride <= 0
        ):
            raise ValueError("SWA decode fused KV scatter requires requests, state_rows, and positive window_row_stride")
        slot_mode = 1
        table_ptr = positions
        table_stride = 0
        table_cols = 1
        req_ptr = requests
        srow_ptr = state_rows
        win_const = int(window)
    else:
        if (
            token_page_table is None
            or token_page_table.ndim != 2
            or token_page_table.shape[0] < num_tokens
            or token_page_table.shape[1] <= 0
            or token_page_table.stride(1) != 1
            or token_page_table.device != device
        ):
            raise ValueError("global fused KV scatter requires row-contiguous 2D token_page_table")
        slot_mode = 0
        table_ptr = token_page_table
        table_stride = token_page_table.stride(0)
        table_cols = token_page_table.shape[1]
        req_ptr = positions
        srow_ptr = positions
        win_const = 1

    kv_is_fp8 = k_cache.dtype == torch.float8_e4m3fn
    has_k_scale = kv_is_fp8 and k_scale is not None
    has_v_scale = kv_is_fp8 and v_scale is not None
    if has_k_scale and (k_scale.dtype != torch.float32 or k_scale.numel() != 1 or k_scale.device != device):
        raise ValueError("k_scale must be a single-element FP32 tensor on the same device")
    if has_v_scale and (v_scale.dtype != torch.float32 or v_scale.numel() != 1 or v_scale.device != device):
        raise ValueError("v_scale must be a single-element FP32 tensor on the same device")

    q_out = torch.empty((num_tokens, num_q_heads, head_dim), dtype=projected.dtype, device=device)
    if num_tokens == 0:
        return q_out

    page_tokens = int(k_cache.shape[1])
    cache_capacity = int(k_cache.shape[0]) * page_tokens
    block_t, num_warps = _block_config(num_tokens)
    grid = (triton.cdiv(num_tokens, block_t), num_q_heads + 2 * num_kv_heads)
    q_flat = q_out.view(num_tokens, num_q_heads * head_dim)
    with _launch_device_context(device):
        torch.library.wrap_triton(_muse_glimmer_qk_norm_rope_scatter_kernel)[grid](
            projected,
            projected.stride(0),
            positions,
            inv_freq if apply_rope else projected,
            q_flat,
            q_flat.stride(0),
            k_cache,
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache,
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            k_scale if has_k_scale else projected,
            v_scale if has_v_scale else projected,
            table_ptr,
            table_stride,
            table_cols,
            req_ptr,
            srow_ptr,
            int(window_row_stride),
            cache_capacity,
            num_tokens,
            EPS=float(eps),
            QUERY_FACTOR=float(query_factor),
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            APPLY_ROPE=apply_rope,
            SLOT_MODE=slot_mode,
            PAGE_TOKENS=page_tokens,
            WINDOW=win_const,
            KV_IS_FP8=kv_is_fp8,
            HAS_K_SCALE=has_k_scale,
            HAS_V_SCALE=has_v_scale,
            BLOCK_T=block_t,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    return q_out
