# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and SM121 CUDA parity tests for Muse-Glimmer norm/MLP fusions, compact sparse verify, TP conv sharding, and VisionScratch aliasing."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.muse_glimmer import dflash as glimmer_dflash
from hyperflare_recipes.recipes.muse_glimmer.vision import VisionScratch
from ignition.preparation.scratch import GraphBufferPool


def _byte_interval(t: torch.Tensor) -> tuple[int, int]:
    start = t.data_ptr()
    return start, start + t.numel() * t.element_size()


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    s0, e0 = _byte_interval(a)
    s1, e1 = _byte_interval(b)
    return s0 < e1 and s1 < e0


def test_vision_scratch_pool_aliases_attention_and_mlp_cpu():
    pool = GraphBufferPool(torch.device("cpu"), chunk_bytes=2 << 20)
    cursor = pool.cursor()
    scratch = VisionScratch.allocate(1024, torch.device("cpu"), buffers=cursor)
    # Attention intermediates and MLP intermediate must share aliased memory while
    # staying disjoint from live residual/output tensors.
    assert any(
        _overlaps(scratch.intermediate, attn_buf)
        for attn_buf in (scratch.qkv, scratch.query, scratch.key, scratch.value, scratch.attended)
    )
    for live in (scratch.patches, scratch.hidden, scratch.projected, scratch.output):
        assert not _overlaps(scratch.intermediate, live)
        assert not _overlaps(scratch.qkv, live)


def test_dflash_forwards_convolution_runtime_and_tp2_conv_partition_cpu(monkeypatch):
    seen: list[object] = []

    def fake_init(self, *args, **kwargs):
        seen.append(kwargs.get("convolution_runtime"))

    monkeypatch.setattr(glimmer_dflash.DFlash2Preparation, "__init__", fake_init)
    sentinel_rt = object()
    w = SimpleNamespace(
        embedding=None,
        head=torch.empty((4, 4), dtype=torch.bfloat16),
        config=SimpleNamespace(vocabulary=202048),
    )
    glimmer_dflash.SpeculativePreparation(
        w, None, None, None, None, embedding_runtime=sentinel_rt
    )
    assert seen == [sentinel_rt]

    # Verify TP1 vs TP2 conv channel partitioning matches 2 * taps * hidden // group_size = 1664.
    channels = 2 * 2 * 6656 // 16
    assert channels == 1664
    assert TensorParallelShard(0, 1).partition(channels, alignment=4) == (0, 1664)
    assert TensorParallelShard(0, 2).partition(channels, alignment=4) == (0, 832)
    assert TensorParallelShard(1, 2).partition(channels, alignment=4) == (832, 1664)


def test_vocabulary_topk_compact_validation_cpu():
    from hyperflare_recipes.components.vocabulary_topk import PreparedVocabularyTopKDistributions

    req = SimpleNamespace(
        vocab_size=64,
        capacity=4,
        generation=torch.zeros(4, dtype=torch.int64),
        status=torch.zeros(4, dtype=torch.int32),
        histogram=torch.zeros((4, 64), dtype=torch.int32),
        parameters=torch.zeros((4, 6), dtype=torch.float32),
        top_k=torch.full((4,), 16, dtype=torch.int32),
        grammar_mask=torch.zeros((4, 2), dtype=torch.int32),
        grammar_enabled=torch.zeros(4, dtype=torch.int32),
    )
    logits = torch.zeros((4, 64), dtype=torch.bfloat16)
    slots = torch.arange(2, dtype=torch.int32)
    gens = torch.zeros(2, dtype=torch.int64)
    live = torch.tensor([2], dtype=torch.int32)
    cands = torch.zeros((2, 4), dtype=torch.int64)
    sample_idx = torch.zeros(8, dtype=torch.int64)

    with pytest.raises(ValueError, match="explicit batch and width"):
        PreparedVocabularyTopKDistributions(
            logits, req, slots, gens, live, cands,
            start=0, runtime=None, session=None, coordinator=None, name="t",
            sample_indices=sample_idx,
        )

    with pytest.raises(ValueError, match="sample_indices"):
        PreparedVocabularyTopKDistributions(
            logits, req, slots, gens, live, cands,
            start=0, runtime=None, session=None, coordinator=None, name="t",
            sample_indices=torch.zeros(6, dtype=torch.int64), batch=2, width=4,
        )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
def test_prepared_decoder_layer_sandwich_and_indexed_norm_cuda():
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.rms_norm import PreparedIndexedRMSNorm
    from hyperflare_recipes.recipes.muse_glimmer.decoder import PreparedDecoderLayer
    from hyperflare_recipes.recipes.muse_glimmer.model import norm as canonical_norm

    device = torch.device("cuda:0")
    tokens, hidden, samples = 32, 256, 8
    eps, post_eps = 1e-6, 1e-6
    gen = torch.Generator(device=device).manual_seed(0)

    def rand_w():
        return (torch.randn((hidden,), dtype=torch.bfloat16, device=device, generator=gen) * 0.1).contiguous()

    w0 = SimpleNamespace(
        input_norm=rand_w(),
        post_attention_norm=rand_w(),
        pre_feedforward_norm=rand_w(),
        post_feedforward_norm=rand_w(),
    )
    w1 = SimpleNamespace(
        input_norm=rand_w(),
        post_attention_norm=rand_w(),
        pre_feedforward_norm=rand_w(),
        post_feedforward_norm=rand_w(),
    )
    final_w = rand_w()

    # Deterministic linear stand-ins for attention & MLP to isolate 4-norm sandwich + residual fusion.
    attn_proj = (torch.randn((hidden, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous()
    mlp_proj = (torch.randn((hidden, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous()

    class _LinearAttn:
        def __call__(self, x):
            return x @ attn_proj, None

    class _LinearMLP:
        def __call__(self, x):
            return x @ mlp_proj

    scratch = SimpleNamespace(
        embedding=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
        normalized=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
        attention=SimpleNamespace(output=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)),
        mlp_output=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
        hidden=torch.zeros((samples, hidden), dtype=torch.bfloat16, device=device),
    )
    sample_indices = torch.tensor([0, 3, 7, 11, 15, 20, 25, 31], dtype=torch.int64, device=device)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        layer0 = PreparedDecoderLayer(
            w0, scratch, _LinearAttn(), _LinearMLP(),
            rms_norm_eps=eps, post_norm_eps=post_eps,
            fuse_input_residual=False, defer_post_mlp_add=True,
            session=session, name="test.l0",
        )
        layer1 = PreparedDecoderLayer(
            w1, scratch, _LinearAttn(), _LinearMLP(),
            rms_norm_eps=eps, post_norm_eps=post_eps,
            fuse_input_residual=True, defer_post_mlp_add=False,
            session=session, name="test.l1",
        )
        final_norm = PreparedIndexedRMSNorm(
            scratch.embedding, sample_indices, final_w, scratch.hidden,
            eps=eps, session=session, name="test.norm", zero_centered=False,
        ).functional()

        x = (torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.5).contiguous()

        @torch.compile(fullgraph=True)
        def run_fused(inp, idx):
            h = inp.clone()
            h, pending = layer0(h, None)
            h, pending = layer1(h, pending)
            assert pending is None
            return final_norm(h, idx)

        got = run_fused(x, sample_indices)
        # Also verify CUDA-graph capture and replay through the frozen session.
        graph_in = x.clone()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            graph_out = run_fused(graph_in, sample_indices)
        graph_out.fill_(float('nan'))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(graph_out, got)

    # Canonical Transformers reference
    def ref_layer(h, w):
        res = h
        h = canonical_norm("centered", w.input_norm, eps=eps)(h)
        h = h @ attn_proj
        h = res + canonical_norm("centered", w.post_attention_norm, eps=post_eps)(h)
        res = h
        h = canonical_norm("centered", w.pre_feedforward_norm, eps=eps)(h)
        h = h @ mlp_proj
        return res + canonical_norm("centered", w.post_feedforward_norm, eps=post_eps)(h)

    ref_h = ref_layer(ref_layer(x.clone(), w0), w1)
    ref_out = canonical_norm("rms", final_w, eps=eps)(ref_h[sample_indices])
    assert torch.allclose(got.float(), ref_out.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
def test_vocabulary_topk_compact_matches_dense_bit_exact_cuda():
    from hyperflare_recipes.components.vocabulary_topk import PreparedVocabularyTopKDistributions
    from ignition.components.sampling import DeviceRequestState, RUNNING

    device = torch.device("cuda:0")
    b, w, packed_t, vocab, top_k = 4, 8, 12, 2048, 16
    req = DeviceRequestState.allocate(capacity=8, vocab_size=vocab, device=device)
    req.status[:b] = RUNNING
    req.generation[:b] = 1
    req.parameters[:b, 0] = 0.8   # temperature
    req.parameters[:b, 1] = 0.95  # top_p
    req.parameters[:b, 2] = 0.0   # min_p
    req.parameters[:b, 3] = 1.0   # repetition
    req.top_k[:b] = top_k

    gen = torch.Generator(device=device).manual_seed(7)
    compact_logits = torch.randn((packed_t, vocab), dtype=torch.bfloat16, device=device, generator=gen) * 3.0
    token_limits = torch.tensor([5, 0, 4, 3], dtype=torch.int32, device=device)
    # Build packed sample_indices mapping each active (row, pos) to its unique slot in [0, packed_t).
    sample_indices = torch.zeros((b, w), dtype=torch.int64, device=device)
    cursor = 0
    for r in range(b):
        for p in range(int(token_limits[r].item())):
            sample_indices[r, p] = cursor
            cursor += 1
    assert cursor == packed_t
    dense_logits = compact_logits[sample_indices.reshape(-1)].view(b, w, vocab).contiguous()

    slots = torch.arange(b, dtype=torch.int32, device=device)
    gens = torch.ones(b, dtype=torch.int64, device=device)
    live = torch.tensor([b], dtype=torch.int32, device=device)
    cands = torch.randint(0, vocab, (b, w), dtype=torch.int64, device=device, generator=gen)

    dense_op = PreparedVocabularyTopKDistributions(
        dense_logits, req, slots, gens, live, cands,
        start=0, runtime=None, session=None, coordinator=None, name="dense",
        max_top_k=top_k, token_limits=token_limits, grammar_delivery=False,
    )
    dense_op.prepare()
    dense_op.functional()

    compact_op = PreparedVocabularyTopKDistributions(
        compact_logits, req, slots, gens, live, cands,
        start=0, runtime=None, session=None, coordinator=None, name="compact",
        max_top_k=top_k, token_limits=token_limits,
        sample_indices=sample_indices.reshape(-1), batch=b, width=w,
        grammar_delivery=False,
    )
    compact_op.prepare()
    compact_op.functional()

    ids_d, probs_d, valid_d = dense_op.run(dense_logits, cands, token_limits=token_limits)
    ids_c, probs_c, valid_c = compact_op.run(
        compact_logits, cands, token_limits=token_limits, sample_indices=sample_indices.reshape(-1)
    )
    assert torch.equal(valid_c, valid_d)
    assert torch.equal(ids_c, ids_d)
    assert torch.equal(probs_c, probs_d)


def test_muse_glimmer_target_decoder_advertises_compact_logits_cpu():
    from functools import partial
    from hyperflare_recipes.components.parallel_draft import _supports_compact_logits
    from hyperflare_recipes.recipes.muse_glimmer.dflash import _target_decoder

    assert _supports_compact_logits(_target_decoder) is True
    assert _supports_compact_logits(partial(_target_decoder, embedding_runtime=None)) is True


def test_vocabulary_topk_compact_geometry_and_run_validation_cpu():
    from hyperflare_recipes.components.vocabulary_topk import PreparedVocabularyTopKDistributions

    req = SimpleNamespace(
        vocab_size=64,
        capacity=4,
        generation=torch.zeros(4, dtype=torch.int64),
        status=torch.zeros(4, dtype=torch.int32),
        histogram=torch.zeros((4, 64), dtype=torch.int32),
        parameters=torch.zeros((4, 6), dtype=torch.float32),
        top_k=torch.full((4,), 16, dtype=torch.int32),
        grammar_mask=torch.zeros((4, 2), dtype=torch.int32),
        grammar_enabled=torch.zeros(4, dtype=torch.int32),
    )
    logits = torch.zeros((4, 64), dtype=torch.bfloat16)
    slots = torch.arange(2, dtype=torch.int32)
    gens = torch.zeros(2, dtype=torch.int64)
    live = torch.tensor([2], dtype=torch.int32)
    cands = torch.zeros((2, 4), dtype=torch.int64)
    sample_idx = torch.zeros(8, dtype=torch.int64)

    # _geometry(batch, width) must validate types/positivity before computing batch * width.
    with pytest.raises(ValueError):
        PreparedVocabularyTopKDistributions(
            logits, req, slots, gens, live, cands,
            start=0, runtime=None, session=None, coordinator=None, name="bad_geom",
            sample_indices=sample_idx, batch="bad", width=4,
        )
    with pytest.raises(ValueError):
        PreparedVocabularyTopKDistributions(
            logits, req, slots, gens, live, cands,
            start=0, runtime=None, session=None, coordinator=None, name="zero_geom",
            sample_indices=sample_idx, batch=0, width=4,
        )

    # Validate run() checks sample_indices shape/dtype and logits local_vocab width.
    op = PreparedVocabularyTopKDistributions(
        logits, req, slots, gens, live, cands,
        start=0, runtime=None, session=None, coordinator=None, name="ok",
        sample_indices=sample_idx, batch=2, width=4, grammar_delivery=False,
    )
    op.operations = (object(), object())
    op._functional = True
    with pytest.raises(ValueError, match="matching prepared capacity"):
        op.run(torch.zeros((4, 32), dtype=torch.bfloat16), cands, sample_indices=sample_idx)
    with pytest.raises(ValueError, match="sample_indices"):
        op.run(logits, cands, sample_indices=torch.zeros(6, dtype=torch.int64))
    with pytest.raises(ValueError, match="sample_indices"):
        op.run(logits, cands, sample_indices=torch.zeros(8, dtype=torch.int32))


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
def test_vocabulary_topk_compact_oob_fails_closed_and_logprobs_contract_cuda():
    from hyperflare_recipes.components.vocabulary_logprobs import PreparedVocabularyParallelLogprobs
    from hyperflare_recipes.components.vocabulary_topk import PreparedVocabularyTopKDistributions
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from ignition.components.completion import CompletionOutputs

    device = torch.device("cuda:0")
    b, w, packed_t, vocab, top_k = 2, 4, 5, 2048, 16
    req = DeviceRequestState.allocate(capacity=4, vocab_size=vocab, device=device)
    req.status[:b] = RUNNING
    req.generation[:b] = 1
    req.parameters[:b, 0] = 1.0
    req.parameters[:b, 1] = 0.95
    req.parameters[:b, 2] = 0.0
    req.parameters[:b, 3] = 1.0
    req.top_k[:b] = top_k

    gen = torch.Generator(device=device).manual_seed(11)
    compact_logits = torch.randn((packed_t, vocab), dtype=torch.bfloat16, device=device, generator=gen) * 2.0
    token_limits = torch.tensor([4, 4], dtype=torch.int32, device=device)
    # Row 0: lanes 0,1 valid; lane 2 negative OOB (-1); lane 3 upper OOB (packed_t).
    # Row 1: lanes 0,1,2 valid; lane 3 OOB (packed_t + 7).
    sample_indices = torch.tensor(
        [[0, 1, -1, packed_t], [2, 3, 4, packed_t + 7]],
        dtype=torch.int64,
        device=device,
    )
    slots = torch.arange(b, dtype=torch.int32, device=device)
    gens = torch.ones(b, dtype=torch.int64, device=device)
    live = torch.tensor([b], dtype=torch.int32, device=device)
    cands = torch.randint(0, vocab, (b, w), dtype=torch.int64, device=device, generator=gen)

    op = PreparedVocabularyTopKDistributions(
        compact_logits, req, slots, gens, live, cands,
        start=0, runtime=None, session=None, coordinator=None, name="compact_oob",
        max_top_k=top_k, token_limits=token_limits,
        sample_indices=sample_indices.reshape(-1), batch=b, width=w,
        grammar_delivery=False,
    )
    op.prepare()
    op.functional()
    _, _, valid = op.run(
        compact_logits, cands, token_limits=token_limits, sample_indices=sample_indices.reshape(-1)
    )
    expected_valid = torch.tensor(
        [[True, True, False, False], [True, True, True, False]],
        dtype=torch.bool,
        device=device,
    )
    assert torch.equal(valid, expected_valid)

    # Also verify PreparedVocabularyParallelLogprobs prepared with compact_kw accepts
    # compact [T, local_V] logits + sample_indices without contract errors.
    completion = CompletionOutputs.allocate((2, 4, 32), device=device)
    completion.requested[:b] = 1
    for r, emitted in enumerate((2, 3)):
        completion.records[0, r, 0] = 1
        completion.records[0, r, 8] = emitted
        completion.records[0, r, 16:16 + emitted] = torch.arange(emitted, device=device)
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    logprobs = PreparedVocabularyParallelLogprobs(
        compact_logits, completion, slots, gens, live, frame,
        vocabulary=vocab, offset=0, runtime=None, session=None,
        coordinator=None, name="compact_lp",
        sample_indices=sample_indices.reshape(-1), batch=b, width=w,
    )
    assert logprobs.has_indices is True
    logprobs.prepare()
    logprobs.functional(session=None)
    # Must execute cleanly with sample_indices (previously raised ValueError when compact_kw was omitted).
    logprobs.run(compact_logits, sample_indices=sample_indices.reshape(-1))


def test_muse_glimmer_qk_norm_rope_eligibility_and_offline_compile_cpu():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from hyperflare_recipes.recipes.muse_glimmer.qk_norm_rope import (
        _muse_glimmer_qk_norm_rope_qkv_kernel,
        _muse_glimmer_qk_norm_rope_scatter_kernel,
        can_muse_glimmer_qk_norm_rope,
    )

    class _FakeCudaTensor:
        def __init__(self, shape, *, stride=None, dtype=torch.bfloat16, is_cuda=True):
            self.shape = shape
            self.ndim = len(shape)
            self._stride = stride if stride is not None else (shape[1], 1)
            self.dtype = dtype
            self.is_cuda = is_cuda

        def stride(self, dim):
            return self._stride[dim]

    good = _FakeCudaTensor((16, (16 + 2 + 16) * 128))
    assert can_muse_glimmer_qk_norm_rope(good, num_q_heads=16, num_kv_heads=1, head_dim=128, rotary_dim=128)
    assert can_muse_glimmer_qk_norm_rope(good, num_q_heads=16, num_kv_heads=1, head_dim=128, rotary_dim=0)
    # Reject CPU, non-BF16, partial RoPE, non-power-of-two head_dim, narrow width, and non-unit inner stride.
    assert not can_muse_glimmer_qk_norm_rope(
        torch.empty((16, (16 + 2 + 16) * 128), dtype=torch.bfloat16),
        num_q_heads=16, num_kv_heads=1, head_dim=128, rotary_dim=128,
    )
    assert not can_muse_glimmer_qk_norm_rope(
        _FakeCudaTensor((16, (16 + 2 + 16) * 128), dtype=torch.float32),
        num_q_heads=16, num_kv_heads=1, head_dim=128, rotary_dim=128,
    )
    assert not can_muse_glimmer_qk_norm_rope(good, num_q_heads=16, num_kv_heads=1, head_dim=128, rotary_dim=64)
    assert not can_muse_glimmer_qk_norm_rope(good, num_q_heads=16, num_kv_heads=1, head_dim=96, rotary_dim=96)
    assert not can_muse_glimmer_qk_norm_rope(
        _FakeCudaTensor((16, (16 + 1) * 128)),
        num_q_heads=16, num_kv_heads=1, head_dim=128, rotary_dim=128,
    )
    assert not can_muse_glimmer_qk_norm_rope(
        _FakeCudaTensor((16, (16 + 2 + 16) * 128), stride=(1, 16)),
        num_q_heads=16, num_kv_heads=1, head_dim=128, rotary_dim=128,
    )

    if os.environ.get("TRITON_INTERPRET") == "1":
        return

    target = GPUTarget("cuda", 120, 32)
    qkv_sig = {
        "projected_ptr": "*bf16", "proj_stride": "i32",
        "positions_ptr": "*i64", "inv_freq_ptr": "*fp32",
        "q_out_ptr": "*bf16", "q_out_stride": "i32",
        "k_out_ptr": "*bf16", "k_out_stride": "i32",
        "v_out_ptr": "*bf16", "v_out_stride": "i32",
        "num_tokens": "i32",
    }
    for block_t, warps, apply_rope, qf in ((1, 2, True, 1.0), (16, 4, False, 1.25)):
        compiled = triton.compiler.compile(
            ASTSource(
                fn=_muse_glimmer_qk_norm_rope_qkv_kernel,
                signature=qkv_sig,
                constexprs={
                    "EPS": 1e-6, "QUERY_FACTOR": qf, "NUM_Q_HEADS": 16, "NUM_KV_HEADS": 1,
                    "HEAD_DIM": 128, "APPLY_ROPE": apply_rope, "BLOCK_T": block_t,
                },
            ),
            target=target,
            options={"num_warps": warps, "enable_fp_fusion": False},
        )
        assert len(compiled.asm["ptx"]) > 0

    for slot_mode, apply_rope, kv_fp8, has_scale in (
        (0, False, True, True),
        (1, True, True, True),
        (0, False, False, False),
    ):
        kv_ty = "*fp8e4nv" if kv_fp8 else "*bf16"
        scatter_sig = {
            "projected_ptr": "*bf16", "proj_stride": "i32",
            "positions_ptr": "*i64", "inv_freq_ptr": "*fp32" if apply_rope else "*bf16",
            "q_out_ptr": "*bf16", "q_out_stride": "i32",
            "k_cache_ptr": kv_ty, "k_cache_s0": "i64", "k_cache_s1": "i64", "k_cache_s2": "i64",
            "v_cache_ptr": kv_ty, "v_cache_s0": "i64", "v_cache_s1": "i64", "v_cache_s2": "i64",
            "k_scale_ptr": "*fp32" if has_scale else "*bf16",
            "v_scale_ptr": "*fp32" if has_scale else "*bf16",
            "token_page_table_ptr": "*i32" if slot_mode == 0 else "*i64",
            "table_stride": "i32", "table_cols": "i32",
            "requests_ptr": "*i64", "state_rows_ptr": "*i64",
            "window_row_stride": "i32", "cache_capacity": "i64", "num_tokens": "i32",
        }
        compiled = triton.compiler.compile(
            ASTSource(
                fn=_muse_glimmer_qk_norm_rope_scatter_kernel,
                signature=scatter_sig,
                constexprs={
                    "EPS": 1e-6, "QUERY_FACTOR": 1.0, "NUM_Q_HEADS": 16, "NUM_KV_HEADS": 1,
                    "HEAD_DIM": 128, "APPLY_ROPE": apply_rope, "SLOT_MODE": slot_mode,
                    "PAGE_TOKENS": 128, "WINDOW": 2048 if slot_mode == 1 else 1,
                    "KV_IS_FP8": kv_fp8, "HAS_K_SCALE": has_scale, "HAS_V_SCALE": has_scale,
                    "BLOCK_T": 1,
                },
            ),
            target=target,
            options={"num_warps": 2, "enable_fp_fusion": False},
        )
        assert len(compiled.asm["ptx"]) > 0


def test_prepared_attention_routes_fused_qk_norm_rope_cpu(monkeypatch):
    from hyperflare_recipes.recipes.muse_glimmer import attention as glimmer_attn
    from hyperflare_recipes.recipes.muse_glimmer.config import AttentionGeometry

    calls: list[tuple[str, dict]] = []

    def fake_scatter(projected, **kwargs):
        calls.append(("scatter", kwargs))
        return torch.zeros((projected.shape[0], kwargs["num_q_heads"], kwargs["head_dim"]), dtype=projected.dtype)

    def fake_qkv(projected, **kwargs):
        calls.append(("qkv", kwargs))
        t, hq, hkv, d = projected.shape[0], kwargs["num_q_heads"], kwargs["num_kv_heads"], kwargs["head_dim"]
        return (
            torch.zeros((t, hq, d), dtype=projected.dtype),
            torch.ones((t, hkv, d), dtype=projected.dtype),
            torch.full((t, hkv, d), 2.0, dtype=projected.dtype),
        )

    monkeypatch.setattr(glimmer_attn, "muse_glimmer_qk_norm_rope_kv_scatter", fake_scatter)
    monkeypatch.setattr(glimmer_attn, "muse_glimmer_qk_norm_rope_qkv", fake_qkv)
    monkeypatch.setattr(glimmer_attn, "stage_windows", lambda *args, **kwargs: None)

    t, hq, hkv, d = 4, 2, 1, 16
    projected = torch.randn((t, (2 * hq + 2 * hkv) * d), dtype=torch.bfloat16)
    gate_expected = projected[:, (hq + 2 * hkv) * d :]
    meta = SimpleNamespace(
        positions=torch.arange(t, dtype=torch.int64),
        lengths=torch.tensor([t], dtype=torch.int64),
        starts=torch.tensor([0], dtype=torch.int64),
        requests=torch.zeros((t,), dtype=torch.int64),
        state_rows=torch.tensor([1], dtype=torch.int64),
        token_page_table=torch.zeros((t, 2), dtype=torch.int32),
        page_table=torch.zeros((1, 2), dtype=torch.int32),
        query_start_loc=torch.tensor([0, t], dtype=torch.int32),
    )

    for mode, window, rotary_dim, expected_kind in (
        ("verify", -1, 0, "scatter"),
        ("decode", 2048, d, "scatter"),
        ("verify", 2048, d, "qkv"),
    ):
        calls.clear()
        attn = glimmer_attn.PreparedAttention.__new__(glimmer_attn.PreparedAttention)
        torch.nn.Module.__init__(attn)
        attn.geometry = AttentionGeometry(
            heads=hq, kv_heads=hkv, key_dim=d, value_dim=d,
            rotary_dim=rotary_dim, theta=500000.0 if rotary_dim else 0.0, window=window,
        )
        attn.mode = mode
        attn.heads = hq
        attn.kv_heads = hkv
        attn.rms_norm_eps = 1e-6
        attn.query_factor = 1.0
        attn.inverse = torch.ones((d // 2,), dtype=torch.float32) if rotary_dim else torch.empty(0, dtype=torch.float32)
        attn.k_scale = torch.tensor([0.25], dtype=torch.float32)
        attn.v_scale = torch.tensor([0.5], dtype=torch.float32)
        attn.scatter_key_cache = torch.zeros((2, 128, hkv, d), dtype=torch.float8_e4m3fn)
        attn.scatter_value_cache = torch.zeros((2, 128, hkv, d), dtype=torch.float8_e4m3fn)
        attn.key_cache = torch.zeros((2, 2048, hkv, d), dtype=torch.float8_e4m3fn)
        attn.value_cache = torch.zeros((2, 2048, hkv, d), dtype=torch.float8_e4m3fn)
        attn.kv_dtype = torch.float8_e4m3fn
        attn.staged_shape = (1, 128, hkv, d)
        attn.staged_pages = torch.zeros((1, 1), dtype=torch.int32)
        attn.window_row_stride = 16
        attn.window_columns = torch.arange(16, dtype=torch.int32)
        attn._use_fused_qk_norm_rope = True
        attn._active_metadata = meta
        attn._active_records = []
        attn.projection = lambda x: projected
        attn.attention = lambda q, **kw: torch.ones_like(q)

        out = attn._forward_gated(torch.zeros((t, 32), dtype=torch.bfloat16))
        assert len(calls) == 1 and calls[0][0] == expected_kind
        assert torch.allclose(out.float(), torch.sigmoid(gate_expected.float()), atol=1e-2)
        if expected_kind == "qkv":
            assert len(attn._active_records) == 1
        else:
            assert calls[0][1]["window"] == window


def _eager_muse_glimmer_qk_norm_rope(projected, *, heads, kv_heads, head_dim, eps, query_factor, positions, inv_freq):
    from hyperflare_recipes.recipes.muse_glimmer.model import norm

    t = projected.shape[0]
    q, k, v, _ = projected.split((heads * head_dim, kv_heads * head_dim, kv_heads * head_dim, heads * head_dim), -1)
    qk_norm = norm("rms", dimension=head_dim, eps=eps, with_scale=False)
    q = qk_norm(q.view(t, heads, head_dim)) * query_factor
    k = qk_norm(k.view(t, kv_heads, head_dim))
    v = v.view(t, kv_heads, head_dim).contiguous()
    if inv_freq is not None and inv_freq.numel() > 0:
        freqs = positions.clamp_min(0).float()[:, None] * inv_freq[None]
        angles = torch.cat((freqs, freqs), -1)
        cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
        def _rot(val):
            left, right = val.chunk(2, -1)
            return val * cos[:, None] + torch.cat((-right, left), -1) * sin[:, None]
        q, k = _rot(q), _rot(k)
    return q.contiguous(), k.contiguous(), v


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
@torch.no_grad()
def test_muse_glimmer_qk_norm_rope_qkv_and_scatter_parity_cuda():
    from hyperflare_recipes.recipes.muse_glimmer.qk_norm_rope import (
        muse_glimmer_qk_norm_rope_kv_scatter,
        muse_glimmer_qk_norm_rope_qkv,
    )

    device = torch.device("cuda:0")
    heads, kv_heads, head_dim, eps = 16, 1, 128, 1e-6
    inv_freq = (1.0 / (500000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))).contiguous()
    gen = torch.Generator(device=device).manual_seed(42)

    # 1. QKV extraction parity across small decode/verify and large prefill token counts + RoPE/NoPE + query_factor.
    for tokens, apply_rope, qf in ((1, True, 1.0), (16, True, 1.0), (64, True, 1.25), (300, False, 1.0)):
        projected = (torch.randn((tokens, (2 * heads + 2 * kv_heads) * head_dim), dtype=torch.bfloat16, device=device, generator=gen) * 2.5).contiguous()
        positions = torch.randint(-2, 4096, (tokens,), dtype=torch.int64, device=device, generator=gen)
        use_inv = inv_freq if apply_rope else None
        q_ref, k_ref, v_ref = _eager_muse_glimmer_qk_norm_rope(
            projected, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=qf, positions=positions, inv_freq=use_inv,
        )
        q_got, k_got, v_got = muse_glimmer_qk_norm_rope_qkv(
            projected, num_q_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=qf, positions=positions, inv_freq=use_inv,
        )
        torch.testing.assert_close(q_got.float(), q_ref.float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(k_got.float(), k_ref.float(), rtol=2e-2, atol=2e-2)
        assert torch.equal(v_got, v_ref)

    # 2. Global NoPE (SLOT_MODE=0) and SWA decode RoPE (SLOT_MODE=1) KV scatter parity (FP8 scaled, FP8 unscaled, BF16)
    #    including inactive positions (< 0) and unmapped pages (-1) leaving sentinel cache slots untouched.
    tokens = 16
    projected = (torch.randn((tokens, (2 * heads + 2 * kv_heads) * head_dim), dtype=torch.bfloat16, device=device, generator=gen) * 3.0).contiguous()
    positions = torch.tensor([0, 1, 127, 128, 255, 2047, 2048, 2049, -1, -1, 5, 130, 260, 2100, -1, 7], dtype=torch.int64, device=device)
    token_page_table = torch.tensor(
        [[1, 2, 3, 4]] * 12 + [[1, -1, 3, 4]] * 4,
        dtype=torch.int32,
        device=device,
    )
    requests = torch.arange(tokens, dtype=torch.int64, device=device) % 2
    state_rows = torch.tensor([0, 1], dtype=torch.int64, device=device)
    k_scale = torch.tensor([0.05], dtype=torch.float32, device=device)
    v_scale = torch.tensor([0.08], dtype=torch.float32, device=device)

    for kv_dtype, scales in (
        (torch.float8_e4m3fn, (k_scale, v_scale)),
        (torch.float8_e4m3fn, (None, None)),
        (torch.bfloat16, (None, None)),
    ):
        # Global NoPE scatter (window=-1).
        kc = torch.full((6, 128, kv_heads, head_dim), 1.5, dtype=torch.bfloat16, device=device).to(kv_dtype)
        vc = torch.full((6, 128, kv_heads, head_dim), -1.5, dtype=torch.bfloat16, device=device).to(kv_dtype)
        kc_ref, vc_ref = kc.clone(), vc.clone()
        q_ref, k_ref, v_ref = _eager_muse_glimmer_qk_norm_rope(
            projected, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=1.0, positions=positions, inv_freq=None,
        )
        q_got = muse_glimmer_qk_norm_rope_kv_scatter(
            projected, num_q_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=1.0, positions=positions, inv_freq=None,
            k_cache=kc, v_cache=vc, k_scale=scales[0], v_scale=scales[1],
            token_page_table=token_page_table, window=-1,
        )
        torch.testing.assert_close(q_got.float(), q_ref.float(), rtol=2e-2, atol=2e-2)
        for i in range(tokens):
            p = int(positions[i].item())
            if p < 0:
                continue
            col = min(p // 128, token_page_table.shape[1] - 1)
            page = int(token_page_table[i, col].item())
            if page < 0:
                continue
            off = p % 128
            kv_k = k_ref[i].float()
            kv_v = v_ref[i].float()
            if kv_dtype == torch.float8_e4m3fn:
                if scales[0] is not None:
                    kv_k = kv_k / scales[0].float()
                    kv_v = kv_v / scales[1].float()
                kc_ref[page, off] = kv_k.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                vc_ref[page, off] = kv_v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            else:
                kc_ref[page, off] = k_ref[i]
                vc_ref[page, off] = v_ref[i]
        torch.testing.assert_close(kc.float(), kc_ref.float(), rtol=2e-2, atol=2e-2)
        if kv_dtype == torch.float8_e4m3fn:
            assert torch.equal(vc.view(torch.uint8), vc_ref.view(torch.uint8))
        else:
            assert torch.equal(vc, vc_ref)

        # SWA decode RoPE scatter (window=2048, window_row_stride=16 pages/row).
        kc_w = torch.full((32, 128, kv_heads, head_dim), 1.25, dtype=torch.bfloat16, device=device).to(kv_dtype)
        vc_w = torch.full((32, 128, kv_heads, head_dim), -1.25, dtype=torch.bfloat16, device=device).to(kv_dtype)
        kc_w_ref, vc_w_ref = kc_w.clone(), vc_w.clone()
        # Use unique positions per request so scatter writes are deterministic.
        swa_pos = torch.tensor([0, 1, 2047, 2048, 5, 6, -1, -1, 10, 11, 2050, 2051, 20, 21, -1, 25], dtype=torch.int64, device=device)
        q_ref_w, k_ref_w, v_ref_w = _eager_muse_glimmer_qk_norm_rope(
            projected, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=1.0, positions=swa_pos, inv_freq=inv_freq,
        )
        q_got_w = muse_glimmer_qk_norm_rope_kv_scatter(
            projected, num_q_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=1.0, positions=swa_pos, inv_freq=inv_freq,
            k_cache=kc_w, v_cache=vc_w, k_scale=scales[0], v_scale=scales[1],
            requests=requests, state_rows=state_rows, window_row_stride=16, window=2048,
        )
        torch.testing.assert_close(q_got_w.float(), q_ref_w.float(), rtol=2e-2, atol=2e-2)
        for i in range(tokens):
            p = int(swa_pos[i].item())
            if p < 0:
                continue
            srow = int(state_rows[requests[i]].item())
            slot = srow * 16 * 128 + (p % 2048)
            page, off = slot // 128, slot % 128
            kv_k = k_ref_w[i].float()
            kv_v = v_ref_w[i].float()
            if kv_dtype == torch.float8_e4m3fn:
                if scales[0] is not None:
                    kv_k = kv_k / scales[0].float()
                    kv_v = kv_v / scales[1].float()
                kc_w_ref[page, off] = kv_k.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                vc_w_ref[page, off] = kv_v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            else:
                kc_w_ref[page, off] = k_ref_w[i]
                vc_w_ref[page, off] = v_ref_w[i]
        torch.testing.assert_close(kc_w.float(), kc_w_ref.float(), rtol=2e-2, atol=2e-2)
        if kv_dtype == torch.float8_e4m3fn:
            assert torch.equal(vc_w.view(torch.uint8), vc_w_ref.view(torch.uint8))
        else:
            assert torch.equal(vc_w, vc_w_ref)

    # 3. Verify torch.compile(fullgraph=True) + torch.cuda.CUDAGraph() capture & replay for both kernels.
    @torch.compile(fullgraph=True)
    def compiled_both(proj, pos, tpt, kc_in, vc_in, ks, vs):
        q1, k1, v1 = muse_glimmer_qk_norm_rope_qkv(
            proj, num_q_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=1.0, positions=pos, inv_freq=inv_freq,
        )
        q2 = muse_glimmer_qk_norm_rope_kv_scatter(
            proj, num_q_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=1.0, positions=pos, inv_freq=None,
            k_cache=kc_in, v_cache=vc_in, k_scale=ks, v_scale=vs,
            token_page_table=tpt, window=-1,
        )
        return q1, k1, v1, q2

    kc_g = torch.zeros((6, 128, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
    vc_g = torch.zeros((6, 128, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
    q1_e, k1_e, v1_e, q2_e = compiled_both(projected, positions, token_page_table, kc_g, vc_g, k_scale, v_scale)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q1_g, k1_g, v1_g, q2_g = compiled_both(projected, positions, token_page_table, kc_g, vc_g, k_scale, v_scale)
    q1_g.fill_(float("nan"))
    q2_g.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(q1_g, q1_e)
    assert torch.equal(k1_g, k1_e)
    assert torch.equal(v1_g, v1_e)
    assert torch.equal(q2_g, q2_e)
