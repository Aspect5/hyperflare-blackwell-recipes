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
