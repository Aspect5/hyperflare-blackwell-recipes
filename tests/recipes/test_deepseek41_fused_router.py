# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 target routing declarations, capture and graph replay."""

import os
from types import SimpleNamespace

import pytest
import torch
from b12x.moe._fused_router_topk import PreparedFusedRouterTopK
from b12x.preparation import PreparationSession
from b12x.preparation.types import DeviceIdentity
from ignition.preparation.tuning import RecordedPreparationSession
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import fused_router
from hyperflare_recipes.components.moe import RouterScratch
from hyperflare_recipes.recipes.deepseek41 import decoder


def _prepare(session, source, weight, correction, live, name):
    rows, experts = source.shape[0], weight.shape[0]
    return fused_router.PreparedFusedRouter(
        source, weight, torch.empty((rows, experts), device=source.device),
        RouterScratch.allocate(rows, source.device, experts=experts, top_k=6),
        session=session, name=name, score_func="sqrtsoftplus", renormalize=True,
        routed_scaling_factor=2.5, correction_bias=correction, num_valid_tokens=live,
    ).functional(session=session)


@pytest.mark.parametrize("rows,valid,bias_dtype", [(3, True, torch.float32), (6, False, torch.bfloat16)])
def test_fused_router_declaration_and_capture(monkeypatch, rows, valid, bias_dtype):
    device = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    x = torch.empty(rows, 5120, dtype=torch.bfloat16)
    w = torch.empty(384, 5120, dtype=torch.bfloat16)
    correction = torch.zeros(384, dtype=bias_dtype)
    live = torch.tensor([rows], dtype=torch.int32) if valid else None
    with RecordedPreparationSession(device="cpu", checkpoint="ds41", workload_schema="test",
                                    numerical_policy="bf16") as session:
        first, second = [_prepare(session, x, w, correction, live, name) for name in ("a", "b")]
        assert first.counters.data_ptr() != second.counters.data_ptr()
        assert first.counters.shape == (25,) and first.counters.dtype == torch.int32
        assert not first.counters.count_nonzero()
        plan = first.plan
        assert session._recorded_requests["a"].plan is plan
        assert plan.component_id == "moe.fused_router_topk" and plan.override is None
        query = plan.query
        assert (query.max_rows, query.hidden, query.experts, query.top_k) == (rows, 5120, 384, 6)
        assert query.has_valid_tokens is valid and query.has_correction_bias and not query.has_image_bias
        assert query.bias_dtype == str(bias_dtype).removeprefix("torch.")
        assert query.score_func == "sqrtsoftplus" and query.renormalize
        layer = object.__new__(decoder.PreparedLayer)
        layer.router_projection, layer.router = None, first
        layer.concurrent_shared = SimpleNamespace(start=lambda source, anchors: anchors)
        configs = [cfg for _, cfg in plan.contract.choices(query, device)]
        assert configs
        # Exercise both the cluster and global split-K layouts without loading a GPU program.
        for cfg in {c.use_dsmem: c for c in configs}.values():
            state = PreparedFusedRouterTopK(query, cfg, x.device, runner=None)
            monkeypatch.setattr(fused_router, "require_prepared", lambda *_: state)
            first._bind()

            def forward(source, count):
                logits, route, anchors = layer._route_and_start_shared(source, None, count)
                assert anchors[0] is logits and anchors[1] is route.ids
                return logits, route.selected_logits, route.ids, route.weights

            graph = make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=True)(x, live)
            calls = [node for node in graph.graph.nodes if node.op == "call_function"
                     and node.target == torch.ops.flare.fused_router_topk_out.default]
            assert len(calls) == 1
            args = calls[0].args
            assert (args[3] is not None) == valid
            assert args[4].meta["val"].shape == state.partials_shape
            assert args[-2:] == (2.5, plan.handle)
            assert [(arg.meta["val"].shape, arg.meta["val"].dtype) for arg in args[6:10]] == [
                ((rows, 384), torch.float32), ((rows, 6), torch.float32),
                ((rows, 6), torch.int32), ((rows, 6), torch.float32),
            ]
        with pytest.raises(ValueError, match="routing options"):
            first(x, num_valid_tokens=None if valid else torch.ones(1, dtype=torch.int32))
        if valid:
            with pytest.raises(ValueError, match="int32"):
                first(x, num_valid_tokens=live.long())


def test_sm120_router_rejects_unsupported_layouts(monkeypatch):
    x = torch.empty(3, 5120, dtype=torch.bfloat16)
    w = torch.empty(384, 5120, dtype=torch.bfloat16)
    bias = torch.zeros(384)
    assert not fused_router.sm120_router_layout(x, w, bias, top_k=6)
    monkeypatch.setattr(fused_router.fused_moe, "supports_fused_router_topk", lambda *_: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    assert fused_router.sm120_router_layout(x, w, bias, top_k=6)
    assert not fused_router.sm120_router_layout(x, w.float(), bias, top_k=6)
    assert not fused_router.sm120_router_layout(x[:, ::2], w[:, ::2], bias, top_k=6)
    assert not fused_router.sm120_router_layout(x, w, torch.zeros(385)[1:], top_k=6)
    assert not fused_router.sm120_router_layout(x, w, None, top_k=6)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 1))
    assert not fused_router.sm120_router_layout(x, w, bias, top_k=6)


@pytest.mark.parametrize("mode,rows,world,offloaded,expected", [
    ("verify", 3, 1, True, True), ("decode", 1, 1, True, True), ("draft", 3, 1, True, False),
    ("prefill", 6, 1, True, False), ("verify", 9, 1, True, False),
    ("verify", 6, 2, True, False), ("verify", 6, 1, False, False),
])
def test_target_layer_selects_one_router(monkeypatch, mode, rows, world, offloaded, expected):
    scratch = decoder.Scratch.allocate(rows, 1, world, "meta")
    metadata = SimpleNamespace(token_ids=torch.empty(rows, device="meta"),
                               live_counts=torch.empty(2, dtype=torch.int32, device="meta"))
    text = dict(rms_norm_eps=1e-6, hc_eps=1e-6, hc_sinkhorn_iters=20, scoring_func="sqrtsoftplus",
                norm_topk_prob=True, routed_scaling_factor=2.5, swiglu_limit=10.)
    weights = SimpleNamespace(engram=None, attention=None, experts=SimpleNamespace(
        router=torch.empty((384, 5120), dtype=torch.bfloat16, device="meta"),
        correction=torch.empty(384, device="meta"), vision_correction=None, shared=None,
        experts=SimpleNamespace(_is_offloaded_layer_scales=offloaded)))

    class Component:
        plan = object()

        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    for name in ("PreparedMHC", "PreparedAttention", "PreparedAllReduce",
                 "PreparedRoutedExperts", "PreparedMLP", "PreparedMHCPost"):
        monkeypatch.setattr(decoder, name, Component)
    monkeypatch.setattr(decoder, "_mhc_weights", lambda *args: None)
    monkeypatch.setattr(decoder, "sm120_router_layout", lambda *args, **kwargs: True)
    with RecordedPreparationSession(device="cpu", checkpoint="ds41", workload_schema="test",
                                    numerical_policy="bf16") as session:
        layer = decoder.PreparedLayer(
            3, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
            shard=SimpleNamespace(world_size=world), mode=mode, runtime=None, coordinator=None,
            session=session, name="layer", workspace=SimpleNamespace(overlap=False), carry=False, defer_post=True,
        )
        assert (layer.router_projection is None) == expected
        assert isinstance(layer.router, fused_router.PreparedFusedRouter) == expected
        assert layer.router.plan.query.has_valid_tokens
        assert tuple(session._recorded_requests) == (
            ("layer.router_topk",) if expected else ("layer.router", "layer.topk")
        )


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available()
                    or torch.cuda.get_device_capability() != (12, 0), reason="requires an assigned SM120 GPU")
def test_fused_router_replay_live_suffix_and_ties():
    device = torch.device("cuda", torch.cuda.current_device())
    # Exact binary fractions exercise every K chunk and produce ties at the top-k boundary.
    x = torch.zeros(6, 5120, dtype=torch.bfloat16, device=device)
    x[:, ::64] = torch.arange(6, device=device)[:, None] / 4
    w = torch.zeros(384, 5120, dtype=torch.bfloat16, device=device)
    w[:, ::64] = (torch.arange(384, device=device)[:, None] % 7) / 128
    correction = torch.zeros(384, device=device)
    correction[:2] = 4.0
    assert fused_router.sm120_router_layout(x, w, correction, top_k=6)
    live = torch.tensor([6], dtype=torch.int32, device=device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        router = _prepare(session, x, w, correction, live, "router")
        router(x, num_valid_tokens=live)
        session.freeze()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits, route = router(x, num_valid_tokens=live)
        for count in (6, 0, 3, 6):
            live.fill_(count)
            x.mul_(-1)
            graph.replay()
            ref = x.float() @ w.float().T
            scores = torch.nn.functional.softplus(ref).sqrt()
            order = (scores + correction).flip(1).argsort(dim=1, descending=True, stable=True)
            ids = 383 - order[:, :6]
            weights = scores.gather(1, ids)
            weights = weights / weights.sum(1, keepdim=True) * 2.5
            selected = ref.gather(1, ids)
            ids[count:], weights[count:], selected[count:] = -1, 0, 0
            torch.testing.assert_close(logits, ref)
            torch.testing.assert_close(route.ids, ids.int())
            torch.testing.assert_close(route.weights, weights)
            torch.testing.assert_close(route.selected_logits, selected)
            assert not router.counters.count_nonzero()
