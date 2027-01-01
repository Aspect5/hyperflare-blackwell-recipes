# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stream order of the early router forecasts around attention and the expert request."""

import contextlib
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch


@dataclass
class Streams:
    """Record launches as nodes and every stream wait as edges to the launches it covers."""

    tails: dict = field(default_factory=lambda: {"main": set()})
    current: str = "main"
    nodes: list = field(default_factory=list)

    def launch(self, name, *tensors):
        self.nodes.append((name, frozenset(self.tails[self.current]), tuple(t.clone() for t in tensors)))
        self.tails[self.current] |= {name}

    def wait(self, waiter, source):
        self.tails.setdefault(waiter, set()).update(self.tails.setdefault(source, set()))

    def after(self, name):
        found, = [done for node, done, _ in self.nodes if node == name]
        return found

    def inputs(self, name):
        found, = [tensors for node, _, tensors in self.nodes if node == name]
        return found

    @contextlib.contextmanager
    def on(self, name):
        previous, self.current = self.current, name
        self.tails.setdefault(name, set())
        try:
            yield
        finally:
            self.current = previous


COEFFICIENTS, PREDICTION = 101, 202
ROWS, WIDTH, TOP_K = 8, 64, 4


@pytest.fixture
def streams(monkeypatch, tmp_path):
    log = Streams()
    log.tmp_path = tmp_path

    class Stream:
        def __init__(self, handle, device=None):
            self.cuda_stream = handle

        def wait_stream(self, other):
            log.wait(self.cuda_stream, other.cuda_stream)

        def wait_event(self, event):
            log.tails.setdefault(self.cuda_stream, set()).update(event.recorded)

    class Event:
        def record(self, stream):
            self.recorded = set(log.tails[stream.cuda_stream])

    monkeypatch.setattr(torch.cuda, "Event", Event)

    monkeypatch.setattr(torch.cuda, "ExternalStream", Stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: Stream(log.current))
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: log.on(stream.cuda_stream))
    return log


def _mixer(log, layer, part):
    def post_y_norm(x, residual, post, comb, *, pre_mix, mma_pads=None, input_addend=None):
        log.launch(f"{part}{layer}.norm", x, residual)
        mixed = residual + (x if input_addend is None else x + input_addend)[:, None]
        return mixed, mixed.sum(1), (torch.zeros(1),), None

    def start_sinkhorn(residual, trigger, *, anchors=()):
        log.wait(COEFFICIENTS, log.current)
        generator = torch.Generator().manual_seed(int(residual.abs().sum() * 64) % 2**31)
        with log.on(COEFFICIENTS):
            log.launch(f"{part}{layer}.coefficients", residual)
        rows = residual.shape[0]
        return SimpleNamespace(
            pre_out=torch.rand(rows, 4, generator=generator), post_out=torch.rand(rows, 4, generator=generator),
            comb_out=torch.rand(rows, 4, 4, generator=generator),
        )

    def finish_sinkhorn(pending, dependency):
        log.wait(log.current, COEFFICIENTS)
        return pending.post_out, pending.comb_out, pending.pre_out

    return SimpleNamespace(
        post_y_norm=post_y_norm, start_sinkhorn=start_sinkhorn, finish_sinkhorn=finish_sinkhorn,
        stream_handle=COEFFICIENTS,
    )


def _experts(log, layer, layers, monkeypatch, rows=ROWS):
    from hyperflare_recipes.components.tiered_moe import experts as module, ops

    from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeRuntime
    from tests.components.test_early_shared_slots import _prepare_layer

    def mix(residual, ffn, attention, pre, live, history, norm, estimate, index, eps):
        assert live.item() == rows and eps == 1e-6
        log.launch(f"{'next' if ffn is not None else 'same'}{index}.mix", residual,
                   *(() if ffn is None else (ffn,)), attention, pre, norm)
        estimate.copy_(residual.sum(1))

    def issue(*args, early_state, same_layer=False):
        assert args[-1] == TOP_K and args[23].item() == rows
        target = args[27]
        log.launch(f"same{target}.issue" if same_layer else f"next{target - 1}.issue", args[22])

    def demand(meta, state, count, active, ids, weights, live, local_ids, local_weights, index, *args):
        assert 0 <= live.item() <= rows
        log.launch(f"request{index}", ids, live)
        local_ids.copy_(ids)
        local_weights.copy_(weights)

    kernels = SimpleNamespace(tiered_moe_router_mix=mix, tiered_moe_direct_prefetch=issue)
    monkeypatch.setattr(ops, "_kernel_mod", lambda cache: kernels)
    monkeypatch.setattr(module, "_op_demand_and_remap", demand)
    monkeypatch.setattr(module, "_op_bind_bvt33_hits", lambda *args: log.launch(f"experts{args[10]}"))
    for name in ("_op_wait_and_bind_bvt33", "_op_early_keep", "_op_early_publish"):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: None)
    experts, _, _ = _prepare_layer(log.tmp_path, monkeypatch, layer, [], rows=rows, bvt=True)
    runtime = experts.runtime
    runtime._state_reads = [torch.zeros(1) for _ in range(28)]
    runtime._pred_reads = [torch.zeros(1) for _ in range(4)]
    runtime.pred_router_weights = runtime.router_weights
    runtime.router_biases = (None,) * layers
    runtime.shadow_state = torch.zeros(layers, 20)
    runtime.forecast_hidden = torch.empty(16, WIDTH)
    runtime.join_pending_predict = TieredMoeRuntime.join_pending_predict.__get__(runtime)
    runtime.stream_handle = experts.stream_handle = PREDICTION
    return experts


def _layers(log, monkeypatch, count, *, rows=ROWS):
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer

    result = []
    for index in range(count):
        def attend(source, metadata, selection, *, layer=index, **kwargs):
            log.launch(f"attention{layer}", source)
            return source.tanh(), (None, None), selection, {}

        layer = object.__new__(PreparedLayer)
        layer.__dict__.update(
            mode="verify", index=index, attention=SimpleNamespace(_run=attend, mode="verify"),
            attention_hc=_mixer(log, index, "attention"), ffn_hc=_mixer(log, index, "ffn"),
            attention_reduce=lambda x, **kwargs: x.clone(), mlp_reduce=lambda x, **kwargs: x,
            split_mhc=True, overlap_mhc_sublayer=True, boundary=None, engram=None, engram_side=None,
            engram_side_stage1=None, engram_side_stage2=None, has_image_mask=False, post=None,
            router_projection=lambda x: x[:, :TOP_K], router=lambda logits, **kwargs: SimpleNamespace(
                ids=torch.arange(TOP_K).repeat(rows, 1), weights=torch.ones(rows, TOP_K), selected_logits=logits),
            concurrent_shared=SimpleNamespace(
                start=lambda x, anchors=(): x * 0.25, finish=lambda pending, routed: pending),
            shared=SimpleNamespace(), experts=_experts(log, index, count, monkeypatch, rows),
            early_router=True, router_norm=torch.full((WIDTH,), index + 1.), router_eps=1e-6, prev_ffn_hc=None, attn_fused_mhc=None,
        )
        if index + 1 < count:
            layer.next_router_norm = torch.full((WIDTH,), index + 2.)
        result.append(layer)
    return result


def _run(log, monkeypatch, count=3):
    metadata = SimpleNamespace(live_counts=torch.tensor([ROWS], dtype=torch.int32), token_ids=torch.zeros(ROWS))
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(ROWS, WIDTH, generator=generator)
    incoming = (x, x[:, None].repeat(1, 4, 1), torch.rand(ROWS, 4), torch.rand(ROWS, 4, 4))
    mix = torch.rand(ROWS, 4)
    for layer in _layers(log, monkeypatch, count):
        incoming, mix, *_ = layer._run(incoming, mix, metadata, None, None)
    return incoming


def test_demand_only_widths_skip_forecast_preparation():
    from hyperflare_recipes.recipes.deepseek41.decoder import _can_forecast_routes

    cfg = SimpleNamespace(top_k=6, s_active_decode=96, max_decode_tokens=16)
    runtime = SimpleNamespace(early_state=torch.zeros(2, 16), config=cfg)
    weights = SimpleNamespace(_is_bvt33=True, runtime=runtime)
    assert _can_forecast_routes(weights, 1) and _can_forecast_routes(weights, 16)
    assert not _can_forecast_routes(weights, 17)
    runtime.skip_lookahead = lambda tokens: tokens <= 4
    assert all(not _can_forecast_routes(weights, t) for t in range(1, 5))
    assert all(_can_forecast_routes(weights, t) for t in (5, 8, 16))
    cfg.s_active_decode = 47
    assert not _can_forecast_routes(weights, 8)
    runtime.early_state = None
    assert not _can_forecast_routes(weights, 5)


def test_forecasts_do_not_delay_the_request(streams, monkeypatch):
    _run(streams, monkeypatch)
    for layer in range(3):
        same = {f"same{layer}.mix", f"same{layer}.issue"}
        # Attention and the same-layer forecast run side by side. The request needs both.
        assert not same & streams.after(f"attention{layer}")
        assert not {f"attention{layer}"} & streams.after(f"same{layer}.issue")
        assert same | {f"attention{layer}"} <= streams.after(f"request{layer}")
        assert streams.inputs(f"request{layer}")[1].item() == ROWS
        assert torch.all(streams.inputs(f"same{layer}.mix")[-1] == layer + 1)
        assert f"attention{layer}.coefficients" in streams.after(f"same{layer}.mix")
        assert f"ffn{layer}.coefficients" not in streams.after(f"request{layer}")
        if layer:
            # The history written by one mix is read by the other, and all issues share the transfer ring.
            assert f"next{layer - 1}.mix" in streams.after(f"same{layer}.mix")
            assert f"next{layer - 1}.issue" in streams.after(f"request{layer}")
        if layer < 2:
            assert torch.all(streams.inputs(f"next{layer}.mix")[-1] == layer + 2)
            assert {f"ffn{layer}.coefficients", f"same{layer}.mix"} <= streams.after(f"next{layer}.mix")
            assert f"request{layer}" in streams.after(f"next{layer}.issue")
            assert f"request{layer}" not in streams.after(f"next{layer}.mix")
            assert f"next{layer}.mix" not in streams.after(f"experts{layer}")
