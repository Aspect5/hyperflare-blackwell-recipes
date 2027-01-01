# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""The lookahead of an offloaded layer is joined right before the next layer's demand, and never later."""

from __future__ import annotations

from types import MethodType, SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.deepseek41 import decoder

TOKENS, HIDDEN = 2, 8


class _Runtime:
    def __init__(self, calls, mode):
        self.calls = calls
        self.config = SimpleNamespace(predictor_mode=mode)

    def join_pending_predict(self, pending, dep):
        assert isinstance(dep, torch.Tensor)
        self.calls.append(("join", pending[0]))


class _Experts:
    """Experts that start a lookahead on every layer that has a later one to predict."""

    _supports_defer_join = True
    is_tiled_prefill = False

    def __init__(self, calls, runtime, index, predicts):
        self.calls, self.runtime, self.index, self.predicts = calls, runtime, index, predicts

    def __call__(self, source, ids, weights, *, defer_join=False, **kwargs):
        self.calls.append(("demand", self.index))
        out = source * 0.5
        if not defer_join:
            if self.predicts:
                self.calls.append(("join", self.index))
            return out
        return out, ((self.index, ids, weights, None) if self.predicts else None)


def _layer(calls, runtime, index, *, predicts=True, **overrides):
    layer = decoder.PreparedLayer.__new__(decoder.PreparedLayer)
    layer.__dict__.update(
        boundary=None, steering=None, row_shard_attn=False, pipelined_attn=None, pipelined_attn_hc=False,
        pipelined_ffn=False, defer_mlp_b=False, half_tokens=1, has_valid_tokens=False, has_image_mask=False,
        hot_map=None, engram=None, concurrent_shared=None, split_mhc=False, tokens=TOKENS,
        full_pad_tokens=TOKENS, dynamic_live_rows=False, engram_low_prio_mode=None, defer_mlp_reduce=False,
    )
    rows = torch.zeros((TOKENS, 4))
    comb = torch.zeros((TOKENS, 4, 4))

    def attention(normalized, metadata, selection, **kwargs):
        calls.append(("attention", index))
        return normalized, None, selection

    def router(logits, **kwargs):
        calls.append(("route", index))
        return SimpleNamespace(
            ids=torch.zeros((TOKENS, 2), dtype=torch.int32), weights=torch.ones((TOKENS, 2)), selected_logits=None
        )

    layer.attention = attention
    layer.attention_hc = lambda inc, res, post, comb_in, *, pre_mix, pre_out: (res, rows, comb, inc)
    layer.ffn_hc = lambda att, res, post, comb_in, *, pre_mix, pre_out: (res, rows, comb, att)
    layer.attention_reduce = layer.mlp_reduce = lambda x, **kwargs: x
    layer.router_projection = lambda x: torch.zeros((TOKENS, 8))
    layer.router = router
    layer.experts = _Experts(calls, runtime, index, predicts)
    layer.shared = lambda x: x * 0.25
    layer.post = None
    layer.__dict__.update(overrides)
    return layer


def _run(layers, runtime, *, projection_prefetch=(), hidden=HIDDEN, tokens=TOKENS, live_tokens=None):
    """Run the real decoder loop over ``layers`` and return its residual."""
    state = torch.ones((tokens, hidden), dtype=torch.bfloat16)
    incoming = (state, state.clone(), torch.zeros((tokens, 4)), torch.zeros((tokens, 4, 4)))
    results = []
    stand_in = SimpleNamespace(
        weights=SimpleNamespace(config=SimpleNamespace(decoder_start=None)),
        table_requests=SimpleNamespace(commit=lambda *args: None),
        layers=layers, mode="prefill", aux_layers=(), engram_consumers={}, engram_overlaps={},
        _projection_prefetch=projection_prefetch,
        ffn_engram_overlaps={}, engram_projects={}, index_capture_layers=(), mma_pad_layouts=(), _mma_pads=None,
        encoder_only=True, encoder_boundary=lambda out, *args: results.append(out[0]),
        allocate_staging=lambda device: None, window_metadata=lambda metadata: None, host_rows=None, vision=None,
        glue_pass2=False, row_shard_attention=False, row_shard_roce_attn=False, row_shard_dma=False,
        row_shard_roce=False, dfly2_indices=False, _offload_runtime=runtime,
        _embed_incoming=lambda *args, **kwargs: (incoming, torch.zeros((tokens, 4)), None),
    )
    stand_in._steering_scale_views = MethodType(decoder.PreparedDecoder._steering_scale_views, stand_in)
    live = tokens if live_tokens is None else live_tokens
    metadata = SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int64), lengths=torch.tensor([live]),
        live_counts=torch.tensor([live], dtype=torch.int32), steering_scale=None,
    )
    decoder.PreparedDecoder.__call__(stand_in, metadata, prepublished_raw_history=torch.zeros(1))
    return results[0]


def test_join_moves_from_after_the_experts_to_before_the_next_demand():
    calls = []
    runtime = _Runtime(calls, "learned")
    _run([_layer(calls, runtime, 0), _layer(calls, runtime, 1), _layer(calls, runtime, 2, predicts=False)], runtime)
    assert calls == [
        ("attention", 0), ("route", 0), ("demand", 0),
        ("attention", 1), ("route", 1), ("join", 0), ("demand", 1),
        ("attention", 2), ("route", 2), ("join", 1), ("demand", 2),
    ]  # fmt: skip


def test_lookahead_of_the_last_layer_is_joined_before_the_step_ends():
    calls = []
    runtime = _Runtime(calls, "learned")
    _run([_layer(calls, runtime, 0)], runtime)
    assert calls[-2:] == [("demand", 0), ("join", 0)]


def test_layer_that_keeps_its_own_join_first_finishes_the_previous_lookahead():
    calls = []
    runtime = _Runtime(calls, "learned")
    middle = _layer(calls, runtime, 1)
    middle.experts._supports_defer_join = False
    _run([_layer(calls, runtime, 0), middle, _layer(calls, runtime, 2)], runtime)
    assert calls == [
        ("attention", 0), ("route", 0), ("demand", 0), ("join", 0),
        ("attention", 1), ("route", 1), ("demand", 1), ("join", 1),
        ("attention", 2), ("route", 2), ("demand", 2), ("join", 2),
    ]  # fmt: skip


def test_later_join_keeps_the_output_bits():
    outputs = []
    for defers in (True, False):
        calls = []
        runtime = _Runtime(calls, "learned")
        layers = [_layer(calls, runtime, index) for index in range(3)]
        for layer in layers:
            layer.experts._supports_defer_join = defers
        outputs.append(_run(layers, runtime))
    assert torch.equal(outputs[0].view(torch.uint16), outputs[1].view(torch.uint16))


@pytest.mark.parametrize(
    "change",
    (
        {"persistent_decode": object()}, {"pipelined_ffn": True}, {"row_shard_dma": True}, {"row_shard_roce": True},
        {"experts": SimpleNamespace()}, {"experts": None}, "tiled_prefill", "no_predictor",
    ),
)  # fmt: skip
def test_only_plain_layers_with_a_lookahead_defer(change):
    runtime = _Runtime([], "none" if change == "no_predictor" else "learned")
    layer = _layer([], runtime, 0)
    if change == "tiled_prefill":
        layer.experts.is_tiled_prefill = True
    elif change != "no_predictor":
        layer.__dict__.update(change)
    assert not layer.defers_lookahead_join
    assert _layer([], _Runtime([], "direct"), 0).defers_lookahead_join


def test_without_a_predictor_the_experts_are_called_as_before():
    calls = []
    runtime = _Runtime(calls, "none")
    _run([_layer(calls, runtime, 0, predicts=False), _layer(calls, runtime, 1, predicts=False)], runtime)
    assert not [name for name, _ in calls if name == "join"]
