# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the in-place mHC post that ends a DeepSeek-V4.1 prompt layer."""

from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import mhc as mhc_component
from hyperflare_recipes.recipes.deepseek41 import decoder

HIDDEN = 32


def _reference_post(source, residual, post, comb, out, _handle):
    streams = residual.view(-1, 4, HIDDEN).float()
    mixed = torch.einsum("tij,tjh->tih", comb, streams) + post[:, :, None] * source.float()[:, None]
    out.copy_(mixed.reshape(residual.shape).to(out.dtype))


@pytest.fixture
def post(monkeypatch):
    monkeypatch.setattr(mhc_component.mhc, "post_op", _reference_post)
    prepared = object.__new__(mhc_component.PreparedMHCPost)
    prepared.output = None
    prepared.plan = SimpleNamespace(handle=0)
    return prepared


def _post_inputs(tokens=5):
    generator = torch.Generator().manual_seed(41)
    return (
        torch.randn((tokens, HIDDEN), generator=generator).bfloat16(),
        torch.randn((tokens, 4 * HIDDEN), generator=generator).bfloat16(),
        torch.randn((tokens, 4), generator=generator),
        torch.randn((tokens, 4, 4), generator=generator),
    )


def test_in_place_post_matches_separate_output_and_reuses_the_residual(post):
    source, residual, weights, comb = _post_inputs()
    before = residual.clone()
    expected = post(source, residual, weights, comb)
    assert expected is not residual and torch.equal(residual, before)

    actual = post(source, residual, weights, comb, in_place=True)
    assert actual is residual
    assert torch.equal(actual, expected)


def test_in_place_post_rejects_an_output_and_a_strided_residual(post):
    source, residual, weights, comb = _post_inputs()
    with pytest.raises(ValueError, match="takes no output"):
        post(source, residual, weights, comb, torch.empty_like(residual), in_place=True)
    strided = torch.zeros((5, 8 * HIDDEN), dtype=torch.bfloat16)[:, ::2]
    with pytest.raises(ValueError, match="contiguous"):
        post(source, strided, weights, comb, in_place=True)


def test_in_place_post_graph_allocates_nothing_and_keeps_the_write(post):
    def forward(source, residual, weights, comb):
        return post(source, residual.view(residual.shape), weights, comb, in_place=True)

    graph = make_fx(forward, tracing_mode="fake")(*_post_inputs()).graph
    graph.eliminate_dead_code()
    targets = [str(node.target) for node in graph.nodes if node.op == "call_function"]
    assert any("mhc_post_inplace" in target for target in targets)
    assert not any("empty" in target for target in targets)


@pytest.mark.parametrize(
    ("mode", "tokens", "keep", "contiguous", "expected"),
    [
        ("prefill", 128, False, True, True),
        ("prefill", 127, False, True, False),
        ("prefill", 128, True, True, False),  # a deferred draft capture still reads the old residual
        ("prefill", 128, False, False, False),
        ("decode", 128, False, True, False),
        ("verify", 128, False, True, False),
    ],
)
def test_only_an_unshared_prompt_residual_is_overwritten(mode, tokens, keep, contiguous, expected):
    calls = []
    layer = SimpleNamespace(mode=mode, post=lambda *args, **kwargs: calls.append(kwargs.get("in_place", False)))
    residual = torch.zeros((tokens, 8)) if contiguous else torch.zeros((tokens, 16))[:, ::2]
    decoder._finish_residual(layer, None, residual, None, None, keep_residual=keep)
    assert calls == [expected]
