# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Projection ranges and stream dependencies in a single-rank BVT verification pass."""

from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import side_streams
from hyperflare_recipes.recipes.deepseek41 import attention_prefetch as prefetch
from tests.recipes.test_deepseek41_early_router_order import ROWS, WIDTH, _layers, streams
from tests.recipes.test_deepseek41_lookahead_join import _run


def _weights(device="meta"):
    def matrix(m, k, groups=1):
        values = torch.empty((groups, m, k), dtype=torch.float8_e4m3fn, device=device)
        scales = torch.empty((groups, m // 128, k // 128, 32, 4, 4), dtype=torch.uint8, device=device)
        return SimpleNamespace(
            values=values.permute(1, 2, 0), scale_mma=scales.permute(3, 4, 1, 5, 2, 0), scale_rows=None,
        )

    return {
        "qkv_a": SimpleNamespace(weight=matrix(1792, 5120)),
        "q_b": SimpleNamespace(weight=matrix(32768, 1280)),
        "output": SimpleNamespace(wo_a=matrix(1024, 4096, 8), wo_b=matrix(5120, 8192)),
    }


def test_mxfp8_prefetch_reuses_both_output_projections_and_all_their_scales():
    from hyperflare_recipes.recipes.deepseek41.prepared_weights import _build_mxfp8_linear, _build_wo_projection

    source = _weights(device="cpu")
    matrices = (source["qkv_a"].weight, source["q_b"].weight, source["output"].wo_a, source["output"].wo_b)
    names = ("qkv_a.weight", "q_b.weight", "output.wo_a", "output.wo_b")
    views = {f"{name}.{key}": getattr(mat, key) for name, mat in zip(names, matrices, strict=True)
             for key in ("values", "scale_mma")}
    attention = {
        "qkv_a": _build_mxfp8_linear(views, "qkv_a"),
        "q_b": _build_mxfp8_linear(views, "q_b"),
        "output": _build_wo_projection(views, "output"),
    }
    early, late = prefetch._projection_ranges(attention)
    expected = tuple(t for mat in matrices for t in (mat.values, mat.scale_mma))
    assert [t.data_ptr() for t in early + late] == [t.data_ptr() for t in expected]
    assert all(t.is_contiguous() for t in early + late)
    assert sum(t.nbytes for t in early) == 87_318_528
    assert sum(t.nbytes for t in late) == 43_253_760
    assert sum(t.nbytes for t in early + late) * 39 == 5_092_319_232


@pytest.mark.parametrize("invalid", ["no-b", "scales", "strided", "misaligned", "shape", "dtype"])
def test_skip_unsupported_backing(invalid):
    attention = _weights()
    a, b = attention["output"].wo_a, attention["output"].wo_b
    if invalid == "no-b":
        del attention["output"].wo_b
    if invalid == "scales":
        a.scale_mma = None
    if invalid == "strided":
        b.values = torch.empty(2 * b.values.numel(), device="meta", dtype=b.values.dtype)[::2]
    if invalid == "misaligned":
        a.scale_mma = torch.empty(a.scale_mma.numel() + 1, device="meta", dtype=torch.uint8)[1:]
    if invalid == "shape":
        a.values = a.values[:-1]
    if invalid == "dtype":
        b.values = b.values.view(torch.uint8)
    assert prefetch._projection_ranges(attention) is None


def test_every_prefetch_tile_stays_in_its_weight_allocation(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    include = Path(prefetch.__file__).resolve().parents[2] / "components/tiered_moe_kernel/csrc"
    source = tmp_path / "tiles.cpp"
    source.write_text(r"""
#include "dense_l2.cuh"
#include <cassert>
#include <vector>
using namespace tiered_moe::dense_l2;
int main() {
    unsigned sizes[]{9175040, 286720, 41943040, 1310720, 33554432, 1048576, 41943040, 1310720};
    unsigned phase[]{0, 17, 34, 86, 109, 132, 0, 74};
    for (unsigned n : {1u, 60u, blocks}) {
        for (unsigned k = 0; k < 8; ++k) {
            std::vector<unsigned> visits((sizes[k] + tile_bytes - 1) / tile_bytes);
            unsigned covered = 0;
            for (unsigned b = 0; b < n; ++b) {
                visit(sizes[k], phase[k], b, n, [&](unsigned offset, unsigned length) {
                    assert(offset % tile_bytes == 0 && length % 16 == 0);
                    assert(length && length <= tile_bytes && offset + length <= sizes[k]);
                    ++visits[offset / tile_bytes];
                    covered += length;
                });
            }
            for (auto times : visits) assert(times == 1);
            assert(covered == sizes[k]);
        }
    }
}
""")
    executable = tmp_path / "tiles"
    subprocess.run([compiler, "-std=c++17", "-I", include, source, "-o", executable], check=True)
    subprocess.run([executable], check=True)


def _streams_and_weights(log, monkeypatch, layers, *, concurrent_query=False):
    shared_stream = 301
    query_stream = 302
    handles = {"ds41-next-projections": 303, "ds41-output-b": 304}
    monkeypatch.setattr(side_streams, "side_stream",
                        lambda device, purpose, **kw: SimpleNamespace(cuda_stream=handles[purpose]))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    weights = [SimpleNamespace(attention=_weights("cpu")) for _ in layers]
    names = {}
    for i, layer in enumerate(layers):
        def start(x, anchors=(), index=i):
            assert len(anchors) == 2
            log.wait(shared_stream, log.current)
            with log.on(shared_stream):
                log.launch(f"shared{index}", anchors[-1])
            return SimpleNamespace(outputs=[None, None, x * 0.25])

        def finish(pending, routed, index=i):
            log.launch(f"routed{index}")
            log.wait(log.current, shared_stream)
            return pending.outputs[2]

        def attention(source, metadata, selection, *, after_q_b=None, index=i, **kwargs):
            if concurrent_query:
                log.wait(query_stream, log.current)
                with log.on(query_stream):
                    log.launch(f"query{index}")
            else:
                log.launch(f"query{index}")
            if after_q_b is not None:
                after_q_b(source)
            log.launch(f"projection{index}")
            return source.tanh(), (None, None), selection, {}

        layer.tokens = layer.experts.tokens
        layer.boundary = layer.pipelined_attn = layer.persistent_decode = None
        layer.pipelined_ffn = False
        layer.attention = SimpleNamespace(
            _run=attention, mode="verify",
            concurrent_query=SimpleNamespace(stream_handle=query_stream) if concurrent_query else None,
        )
        layer.concurrent_shared = SimpleNamespace(
            stream_handle=shared_stream, schedule="overlap_immediate", start=start, finish=finish, defer_launch=True,
        )
        if i:
            early, late = prefetch._projection_ranges(weights[i].attention)
            names[early[0].data_ptr()] = f"input-query-a{i}"
            names[late[0].data_ptr()] = f"b{i}"

    runtime = layers[0].experts.runtime
    runtime.device = torch.device("cuda:0")
    runtime.is_bvt33 = True
    kernels = SimpleNamespace(
        prepare_dense_l2=lambda group: len(group) in (2, 6),
        prefetch_dense_l2=lambda group: log.launch(names[group[0].data_ptr()]),
    )
    monkeypatch.setattr(prefetch, "initialize", lambda cache: kernels)
    return weights, runtime, kernels


@pytest.mark.parametrize("concurrent_query", [False, True])
def test_prefetch_joins_at_routed_output_and_keeps_forecast_parallel(streams, monkeypatch, concurrent_query):
    layers = _layers(streams, monkeypatch, 3)
    weights, runtime, _ = _streams_and_weights(streams, monkeypatch, layers, concurrent_query=concurrent_query)
    plans = prefetch.prepare_attention_prefetch(layers, weights, runtime, mode="verify")
    assert len(plans) == 3 and plans[0] is None
    assert all(not layer.concurrent_shared.defer_launch for layer in layers)
    try:
        result = _run(layers, runtime, projection_prefetch=plans, hidden=WIDTH, tokens=ROWS)
        assert torch.isfinite(result).all()
        for i in range(3):
            assert f"request{i}" in streams.after(f"shared{i}")
            assert f"experts{i}" not in streams.after(f"shared{i}")
            assert f"shared{i}" not in streams.after(f"experts{i}")
            assert f"same{i}.issue" not in streams.after(f"projection{i}")
            if i:
                early, late = f"input-query-a{i}", f"b{i}"
                assert f"shared{i - 1}" in streams.after(early)
                assert f"experts{i - 1}" not in streams.after(early)
                assert f"query{i}" in streams.after(late)
                assert not {early, late} & streams.after(f"projection{i}")
                assert not {early, late} & streams.after(f"experts{i}")
                assert {early, late} <= streams.after(f"routed{i}")
                assert plans[i][0].task.handle not in side_streams._EVENTS
                assert plans[i][1].task.handle not in side_streams._EVENTS
        assert len([name for name, *_ in streams.nodes if name.startswith(("input-query-a", "b"))]) == 4
    finally:
        for pair in plans[1:]:
            for hint in pair:
                hint.task.close()


def test_two_row_demand_only_decode_still_warms_both_outputs(streams, monkeypatch):
    layers = _layers(streams, monkeypatch, 3, rows=2)
    weights, runtime, _ = _streams_and_weights(streams, monkeypatch, layers)
    for layer in layers:
        layer.early_router = layer.split_mhc = False
        layer.has_valid_tokens = True
        layer.attention_hc = layer.ffn_hc = lambda x, residual, post, comb, **kwargs: (residual, post, comb, x)
        rt = layer.experts.runtime
        rt.config = replace(rt.config, predictor_mode="none")
        rt.early_state = None
    plans = prefetch.prepare_attention_prefetch(layers, weights, runtime, mode="decode")
    assert len(plans) == len(layers)
    try:
        result = _run(layers, runtime, projection_prefetch=plans, hidden=WIDTH, tokens=2, live_tokens=1)
        assert torch.isfinite(result).all()
        assert not any(name.endswith((".mix", ".issue")) for name, *_ in streams.nodes)
        for i in range(3):
            assert f"request{i}" in streams.after(f"shared{i}")
            assert streams.inputs(f"request{i}")[1].item() == 1
            if i:
                assert f"shared{i - 1}" in streams.after(f"input-query-a{i}")
                assert f"query{i}" in streams.after(f"b{i}")
                assert {f"input-query-a{i}", f"b{i}"} <= streams.after(f"routed{i}")
    finally:
        for pair in plans[1:]:
            for hint in pair:
                hint.task.close()


@pytest.mark.parametrize("case", ["draft", "prefill", "hardware", "tiled", "wide", "host", "no-overlap", "non-bvt"])
def test_ineligible_pass_preserves_shared_schedule(streams, monkeypatch, case):
    layers = _layers(streams, monkeypatch, 3)
    weights, runtime, kernels = _streams_and_weights(streams, monkeypatch, layers)
    if case == "hardware":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 1))
    if case == "tiled":
        layers[1].experts.is_tiled_prefill = True
    if case == "wide":
        layers[2].tokens = 17
    if case == "host":
        kernels.prepare_dense_l2 = lambda group: len(group) == 6
    if case == "no-overlap":
        layers[1].concurrent_shared = None
    if case == "non-bvt":
        runtime.is_bvt33 = False
    mode = case if case in ("draft", "prefill") else "decode"
    assert not prefetch.prepare_attention_prefetch(layers, weights, runtime, mode=mode)
    assert all(layer.concurrent_shared is None or layer.concurrent_shared.defer_launch for layer in layers)


def test_compiled_handoff_retires_the_early_and_late_tasks(streams, monkeypatch):
    """Both launch and join markers must survive functionalization with symbolic stream handles."""
    monkeypatch.setattr(side_streams, "side_stream",
                        lambda device, purpose, **kw: SimpleNamespace(cuda_stream=301 if "next" in purpose else 302))
    issued = []

    def issue(weights):
        issued.append(len(weights))

    early = prefetch.ProjectionPrefetch.prepare(issue, tuple(torch.ones(16) for _ in range(6)))
    late = prefetch.ProjectionPrefetch.prepare(issue, tuple(torch.ones(16) for _ in range(2)))

    def step(x):
        handoff = [None]
        shared = x * 0.25
        handoff[0] = early.start(shared)
        query = (shared + x).tanh()
        output_token = late.start(query)
        routed = query.square()
        early.finish(handoff[0], routed)
        late.finish(output_token, routed)
        return routed + shared

    try:
        inputs = torch.arange(32, dtype=torch.float32)
        expected = step(inputs)
        with torch.compiler.config.patch(unbacked_sources=r".*\.(?:handle|stream_handle)$"):
            compiled = torch.compile(step, backend="aot_eager", fullgraph=True, dynamic=False)
            for _ in range(2):
                assert torch.equal(compiled(inputs), expected)
        assert issued == [6, 2] * 3
    finally:
        early.task.close()
        late.task.close()
