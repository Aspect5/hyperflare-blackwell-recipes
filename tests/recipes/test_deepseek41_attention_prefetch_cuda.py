# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Replay the two hint branches with the SM120 transfer extension."""

import os

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA attention prefetch tests", allow_module_level=True)

from hyperflare_recipes.components.tiered_moe_kernel import initialize
from hyperflare_recipes.recipes.deepseek41.attention_prefetch import ProjectionPrefetch, _projection_ranges
from tests.recipes.test_deepseek41_attention_prefetch import _weights


def test_projection_hints_preserve_replayed_weights_and_outputs(tmp_path):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    kernels = initialize(tmp_path)
    groups = _projection_ranges(_weights("cuda"))
    assert all(kernels.prepare_dense_l2(group) for group in groups)
    assert not kernels.prepare_dense_l2([torch.ones(512), torch.ones(16)])
    assert not kernels.prepare_dense_l2([groups[1][0], groups[1][1].view(-1)[1:]])
    for i, t in enumerate(groups[0] + groups[1]):
        t.view(torch.uint8).fill_(i)
    main, shared = torch.cuda.Stream(), torch.cuda.Stream()
    early = ProjectionPrefetch.prepare(kernels.prefetch_dense_l2, groups[0], producer_stream=shared.cuda_stream)
    late = ProjectionPrefetch.prepare(kernels.prefetch_dense_l2, groups[1])
    x = torch.arange(32, device="cuda", dtype=torch.float32)
    down, result = torch.empty_like(x), torch.empty_like(x)

    def step():
        shared.wait_stream(main)
        with torch.cuda.stream(shared):
            torch.mul(x, 2, out=down)
        first = early.start(down)
        query = x + 1
        second = late.start(query)
        routed = query.square()
        early.finish(first, routed)
        late.finish(second, routed)
        main.wait_stream(shared)
        torch.add(routed, down, out=result)

    try:
        main.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(main):
            step()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=main):
                step()
            for _ in range(3):
                x.add_(2)
                graph.replay()
                assert torch.equal(result, (x + 1).square() + 2 * x)
            for i, t in enumerate(groups[0] + groups[1]):
                assert (t.view(torch.uint8) == i).all()
    finally:
        main.synchronize()
        early.task.close()
        late.task.close()
