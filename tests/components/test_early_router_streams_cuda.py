# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Forecast mixes on the prediction stream match the main stream bit for bit."""

import os

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA offload tests", allow_module_level=True)

from hyperflare_recipes.components.tiered_moe.ops import _op_fork_router_mix
from tests.components.test_early_shared_slots_cuda import kernel_cache_dir, kernel_mod  # noqa: F401


@pytest.mark.parametrize("rows", [1, 4, 16])
def test_mix_after_coefficients(kernel_cache_dir, kernel_mod, rows):
    main, coefficients, prediction = (torch.cuda.Stream() for _ in range(3))
    main.wait_stream(torch.cuda.current_stream())
    cache, layers, width = str(kernel_cache_dir), 2, 5120
    generator = torch.Generator("cuda").manual_seed(rows)
    with torch.cuda.stream(main):
        residual = torch.randn((rows, 4, width), device="cuda", generator=generator).bfloat16()
        sources = [torch.rand(shape, device="cuda", generator=generator)
                   for shape in ((rows, 4, 4), (rows, 4, 4), (rows, 4))]
        ffn, attention, pre = (torch.full_like(source, float("nan")) for source in sources)
        ballast = torch.randn((4096, 4096), device="cuda", generator=generator)
        product = torch.empty_like(ballast)
        live = torch.tensor([rows], dtype=torch.int32, device="cuda")
        norm = torch.rand(width, device="cuda", generator=generator).bfloat16()
        directory = torch.zeros(16, dtype=torch.int64, device="cuda")
        histories = [torch.zeros((layers, 20), device="cuda") for _ in range(2)]
        outputs = [[residual.new_empty((rows, width)) for _ in range(2)] for _ in range(2)]

        def mixes(run, history, results):
            # Layer 1's attention mix writes the history that the other mix reads.
            run(residual, None, attention, pre, live, history, norm, results[0], 1, 1e-6)
            run(residual, ffn, attention, pre, live, history, norm, results[1], 0, 1e-6)

        def forked(*inputs):
            _op_fork_router_mix(*inputs, coefficients.cuda_stream, prediction.cuda_stream, cache, directory)

        def step():
            coefficients.wait_stream(main)
            with torch.cuda.stream(coefficients):
                # Without the stream wait, the mixes would read NaN while the products run.
                for _ in range(4):
                    torch.mm(ballast, ballast, out=product)
                for target, source in zip((ffn, attention, pre), sources, strict=True):
                    target.copy_(source)
            mixes(forked, histories[0], outputs[0])
            main.wait_stream(prediction)

        step()
        graph = torch.cuda.CUDAGraph()
        for target in (ffn, attention, pre):
            target.fill_(float("nan"))
        with torch.cuda.graph(graph, stream=main):
            step()
        for _ in range(3):
            for source in sources:
                source.uniform_(generator=generator)
            for target in (ffn, attention, pre):
                target.fill_(float("nan"))
            histories[0].zero_()
            histories[1].zero_()
            graph.replay()
            mixes(kernel_mod.tiered_moe_router_mix, histories[1], outputs[1])
            assert torch.equal(histories[0], histories[1]) and histories[1].any()
            for got, expected in zip(*outputs, strict=True):
                assert expected.isfinite().all() and torch.equal(got, expected)


@pytest.mark.parametrize("count", [0, 1, 3, 16])
@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
def test_forecast_live_means_and_norm(kernel_mod, count, norm_dtype):
    rows, width = 16, 5120
    generator = torch.Generator("cuda").manual_seed(7)

    def random(*shape):
        return torch.rand(shape, device="cuda", generator=generator)

    residual = (random(rows, 4, width) - 0.5).bfloat16()
    attention, pre, ffn = random(rows, 4, 4), random(rows, 4), random(rows, 4, 4)
    norm = random(width).to(norm_dtype)
    live = torch.tensor([count], dtype=torch.int32, device="cuda")
    history = random(2, 20)
    saved = history.clone()
    for comb, layer in ((None, 1), (ffn, 0)):
        estimate = residual.new_empty((rows, width))
        kernel_mod.tiered_moe_router_mix(
            residual, comb, attention, pre, live, history, norm, estimate, layer, 1e-6,
        )
        if not count:
            assert torch.equal(saved, history) and not estimate.any()
            continue
        matrix, vector = attention[:count].mean(0), pre[:count].mean(0)
        assert torch.equal(saved[0], history[0])
        torch.testing.assert_close(history[1], torch.cat((matrix.flatten(), vector)))
        if comb is None:
            weights = (attention @ pre.unsqueeze(-1)).squeeze(-1)
        else:
            weights = ffn @ (matrix @ vector)
        mixed = (residual.float() * weights.unsqueeze(-1)).sum(1)
        expected = mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + 1e-6) * norm.float()
        torch.testing.assert_close(estimate[:count].float(), expected[:count], rtol=0.005, atol=1e-4)
        assert not estimate[count:].any()
