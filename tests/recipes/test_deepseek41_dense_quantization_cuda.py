# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise grouped E2M3 and NVFP4 projections through compilation and CUDA graph replay."""

import os

import pytest
import torch

from hyperflare_recipes.recipes.deepseek41.attention import PreparedB4Rest6OutputProjection
from hyperflare_recipes.recipes.deepseek41.dense_quantization import B4Rest6OutputWeights, pack_e2m3, pack_nvfp4
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession


pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                               reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned GPU")


def _sparse_matrix(n, k, fp4, device):
    # One exact nonzero per row isolates incorrect group strides, codes and scale tiles.
    row = torch.arange(n, device=device)
    col = (row * 73 + 13) % k
    weight = torch.zeros((n, k), dtype=torch.float32, device=device)
    mag = torch.full_like(row, 96) if fp4 else 64 + 8 * (row % 8)
    weight[row, col] = torch.where(row % 2 == 0, mag, -mag).float()
    scales = (120 + (row[:, None] + torch.arange(k // 32, device=device)) % 3).byte()
    factors = torch.exp2(scales[row, col // 32].float() - 127)
    return weight.to(torch.float8_e4m3fn), scales, col, weight[row, col] * factors


def _activation(x):
    blocks = x.float().unflatten(-1, (-1, 32))
    peak = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    fraction, exponent = torch.frexp(peak / 448)
    scale = torch.ldexp(torch.ones_like(peak), exponent - (fraction == 0.5).int())
    return ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).flatten(-2)


@pytest.mark.parametrize("rows", [1, 6, 129])
@torch.no_grad()
def test_compiled_b4_rest6_output_replay(rows):
    device = torch.device("cuda", 0)
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121")
    generator = torch.Generator(device=device).manual_seed(183)
    a, sa, select_a, factor_a = _sparse_matrix(1024, 512, False, device)
    b, sb, select_b, factor_b = _sparse_matrix(512, 1024, True, device)
    weights = B4Rest6OutputWeights(pack_e2m3(a, sa, groups=8), pack_nvfp4(b, sb))
    select_a = select_a + 512 * (torch.arange(1024, device=device) // 128)
    x = torch.randn((rows, 8, 512), dtype=torch.bfloat16, device=device, generator=generator)
    out = torch.empty((rows, 512), dtype=x.dtype, device=device)
    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(device=device, checkpoint="deepseek41-b4-rest6",
            workload_schema="grouped-output", numerical_policy="bf16") as session:
        session.register_scratch(arena)
        projection = PreparedB4Rest6OutputProjection(
            x, weights, torch.empty_like(out), session=session, name="output",
            workspace=arena, angles=None, examples=None,
        ).functional(session=session)
        session.tune(show_progress=False)
        arena.release_preparation()

        def forward():
            out.copy_(projection(x))

        compiled = compile_forward(forward)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()
        for _ in range(3):
            x.normal_(generator=generator)
            middle = (_activation(x.flatten(1))[:, select_a] * factor_a).bfloat16()
            expected = (_activation(middle)[:, select_b] * factor_b).bfloat16()
            graph.replay()
            torch.testing.assert_close(out, expected, atol=0, rtol=0)
        graph.reset()
