# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-rank staging limits on exported tiered MoE deployments."""

import argparse
from dataclasses import replace

import pytest

from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeAttachment
from hyperflare_recipes.parameters import TieredMoeOffloadParameters
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE as deepseek
from hyperflare_recipes.recipes.qwen38.recipe import RECIPE as qwen
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope


def _attach(group, tmp_path, *, decode=128, prefill=128, rank=0):
    return TieredMoeAttachment.configure(
        group, model_tag="fixture", num_layers=2, num_experts=384, top_k=6,
        hidden_size=5120, intermediate_size=1152, kernel_cache=tmp_path,
        s_active_decode=decode, s_active_prefill=prefill, world_size=2, rank=rank,
    )


@pytest.mark.parametrize("recipe", [deepseek, qwen], ids=["deepseek", "qwen"])
@pytest.mark.parametrize("unified", [True, False])
def test_export_caps_only_offload_and_preserves_limits_per_rank(tmp_path, recipe, unified):
    defaults = recipe.parameters
    context = ParameterContext(
        recipe=recipe, command="export", checkpoint=recipe.checkpoints[0],
        world_size=2, root=defaults, defaults=defaults,
    )
    parser = argparse.ArgumentParser()
    defaults.add_arguments(parser, context)
    args = ["--enable-offload"]
    if not unified:
        args.append("--offload-only")
    flag = "--offload-staging-limit"
    args.extend(["--offload-predictor", "none", flag, "96"])
    params = defaults.resolve(parser.parse_args(args), None, "", context)
    ctx = replace(context, root=params)
    params.validate(ctx)
    group = params.tiered_moe_offload
    assert group.reproduction_args(ctx) == args
    variants = group.unified_export_variants(ctx, kernel_cache=tmp_path)
    if unified:
        resident, offload = variants
        assert flag in resident.strip_flags and resident.group.staging_limit is None
        assert flag not in offload.strip_flags and offload.group.staging_limit == 96
        assert not _attach(resident.group, tmp_path).enabled
    else:
        assert variants is None
    status = "unified resident + tiered MoE offload" if unified else "tiered MoE offload"
    assert f"{status} (none, at most 96 temporary expert slots)" in params.status_parts(ctx)
    entries = params.manifest_parameters(ctx)
    assert ("offload_staging_limit", ParameterScope.DEPLOYMENT, 96) in entries
    restored = defaults.from_manifest({k: v for k, _, v in entries}).tiered_moe_offload
    assert restored.staging_limit == 96
    for rank in (0, 1):
        att = _attach(restored, tmp_path, rank=rank)
        assert att.config.s_active_decode == att.config.s_active_prefill == 96
        assert att.config.s_active_max == 96
        assert att.config.rank == rank
        assert att.identity_fields()["tiered_moe_staging_limit"] == "96"


@pytest.mark.parametrize("limit,expected", [
    (None, (64, 128)), (256, (64, 128)), (96, (64, 96)), (48, (48, 48)), (6, (6, 6)),
])
def test_staging_limit_never_grows_a_smaller_recipe_capacity(tmp_path, limit, expected):
    group = TieredMoeOffloadParameters(enabled=True, predictor_mode="none", staging_limit=limit)
    att = _attach(group, tmp_path, decode=64)
    assert (att.config.s_active_decode, att.config.s_active_prefill) == expected
    identity = att.identity_fields()
    base = _attach(replace(group, staging_limit=None), tmp_path, decode=64)
    assert base.config.extents_dir == att.config.extents_dir
    assert "tiered_moe_staging_limit" not in base.identity_fields()
    assert (base.identity_fields() == identity) == (limit is None)


@pytest.mark.parametrize("limit", [64, 72, 96, 128])
def test_limit_matches_a_recipe_with_that_capacity(tmp_path, limit):
    group = TieredMoeOffloadParameters(enabled=True, predictor_mode="none", staging_limit=limit)
    capped = _attach(group, tmp_path).config
    sized = _attach(replace(group, staging_limit=None), tmp_path, decode=limit, prefill=limit).config
    assert replace(capped, staging_limit=None) == sized
    assert (capped.prefill_wave_cap, capped.min_bypass) == (sized.prefill_wave_cap, sized.min_bypass) == (
        limit // 2, limit)


@pytest.mark.parametrize("limit", [0, 1, 257, True])
def test_invalid_staging_limit_is_rejected(limit):
    with pytest.raises(UsageError, match="--offload-staging-limit"):
        TieredMoeOffloadParameters(enabled=True, staging_limit=limit).validate(ParameterContext())


def test_staging_limit_requires_offload_and_room_for_one_route(tmp_path):
    group = TieredMoeOffloadParameters(staging_limit=5)
    with pytest.raises(UsageError, match="requires --enable-offload"):
        group.validate(ParameterContext())
    with pytest.raises(ValueError, match="from 6 to 256"):
        _attach(replace(group, enabled=True), tmp_path)
    assert not list(tmp_path.iterdir())
