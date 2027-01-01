# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Startup tables produced by the shared offload export path."""

import argparse
from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.offload_placement import PlacementProfile, usage_profile_json
from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeAttachment, _placement_tensors
from hyperflare_recipes.parameters import TieredMoeOffloadParameters
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE as deepseek
from hyperflare_recipes.recipes.qwen38.recipe import RECIPE as qwen
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope


def _usage(path, counts):
    path.write_text(json.dumps({"format": "tiered-moe-usage-v1", "counts": counts}))
    return str(path)


def _attach(group, tmp_path, *, world_size=1, rank=0):
    return TieredMoeAttachment.configure(
        group, model_tag="fixture", num_layers=2, num_experts=4, top_k=2, hidden_size=256, intermediate_size=256,
        kernel_cache=tmp_path, external_experts=True, world_size=world_size, rank=rank,
    )


def _recording():
    # Reuse one padded buffer for two steps, with repeated routes in layer zero.
    ids = torch.tensor([[[1, 2], [1, 2], [-1, -1]], [[0, 2], [3, 1], [4, 4]]], dtype=torch.int32)
    yield ids, 2
    ids[0, :2] = torch.tensor([2, 3])
    yield ids[:, :2].long(), 2
    yield ids, 0


@pytest.mark.parametrize("recipe", [deepseek, qwen], ids=["deepseek", "qwen"])
def test_usage_export_roundtrip_and_replacement(tmp_path, recipe):
    defaults = recipe.parameters
    context = ParameterContext(
        recipe=recipe, command="export", checkpoint=recipe.checkpoints[0],
        world_size=1, root=defaults, defaults=defaults,
    )
    parser = argparse.ArgumentParser()
    defaults.add_arguments(parser, context)
    path = tmp_path / "counts.json"
    flag = "--offload-placement-profile"
    path.write_text(usage_profile_json(_recording(), num_experts=4))
    assert json.loads(path.read_text()) == {"format": "tiered-moe-usage-v1", "counts": [[0, 1, 2, 1], [2, 2, 2, 2]]}
    args = ["--enable-offload", "--offload-only", "--offload-predictor", "none", flag, str(path)]
    params = defaults.resolve(parser.parse_args(args), None, "", context)
    ctx = replace(context, root=params)
    params.validate(ctx)
    group = params.tiered_moe_offload
    assert group.reproduction_args(ctx) == args
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    entries = params.manifest_parameters(ctx)
    assert ("offload_placement_sha256", ParameterScope.TARGET_WEIGHT, digest) in entries
    values = {key: value for key, _, value in entries}
    restored = defaults.from_manifest(values).tiered_moe_offload
    assert restored == group
    attached = _attach(restored, tmp_path)
    assert attached.identity_fields()["tiered_moe_placement_sha256"] == digest
    shares, order = _placement_tensors(attached.config, attached.packer)
    assert torch.equal(shares, torch.tensor([1 / 3, 2 / 3], dtype=torch.float32))
    assert shares.is_contiguous() and shares.dtype == torch.float32
    assert order.is_contiguous() and order.dtype == torch.int32
    assert order.tolist() == [[2, 1, 3, 0], [0, 1, 2, 3]]

    _usage(path, [[1, 0, 2, 1], [6, 0, 1, 1]])
    changed = defaults.resolve(parser.parse_args(args), None, "", context).tiered_moe_offload
    assert attached.identity_fields() != TieredMoeAttachment.identity_fields_for(changed)
    with pytest.raises(ValueError, match="changed"):
        _placement_tensors(attached.config, attached.packer)
    path.unlink()
    assert defaults.from_manifest(values).tiered_moe_offload == group
    for key in ("offload_placement_profile", "offload_placement_sha256"):
        with pytest.raises(UsageError, match="manifest"):
            defaults.from_manifest({k: v for k, v in values.items() if k != key})
        with pytest.raises(UsageError, match="manifest"):
            defaults.from_manifest({**values, key: 1})
    with pytest.raises(UsageError, match=flag):
        defaults.resolve(parser.parse_args(args), None, "", context)


@pytest.mark.parametrize("alias", ["qwen3.8-flash", "deepseek-v4.1-flash"])
@pytest.mark.parametrize("world", [1, 2])
def test_unified_export_preserves_placement_identity_in_both_children(tmp_path, alias, world):
    from hyperflare_recipes.recipes import recipes, resolve
    from ignition.cli import export_option_arities, parse_args, preparation
    from ignition.cli.serve import _rewrite_export_argv
    from ignition.parameters import explicit_flags_from_args

    model = resolve(alias)
    path = _usage(tmp_path / "expert usage.json", [[0, 1, 2, 1], [2, 2, 2, 2]])
    digest = hashlib.sha256((tmp_path / "expert usage.json").read_bytes()).hexdigest()
    flag = "--offload-placement-profile"
    raw = ["export", alias, "--enable-offload", "--offload-predictor", "none", flag, path]

    def parameters(argv):
        args = parse_args(argv, recipes=recipes())
        params = preparation.resolve_parameters(model, args, None, world_size=world, command="export")
        context = ParameterContext(
            recipe=model.recipe, checkpoint=model.checkpoint, root=params, defaults=model.recipe.parameters,
            world_size=world, explicit_flags=explicit_flags_from_args(args), command="export",
        )
        params.validate(context)
        return params, context, {**export_option_arities(), **getattr(args, "_option_arities", {})}

    parent, context, arities = parameters(raw)
    assert parent.tiered_moe_offload.reproduction_args(context) == raw[2:]
    entries = parent.unified_export_entries(context, kernel_cache=tmp_path, staging_dir=tmp_path)
    assert [entry.label for entry in entries] == ["resident", "offload"]
    shared = []
    for entry in entries:
        argv = _rewrite_export_argv(
            raw, arities=arities, strip_flags=entry.strip_flags, extra_args=entry.extra_args,
            destination=tmp_path / entry.label,
        )
        child, ctx, _ = parameters(argv)
        group = child.tiered_moe_offload
        assert group.placement_sha256 == entry.parameters.tiered_moe_offload.placement_sha256 == digest
        manifest = child.manifest_parameters(ctx)
        assert ("offload_placement_sha256", ParameterScope.TARGET_WEIGHT, digest) in manifest
        # Core combination compares all parameters outside deployment scope.
        shared.append({k: (scope, v) for k, scope, v in manifest if scope != ParameterScope.DEPLOYMENT})
        assert flag in group.reproduction_args(ctx)
        restored = model.recipe.parameters.from_manifest({k: v for k, _, v in manifest}).tiered_moe_offload
        assert restored.enabled == restored.offload_only == (entry.label == "offload")
        assert restored.placement_sha256 == digest
        for rank in range(world):
            att = _attach(group, tmp_path, world_size=world, rank=rank)
            if entry.label == "resident":
                assert not att.enabled
                assert TieredMoeAttachment.identity_fields_for(group) == {}
                assert _placement_tensors(att.config, att.packer) is None
            else:
                assert att.enabled
                _, order = _placement_tensors(att.config, att.packer)
                assert order.tolist() == [[2, 1, 3, 0], [0, 1, 2, 3]]
    assert shared[0] == shared[1]


@pytest.mark.parametrize("steps,reason", [
    ([], "at least one valid"),
    ([(torch.tensor([[[0]]]), 0)], "at least one valid"),
    ([(torch.tensor([[[0]]]), -1)], "row count"),
    ([(torch.tensor([[[0]]]), True)], "row count"),
    ([(torch.tensor([[[0]]]), 2)], "row count"),
    ([(torch.tensor([[[4]]]), 1)], "out-of-range"),
    ([(torch.tensor([[[-1]]]), 1)], "out-of-range"),
    ([(torch.tensor([[[0.0]]]), 1)], "int32 or int64"),
    ([(torch.tensor([[0]]), 1)], "shaped"),
    ([(torch.empty((1, 1, 0), dtype=torch.long), 1)], "shaped"),
    ([(torch.tensor([[[0]]]), 1), (torch.tensor([[[0]], [[0]]]), 1)], "layer count"),
])
def test_invalid_recording(steps, reason):
    with pytest.raises(ValueError, match=reason):
        usage_profile_json(steps, num_experts=4)


@pytest.mark.parametrize("experts", [0, -1, True, 4.0])
def test_invalid_expert_count(experts):
    with pytest.raises(ValueError, match="num_experts"):
        usage_profile_json(_recording(), num_experts=experts)


def test_placement_requires_an_export_with_expert_extents(tmp_path):
    base = TieredMoeOffloadParameters(enabled=True, predictor_mode="none")
    context = ParameterContext(command="export")
    default = _attach(base, tmp_path)
    assert _placement_tensors(default.config, default.packer) is None
    assert all("placement" not in key for key, _, _ in base.manifest_parameters(context))
    assert "tiered_moe_placement_sha256" not in TieredMoeAttachment.identity_fields_for(base)
    profile = _usage(tmp_path / "counts.json", [[1, 0], [0, 1]])
    with pytest.raises(UsageError, match="--offload-placement-profile"):
        TieredMoeOffloadParameters(placement_profile=profile).validate(context)
    with pytest.raises(UsageError, match="ignition export only"):
        replace(base, placement_profile=profile).validate(replace(context, command="bench"))
    group = replace(base, offload_only=True, placement_profile=profile)
    with pytest.raises(ValueError, match="dimensions"):
        attached = _attach(group, tmp_path)
        _placement_tensors(attached.config, attached.packer)


def test_placement_overrides_demand_only_knapsack_without_disabling_lookahead(tmp_path):
    base = TieredMoeOffloadParameters(
        enabled=True, offload_only=True, default_predictor_model="fixture", default_multi_gpu_predictor="none",
    )
    assert base.uses_default_knapsack(world_size=2)
    group = replace(base, placement_profile=_usage(tmp_path / "counts.json", [[1, 0], [0, 1]]))
    assert not group.uses_default_knapsack(world_size=2)
    resolved = TieredMoeAttachment.resolve_parameters(group, model_tag="fixture", world_size=2)
    assert resolved.predictor_mode == "none" and resolved.predictor_weights is None
    assert group.resolved_predictor_mode(world_size=1) == "learned"
    assert replace(group, predictor_mode="direct").resolved_predictor_mode(world_size=2) == "direct"


@pytest.mark.parametrize("counts", [
    None, [], [[]], [0], [[0, 0]], [[1], [1, 2]], [[1, -1]], [[True]], [[1.5]], [["1"]],
    [[float("nan")]], [[float("inf")]], [[1], [10 ** 40]], [[10 ** 400]],
])
def test_invalid_usage_counts(tmp_path, counts):
    with pytest.raises(UsageError, match="--offload-placement-profile"):
        TieredMoeOffloadParameters(placement_profile=_usage(tmp_path / "counts.json", counts))


@pytest.mark.parametrize("payload", [
    '[]', '{}', '{"format":"tiered-moe-usage-v1","counts":[[1]],"counts":[[2]]}',
    '{"format":"tiered-moe-usage-v1","counts":[[1]],"unused":true}',
])
def test_invalid_placement_fields(tmp_path, payload):
    path = tmp_path / "profile.json"
    path.write_text(payload)
    with pytest.raises(ValueError):
        PlacementProfile.read(path)


def _ranked_profile(path, **changes):
    # Each rank holds one half of each intermediate projection.
    geometry = [[98304, 147456], [[0, 1, 0, 1], [1, 0, 1, 0]]]
    data = {
        "format": "trellismx-placement-v1",
        "rate_sha256": hashlib.sha256(json.dumps(geometry, separators=(",", ":")).encode()).hexdigest(),
        "layer_weights": [3, 1],
        "priority_order": [[1, 3, 0, 2], [3, 0, 1, 2]],
    }
    path.write_text(json.dumps({**data, **changes}))
    return str(path)


@pytest.mark.parametrize("rank", [0, 1])
def test_size_bound_placement_uses_packed_rank_layout(tmp_path, rank):
    path = _ranked_profile(tmp_path / "profile.json")
    params = TieredMoeOffloadParameters(enabled=True, offload_only=True, placement_profile=path)
    packer = _attach(params, tmp_path, world_size=2, rank=rank).packer
    with pytest.raises(ValueError, match="packed TrellisMX"):
        _placement_tensors(packer.config, packer)
    for layer, codes in enumerate(([0, 2, 0, 2], [2, 0, 2, 0])):
        words = 2 * (16 + 24) * 256
        streams = SimpleNamespace(
            experts=4, hidden=256, intermediate=256, rate_set=("k2", "k3"),
            expert_rate=torch.tensor(codes, dtype=torch.int32),
            w13_stream=torch.zeros(2 * words, dtype=torch.int32), w2_stream=torch.zeros(words, dtype=torch.int32),
            sidecar_manifest_sha256="1" * 64,
        )
        packer.attach_resident_layer(layer, SimpleNamespace(_trellismx_p8_runtime=streams))
    packer.finalize()
    shares, order = _placement_tensors(packer.config, packer)
    assert shares.tolist() == [0.75, 0.25]
    assert order.tolist() == [[1, 3, 0, 2], [3, 0, 1, 2]]
    packer.expert_rates_cpu[0] = packer.expert_rates_cpu[0].flip(0)
    with pytest.raises(ValueError, match="rate_sha256"):
        _placement_tensors(packer.config, packer)


@pytest.mark.parametrize("fields", [
    {"rate_sha256": "bad"}, {"layer_weights": [False, 1]}, {"layer_weights": [float("inf"), 1]},
    {"layer_weights": [0, 1]}, {"layer_weights": [1]}, {"layer_weights": [1e308, 1e308]},
    *({"priority_order": [[0, 1, 2], row]} for row in ([1, 1, 2], [0, 1], [0, -1, 2], [0, True, 2], [0, 1, 3])),
])
def test_invalid_size_bound_placement(tmp_path, fields):
    with pytest.raises(ValueError):
        PlacementProfile.read(_ranked_profile(tmp_path / "profile.json", **fields))


@pytest.mark.parametrize("bind_sizes", [False, True])
def test_direct_one_uses_a_standalone_safetensors_profile(tmp_path, bind_sizes):
    from hyperflare_recipes.components.expert_placement import write_offload_placement
    from hyperflare_recipes.components.tiered_moe.packer import TrellisSlabLayout
    from hyperflare_recipes.recipes.deepseek41.recipe import _DeepSeek41OffloadParameters

    path = tmp_path / "usage.safetensors"
    sizes = (12288, 24576)
    rates = torch.tensor([[0, 0, 1, 1], [1, 0, 1, 0]])
    options = {"rate_bytes": sizes, "expert_rates": rates.tolist()} if bind_sizes else {}
    write_offload_placement(path, torch.tensor([[0, 2, 0, 1], [1, 4, 2, 2]]), **options)
    group = _DeepSeek41OffloadParameters(
        enabled=True, offload_only=True, placement_profile=str(path), predictor_mode="direct-one",
        share_expert_slots=True, default_predictor_model="deepseek41",
    )
    assert not replace(group, predictor_mode="auto").uses_default_knapsack(world_size=1)
    attachment = _attach(group, tmp_path)
    assert attachment.config.predictor_weights_path is None
    assert attachment.identity_fields()["tiered_moe_placement_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    packer = attachment.packer
    packer.trellis_layout = TrellisSlabLayout(rate_bytes=sizes, max_slab_bytes=max(sizes), total_model_bytes=4 * sum(sizes))
    packer.expert_rates_cpu = list(rates)
    shares, order = _placement_tensors(attachment.config, packer)
    assert shares.tolist() == [0.25, 0.75]
    assert order.tolist() == [[1, 3, 0, 2], [1, 2, 3, 0]]
    packer.expert_rates_cpu.reverse()
    if bind_sizes:
        with pytest.raises(ValueError, match="rate_sha256"):
            _placement_tensors(attachment.config, packer)
    else:
        assert _placement_tensors(attachment.config, packer)[1].tolist() == order.tolist()


def test_reject_invalid_standalone_table(tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / "bad.safetensors"
    path.write_bytes(b"truncated")
    with pytest.raises(UsageError, match="invalid placement"):
        TieredMoeOffloadParameters(enabled=True, placement_profile=str(path))
    save_file({"knapsack.layer_weights": torch.ones(1)}, path)
    with pytest.raises(UsageError, match="standalone placement"):
        TieredMoeOffloadParameters(enabled=True, placement_profile=str(path))
    save_file({"knapsack.layer_weights": torch.ones(1), "knapsack.priority_order": torch.tensor([[0, 0]])}, path)
    with pytest.raises(UsageError, match="every expert once"):
        TieredMoeOffloadParameters(enabled=True, placement_profile=str(path))
