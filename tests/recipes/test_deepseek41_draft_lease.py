# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek draft graph boundaries and the shared storage declaration."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation.rebuild_manifest import declare_weights, declared_views
from hyperflare_recipes.components.tiered_moe import runtime
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig, _draft_lease_limit
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder
from hyperflare_recipes.recipes.deepseek41.dspark import PreparedDraft
from hyperflare_recipes.recipes.deepseek41.weights import (
    DSparkWeights, ExpertWeights, LayerWeights, ModelWeights, resident_draft_weights,
)


def test_lending_needs_wide_decode_and_drafted_batches():
    config = PreparationConfig()
    params = replace(config.parameters, max_concurrency=16,
                     speculation=replace(config.parameters.speculation, token_capacity=8))
    config = replace(config, parameters=params)
    tiered = SimpleNamespace(enabled=True, config=SimpleNamespace(share_expert_slots=True))
    assert _draft_lease_limit(config, tiered) == 6
    for changed in (replace(params, max_concurrency=4), replace(params, speculation=None),
                    replace(params, speculation=replace(params.speculation, token_capacity=24))):
        assert _draft_lease_limit(replace(config, parameters=changed), tiered) == 0
    tiered.config.share_expert_slots = False
    assert _draft_lease_limit(config, tiered) == 0
    assert _draft_lease_limit(config, SimpleNamespace(enabled=False)) == 0


def test_static_weight_declaration_retains_every_scale_without_matrix_bytes():
    fields = ("a1_gscale", "w1_blockscale", "w1_alphas", "a2_gscale", "w2_blockscale", "w2_alphas", "nvfp4_csf")
    scales = {key: torch.tensor(value) for value, key in enumerate(fields)}
    impl = SimpleNamespace(**scales, w1_fp4=torch.tensor(8), w2_fp4=torch.tensor(9))
    experts = ExpertWeights(torch.tensor(10), None, SimpleNamespace(_impl=impl), None)
    layer = LayerWeights({}, experts, {}, None)
    draft = DSparkWeights((layer,), None, None, None, torch.tensor(11), None, None)
    weights = ModelWeights(None, None, None, None, None, (), draft, 0)
    assert list(weights.draft.expert_matrices()) == [impl.w1_fp4, impl.w2_fp4]
    stored = resident_draft_weights(weights)
    views = declared_views(declare_weights(stored, components=("draft",)))
    assert sorted(int(t) for _, _, t, _, _ in views) == [*range(7), 10, 11]
    assert weights.draft.layers[0].experts.experts._impl is impl


@dataclass
class _Metadata:
    token_ids: torch.Tensor
    live_counts: torch.Tensor


class _FirstConsumer(Exception):
    pass


@pytest.mark.parametrize("mode,rows,step", [
    ("decode", 6, 0), ("decode", 8, 1), ("decode", 16, 1), ("verify", 8, None),
    ("prefill", 8192, None), ("draft", 1, 2), ("draft", 6, 2),
])
def test_transition_precedes_first_consumer(monkeypatch, mode, rows, step):
    ids = torch.arange(rows)
    metadata = _Metadata(ids, torch.tensor([rows]))
    offload = runtime.TieredMoeRuntime.__new__(runtime.TieredMoeRuntime)
    offload.draft_lease = SimpleNamespace(max_users=6)
    offload.layout = SimpleNamespace(total_model_bytes=4096)
    offload.cache_dir = ""
    for field in ("dir_meta", "_state_reads", "draft_state", "device_pool", "vram_slot_byte_off",
                  "rate_bytes", "draft_checks"):
        setattr(offload, field, None)
    calls = []

    def transition(*args):
        calls.append(args[-4])
        args[-1].copy_(args[-2])

    def consume(token_ids, **kwargs):
        assert calls == ([] if step is None else [step])
        assert torch.equal(token_ids, ids)
        assert (token_ids.data_ptr() == ids.data_ptr()) == (step is None)
        raise _FirstConsumer

    monkeypatch.setattr(runtime, "_op_draft_lease", transition)
    if mode == "draft":
        prepared = PreparedDraft.__new__(PreparedDraft)
        prepared._lease_runtime = offload
        prepared.host_rows = None
        prepared.embedding = consume
        prepared.glue_pass2 = False
    else:
        prepared = PreparedDecoder.__new__(PreparedDecoder)
        prepared._offload_runtime = offload
        prepared.mode = mode
        prepared.weights = SimpleNamespace()
        prepared.table_requests = lambda meta: consume(meta.token_ids)
    with pytest.raises(_FirstConsumer):
        prepared(metadata)
    assert metadata.token_ids is ids
