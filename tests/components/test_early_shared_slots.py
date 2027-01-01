# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for early copies (``direct-one``) together with shared expert slots.

These check slot counts, option handling and the order in which a layer launches its operations.
The kernels run only on a GPU and are covered by ``test_early_shared_slots_cuda.py``.
"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import hyperflare_recipes.components.tiered_moe.experts as experts_mod
import hyperflare_recipes.components.tiered_moe.ops as ops_mod
from hyperflare_recipes.components.tiered_moe.packer import OffloadedTrellisLayer, TieredMoeConfig
from hyperflare_recipes.components.tiered_moe.runtime import EARLY_STATE_WORDS, TieredMoeAttachment, TieredMoeRuntime
from hyperflare_recipes.recipes.deepseek41.recipe import _DeepSeek41OffloadParameters

LAYERS, EXPERTS, HIDDEN, INTER, TOP_K = 3, 64, 64, 32, 4


def _config(tmp_path, *, share=True, mode="direct-one", **kwargs):
    options = dict(s_active_decode=64, s_active_prefill=128, max_decode_tokens=16)
    return TieredMoeConfig(
        LAYERS, EXPERTS, HIDDEN, INTER, TOP_K, tmp_path, predictor_mode=mode, share_expert_slots=share,
        **{**options, **kwargs},
    )


@pytest.mark.parametrize("share,mode,early", [
    (True, "direct-one", 2), (True, "none", 0), (True, "direct", 0), (False, "direct-one", 0), (False, "none", 0),
])
def test_only_sharing_with_direct_one_keeps_two_more_slots(tmp_path, share, mode, early):
    config = _config(tmp_path, share=share, mode=mode)
    assert config.early_slots == early
    # A full step fits below the early slots, so demand can never be given one of them.
    assert config.startup_slots == (128 + early, 128 + early)
    assert _config(tmp_path, share=share, mode=mode, s_active_decode=8, s_active_prefill=8).startup_slots == (
        TOP_K * 8 + early, 8 + early)


def test_early_slots_must_fit_the_staging_limit_and_reject_an_offloaded_draft_layer(tmp_path):
    assert _config(tmp_path, s_active_prefill=254).startup_slots == (256, 256)
    with pytest.raises(ValueError, match="at most 254"):
        _config(tmp_path, s_active_prefill=255)
    assert _config(tmp_path, share=False, s_active_prefill=256).startup_slots == (256, 256)
    with pytest.raises(ValueError, match="offloaded draft layer"):
        _config(tmp_path, include_mtp=True)


def test_options_combine_and_change_the_export_identity(tmp_path):
    def identity(**options):
        attachment = TieredMoeAttachment.configure(
            _DeepSeek41OffloadParameters(enabled=True, **options),
            model_tag="fixture", num_layers=LAYERS, num_experts=EXPERTS, hidden_size=HIDDEN, intermediate_size=INTER,
            top_k=TOP_K, kernel_cache=tmp_path, s_active_decode=64, s_active_prefill=128,
        )
        return attachment.config, tuple(sorted(attachment.identity_fields().items()))

    both, both_id = identity(predictor_mode="direct-one", share_expert_slots=True)
    assert both.early_slots == 2 and both.max_decode_tokens == 16
    others = [identity(predictor_mode="direct-one"), identity(predictor_mode="none", share_expert_slots=True)]
    assert all(config.early_slots == 0 for config, _ in others)
    assert len({both_id, *(fields for _, fields in others)}) == 3


class _Calls(list):
    """Records the operations a layer launches, in order."""

    def install(self, monkeypatch):
        for name in (
            "_op_demand_and_remap", "_op_fork_direct_prefetch", "_op_early_keep", "_op_wait_and_bind_p8", "_op_early_publish",
            "_op_trellis_tiled_plan", "_op_trellis_tiled_wave_prepare", "_op_add_bf16_if_active",
            "_op_start_p8_routes", "_op_finish_p8_routes",
        ):
            monkeypatch.setattr(experts_mod, name, lambda *args, _name=name, **kwargs: self.append((_name, args)))

    def names(self):
        return [name for name, _ in self]


def _prepare_layer(tmp_path, monkeypatch, layer, calls, *, share=True, mode="direct-one", rows=8):

    class Staged:
        plan = "stub_plan"

        def __call__(self, source, ids, weights, **_):
            calls.append(("experts", ()))
            return torch.zeros_like(source)

    monkeypatch.setattr(experts_mod, "PreparedRoutedExperts", lambda *a, **kw: Staged())
    config = _config(tmp_path, share=share, mode=mode)
    byte = torch.zeros((1,), dtype=torch.uint8)
    meta = OffloadedTrellisLayer(
        w13_sfb=byte, w2_sfb=byte, scale_component_packed=byte, ones=torch.ones((1,)),
        expert_rate=torch.zeros((EXPERTS,), dtype=torch.int32), sentinel=byte, zero_lut=byte, zero_rotation=byte,
        num_experts=EXPERTS, hidden_size=HIDDEN, intermediate_size=INTER, global_intermediate_size=INTER,
        top_k=TOP_K, swiglu_limit=7.0, layer=layer,
    )
    meta.bind_p8_runtime(SimpleNamespace(
        w13_expert_base_upload=torch.zeros((2 * EXPERTS,), dtype=torch.int64),
        w2_expert_base=torch.zeros((EXPERTS,), dtype=torch.int64)), {})
    early = torch.zeros((2, EARLY_STATE_WORDS), dtype=torch.int64) if config.early_slots else None
    count = torch.zeros((1,), dtype=torch.int32)
    rt = SimpleNamespace(
        stream_handle=77, k_dma=1, k_nvme=2, is_trellis_p8=True, config=config, layer_scales=(meta,) * LAYERS,
        layout=SimpleNamespace(atoms_per_expert=0, atom_bytes=0, sfb_aligned_bytes=0, i_atom=0, n64_repack=False),
        router_weights=tuple(torch.zeros((EXPERTS, HIDDEN), dtype=torch.bfloat16) for _ in range(LAYERS)),
        router_biases=(), trellis_layer_experts=(object(),) * LAYERS,
        dir_meta=torch.zeros((16,), dtype=torch.int64), _state_reads=[], _pred_reads=[], _active_reads=[],
        active_count=count, feat_scratch=torch.zeros((1,), dtype=torch.bfloat16),
        vram_slot_byte_off=torch.zeros((EXPERTS,), dtype=torch.int64),
        ram_slot_byte_off=torch.zeros((EXPERTS,), dtype=torch.int64),
        expert_rate_all=torch.zeros((LAYERS * EXPERTS,), dtype=torch.int32), rate_bytes=torch.zeros((2,), dtype=torch.int64),
        num_classes=2, device_pool=byte, trellis_unpack_scratch=byte, cache_dir=str(tmp_path / "cache"),
        prefill_wave_cap=64, **{f"prefill_{name}": count for name in (
            "cold_experts", "cold_count", "wave_slots", "wave_comp", "wave_cookies", "wave_rslots", "active_flag")},
        early_state=early, join_pending_predict=lambda pending, dep: calls.append(("join", ())),
    )
    rt.horizons_for_layer = lambda index: TieredMoeRuntime.horizons_for_layer(rt, index)
    source = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16)
    ids = torch.zeros((rows, TOP_K), dtype=torch.int32)
    weights = torch.ones((rows, TOP_K))
    experts = experts_mod.PreparedTieredRoutedExperts(
        source, rt, layer, ids, weights, torch.empty_like(source), session=None, name="experts",
    )
    return experts, (source, ids, weights), early


def _order_routes(experts):
    """What the finalizer sets when the tuned plan keeps one FP32 result per route."""
    assert experts._can_order_routes()
    experts.staged = SimpleNamespace(workspace_nbytes=4096, plan=SimpleNamespace(handle=41))
    experts._ordered_plan = True


def _run_layer(tmp_path, monkeypatch, layer, *, share=True, mode="direct-one", rows=8, ordered=False, **call):
    calls = _Calls()
    calls.install(monkeypatch)
    experts, inputs, early = _prepare_layer(tmp_path, monkeypatch, layer, calls, share=share, mode=mode, rows=rows)
    if ordered:
        _order_routes(experts)
    experts(*inputs, **call)
    return calls, early


@pytest.mark.parametrize("layer", [0, 1])
def test_a_one_row_step_keeps_its_early_copy_after_asking_for_the_next(tmp_path, monkeypatch, layer):
    calls, early = _run_layer(tmp_path, monkeypatch, layer, rows=1)
    assert calls.names() == [
        "_op_demand_and_remap", "_op_fork_direct_prefetch", "_op_early_keep", "_op_wait_and_bind_p8", "experts", "join",
        "_op_early_publish",
    ]
    args = dict(calls)
    assert args["_op_demand_and_remap"][-1] is early and args["_op_fork_direct_prefetch"][-1] is early
    # The copy shares the predictor's stream, which the join waits for before anything is published.
    assert args["_op_early_keep"][-4:-1] == (layer, EXPERTS, 77)
    assert args["_op_early_publish"][-4:-1] == (layer, EXPERTS, 0)


def test_the_last_layer_of_a_one_row_step_asks_for_nothing_and_drains(tmp_path, monkeypatch):
    calls, early = _run_layer(tmp_path, monkeypatch, LAYERS - 1, rows=1)
    assert calls.names() == [
        "_op_demand_and_remap", "_op_wait_and_bind_p8", "experts", "_op_early_keep", "_op_early_publish",
    ]
    args = dict(calls)
    assert args["_op_demand_and_remap"][-1] is early
    assert args["_op_early_keep"][-2] == 0
    assert args["_op_early_publish"][-2] == 1


@pytest.mark.parametrize("rows", [2, 3, 8, 16])
@pytest.mark.parametrize("layer", [0, 1])
def test_a_step_asks_for_the_next_expert_before_its_own_experts_run(tmp_path, monkeypatch, layer, rows):
    calls, early = _run_layer(tmp_path, monkeypatch, layer, rows=rows)
    assert calls.names() == [
        "_op_trellis_tiled_plan", "_op_fork_direct_prefetch", "experts", "_op_trellis_tiled_wave_prepare",
        "_op_early_keep", "experts", "_op_add_bf16_if_active", "join", "_op_early_publish",
    ]
    args = dict(calls)
    for name in ("_op_trellis_tiled_plan", "_op_fork_direct_prefetch", "_op_trellis_tiled_wave_prepare"):
        assert args[name][-1] is early
    # The kept copy reads bytes that may arrive during this step, so it waits for the wave's fence.
    assert args["_op_early_keep"][-5:-2] == (layer, EXPERTS, 77) and args["_op_early_keep"][-1] == 1
    assert args["_op_early_publish"][-4:-1] == (layer, EXPERTS, 0)


@pytest.mark.parametrize("rows", [2, 3, 8, 16])
@pytest.mark.parametrize("layer", [0, LAYERS - 1])
def test_a_step_adds_its_routes_once(tmp_path, monkeypatch, layer, rows):
    calls, _ = _run_layer(tmp_path, monkeypatch, layer, rows=rows, ordered=True)
    last = layer == LAYERS - 1
    assert calls.names() == [
        "_op_trellis_tiled_plan", *([] if last else ["_op_fork_direct_prefetch"]), "_op_start_p8_routes",
        "_op_trellis_tiled_wave_prepare", *(["_op_finish_p8_routes", "_op_early_keep"] if last else
                                            ["_op_early_keep", "_op_finish_p8_routes", "join"]), "_op_early_publish",
    ]
    args = dict(calls)
    plan, start, wave, finish = (args[f"_op_{name}"] for name in (
        "trellis_tiled_plan", "start_p8_routes", "trellis_tiled_wave_prepare", "finish_p8_routes"))
    # The first pass takes the plan's hits, the second the wave's misses, in the same scratch.
    assert any(a is start[1] for a in plan) and any(a is start[2] for a in plan)
    assert finish[1] is start[1] and finish[2] is start[2] and finish[7] is start[5]
    assert any(a is finish[3] for a in wave) and any(a is finish[4] for a in wave)
    assert start[5].numel() == 4096 + rows * TOP_K * HIDDEN * 4


@pytest.mark.parametrize("rows", [2, 3, 8, 16])
def test_the_last_layer_asks_for_nothing_and_drains(tmp_path, monkeypatch, rows):
    calls, _ = _run_layer(tmp_path, monkeypatch, LAYERS - 1, rows=rows)
    assert calls.names() == [
        "_op_trellis_tiled_plan", "experts", "_op_trellis_tiled_wave_prepare", "experts", "_op_add_bf16_if_active",
        "_op_early_keep", "_op_early_publish",
    ]
    assert dict(calls)["_op_early_publish"][-2] == 1


def test_prompt_steps_leave_early_copies_alone(tmp_path, monkeypatch):
    calls, early = _run_layer(tmp_path, monkeypatch, 0, rows=17)
    assert not {"_op_fork_direct_prefetch", "_op_early_keep", "_op_early_publish"} & set(calls.names())
    assert all(arg is not early for _, args in calls for arg in args)


@pytest.mark.parametrize("share,mode", [(True, "none"), (False, "direct-one"), (False, "none")])
@pytest.mark.parametrize("layer", [0, LAYERS - 1])
def test_other_modes_launch_what_they_did_before(tmp_path, monkeypatch, share, mode, layer):
    calls, early = _run_layer(tmp_path, monkeypatch, layer, share=share, mode=mode)
    assert early is None
    assert not {"_op_early_keep", "_op_early_publish"} & set(calls.names())
    if share:
        # Sharing computes the resident experts while the misses are copied, in every predictor mode.
        assert calls.names() == [
            "_op_trellis_tiled_plan", "experts", "_op_trellis_tiled_wave_prepare", "experts", "_op_add_bf16_if_active",
        ]
        return
    assert dict(calls)["_op_demand_and_remap"][-1] == 1  # direct_p8_mode is still the last argument


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("layer", [0, 1, LAYERS - 1])
def test_a_layer_compiles_when_its_handles_are_symbolic(tmp_path, monkeypatch, layer, rows):
    """Preparation compiles with every ``*handle`` attribute unbacked, so none may decide a branch or a flag."""
    launched = []

    class Kernels:
        def __getattr__(self, name):
            return lambda *args, **kwargs: launched.append((name, args))

    monkeypatch.setattr(ops_mod, "_kernel_mod", lambda _cache: Kernels())
    main = SimpleNamespace(cuda_stream=0, wait_stream=lambda _: None, record_event=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: main)
    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda *_, **__: main)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    experts, inputs, _ = _prepare_layer(tmp_path, monkeypatch, layer, [], rows=rows)
    experts.runtime._state_reads = [torch.zeros((1,), dtype=torch.int64) for _ in range(28)]
    experts.runtime._active_reads = [torch.zeros((1,), dtype=torch.int64) for _ in range(5)]
    experts.runtime._pred_reads = [torch.zeros((1,), dtype=torch.int64) for _ in range(8)]
    experts.runtime.join_pending_predict = lambda pending, dep: None
    sources = r".*\.(?:[A-Za-z0-9_]*handle|launch_order|(?:[A-Za-z0-9_]*handles|plans|quantizers)\[\d+\])$"

    def forward():
        return experts(*inputs)

    with torch.compiler.config.patch(unbacked_sources=sources):
        torch.compile(forward, backend="aot_eager", fullgraph=True, dynamic=False)()
    published = [args for name, args in launched if name == "tiered_moe_early_publish"]
    assert [args[-3:] for args in published] == [(layer, EXPERTS, int(layer == LAYERS - 1))]


def test_early_copies_refuse_a_join_outside_the_layer(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="joining the predictor inside the layer"):
        _run_layer(tmp_path, monkeypatch, 0, defer_join=True)


def test_kernels_get_the_early_record_only_when_there_is_one(monkeypatch):
    seen = []
    kernels = SimpleNamespace(
        tiered_moe_demand_and_remap=lambda *args, **kwargs: seen.append(kwargs),
        tiered_moe_early_publish=lambda *args, **kwargs: seen.append(args),
    )
    monkeypatch.setattr(ops_mod, "_kernel_mod", lambda _cache: kernels)
    tensor, record = torch.zeros((1,)), torch.zeros((2, EARLY_STATE_WORDS), dtype=torch.int64)
    state = [torch.full((1,), float(i)) for i in range(28)]
    demand = (tensor, state, tensor, [tensor] * 5, tensor, tensor, None, tensor, tensor, 1, EXPERTS, 64, -1, -1, "")
    ops_mod._op_demand_and_remap(*demand)
    ops_mod._op_demand_and_remap(*demand, early_state=record)
    assert seen[0] == {} and list(seen[1]) == ["early_state"]
    ops_mod._op_early_publish(tensor, state, record, tensor, 2, EXPERTS, 1, "")
    # state_reads leaves out dir_meta, so each index is one below the runtime's state list from there on.
    read = [int(t.item()) for i, t in enumerate(seen[2][:15]) if i != 2]
    assert read == [0, 1, 2, 3, 12, 14, 15, 16, 17, 19, 20, 21, 22, 27]
    assert seen[2][16:] == (2, EXPERTS, 1)
