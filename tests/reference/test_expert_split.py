# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check routed expert outputs before reduction and across worker completion order."""

import json
import sys

import pytest
import torch

from qualify.expert_split import compare_split, main, plan_split


def _capture(dtype=torch.float16):
    # Two requests can use the same expert at different route positions.
    ids = torch.tensor([[2, 3, -1], [0, 2, 1], [2, 1, 0]], dtype=torch.int32)
    jobs = torch.tensor([[7, 3, 1, 0, 0, 2], [7, 3, 1, 1, 1, 2], [7, 3, 0, 1, 0, 0]])
    reference = torch.arange(72, dtype=dtype).reshape(2, 3, 3, 4)
    reference[:, 2] = torch.nan
    reference[:, 0, 2] = torch.nan
    replay = reference[tuple(jobs[:, 2:5].T)]
    return dict(
        ids=ids, valid_rows=2, experts=4, generation=7, layer=3,
        dispatched=jobs, completed=jobs.flip(0), reference=reference,
        merged=reference.clone(), worker=replay.flip(0), replay=replay, matched_input=replay.clone(),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_reordered_completions_preserve_independent_route_positions(dtype):
    data = _capture(dtype)
    report = compare_split(**data)
    assert report["jobs"] == 3 and report["words"] == 12
    assert report["other_words_changed"] == 0
    for key in ("worker_vs_replay", "merged_vs_worker", "merged_vs_replay", "merged_vs_reference"):
        assert report[key]["changed_words"] == 0
        assert report[key]["relative_l2"] == 0.0
    assert torch.isnan(data["merged"][:, 2]).all()


def test_arithmetic_differences_are_independent_of_the_transfer():
    data = _capture()
    # For this route, the matched projection changes by 1 and the input adds 2.
    data["matched_input"][0, 1] += 1
    data["worker"][2, 1] += 3
    data["merged"][1, 0, 0, 1] += 3
    data["replay"][0, 1] += 3
    report = compare_split(**data)
    expected = torch.linalg.vector_norm(data["reference"][tuple(data["dispatched"][:, 2:5].T)].double()).item()
    assert report["first_merged_difference"] == {"completion": [7, 3, 1, 0, 0, 2], "channel": 1}
    assert report["reference_l2"] == pytest.approx(expected)
    assert report["merged_vs_worker"]["changed_words"] == report["worker_vs_replay"]["changed_words"] == 0
    assert report["projection_effect"]["relative_l2"] == pytest.approx(1 / expected)
    assert report["input_effect"]["relative_l2"] == pytest.approx(2 / expected)
    assert report["merged_vs_reference"]["relative_l2"] == pytest.approx(3 / expected)
    data["merged"][1, 0, 0, 1] = -1
    report = compare_split(**data)
    assert report["merged_vs_worker"]["opposite_signs"] == 1
    assert report["merged_vs_replay"]["changed_words"] == 1
    assert report["worker_vs_replay"]["changed_words"] == 0


@pytest.mark.parametrize("location", [(0, 0, 0), (1, 0, 2), (1, 2, 1)])
def test_unassigned_parts_and_inactive_rows_are_unchanged(location):
    data = _capture()
    data["merged"][location] = -1
    report = compare_split(**data)
    assert report["other_words_changed"] == 4
    assert report["merged_vs_reference"]["changed_words"] == 0


def test_signed_zero_and_zero_reference_norm():
    data = _capture()
    for name in ("reference", "merged", "worker", "replay", "matched_input"):
        data[name].zero_()
    data["worker"][0, 1] = -0.0
    report = compare_split(**data)
    assert report["worker_vs_replay"]["changed_words"] == 1
    assert report["worker_vs_replay"]["relative_l2"] == 0.0
    assert report["merged_vs_worker"]["changed_words"] == 1
    data["worker"][0, 1] = 1
    assert compare_split(**data)["worker_vs_replay"]["relative_l2"] is None


@pytest.mark.parametrize("key", ["dispatched", "completed"])
@pytest.mark.parametrize("field,value", [(0, 6), (1, 4), (2, 2), (3, 2), (4, 3), (5, 1), (3, -1)])
def test_rejects_stale_job_inactive_route_and_foreign_expert(key, field, value):
    data = _capture()
    data[key][1, field] = value
    with pytest.raises(ValueError, match="dispatch|completion"):
        compare_split(**data)


@pytest.mark.parametrize("key", ["dispatched", "completed"])
def test_rejects_duplicate_or_missing_jobs(key):
    data = _capture()
    data[key][0] = data[key][1]
    with pytest.raises(ValueError, match="dispatch|completion"):
        compare_split(**data)
    data[key] = data[key][:0]
    with pytest.raises(ValueError):
        compare_split(**data)


@pytest.mark.parametrize("key", ["reference", "merged", "worker", "replay", "matched_input"])
def test_rejects_nonfinite_partial_results_and_mixed_precision(key):
    data = _capture()
    data[key].reshape(-1)[0] = torch.inf
    with pytest.raises(ValueError, match="nonfinite"):
        compare_split(**data)
    data[key] = data[key].float()
    with pytest.raises(ValueError, match="dtype"):
        compare_split(**data)


def test_cli_reports_drift_and_retains_failure(tmp_path, monkeypatch, capsys):
    path = tmp_path / "capture.pt"
    data = _capture()
    monkeypatch.setattr(sys, "argv", ["expert_split", str(path)])
    torch.save(data, path)
    main()
    assert json.loads(capsys.readouterr().out)["other_words_changed"] == 0
    data["merged"][1, 0, 0, 0] += 1
    torch.save(data, path)
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    assert json.loads(capsys.readouterr().out)["merged_vs_worker"]["changed_words"] == 1


@pytest.mark.parametrize("key,value", [
    ("valid_rows", 4), ("valid_rows", 0), ("valid_rows", True),
    ("experts", 0), ("generation", -1), ("layer", -1),
])
def test_invalid_capture_geometry(key, value):
    with pytest.raises(ValueError, match="invalid generation"):
        compare_split(**{**_capture(), key: value})


def test_rejects_missing_planes_and_partial_outputs():
    data = _capture()
    with pytest.raises(ValueError, match="part count"):
        compare_split(**{**data, "reference": data["reference"][:1]})
    with pytest.raises(ValueError, match="worker"):
        compare_split(**{**data, "worker": data["worker"][:, :-1]})
    with pytest.raises(ValueError, match="expected jobs"):
        compare_split(**{**data, "dispatched": data["dispatched"][:, :-1]})


def _partition():
    # Expert 2 occurs in two live rows. Expert 0 occurs once. The third row is padding.
    ids = torch.tensor([[2, 3, -1], [0, 2, 1], [2, 0, 0]], dtype=torch.int32)
    return dict(
        ids=ids, valid_rows=2, experts=4, generation=7, layer=3,
        missed=torch.tensor([0, 2]), device_parts=1,
        part_bytes=torch.tensor([[8192, 4096, 4096], [4096, 8192, 8192]]),
    )


def _partition_capture():
    inputs = _partition()
    jobs, copies = plan_split(**inputs)
    reference = torch.arange(108, dtype=torch.float16).reshape(3, 3, 3, 4)
    jobs = jobs.roll(1, 0)
    done = jobs.flip(0)
    replay = reference[tuple(jobs[:, 2:5].T)]
    return dict(
        **inputs, reference=reference, merged=reference.clone(), dispatched=jobs, completed=done,
        worker=reference[tuple(done[:, 2:5].T)], replay=replay, matched_input=replay.clone(), transfers=copies.flip(0),
    )


def test_each_miss_sends_weights_once_and_dispatches_each_live_route():
    jobs, transfers = plan_split(**_partition())
    assert jobs.tolist() == [
        [7, 3, 1, 0, 0, 2], [7, 3, 2, 0, 0, 2],
        [7, 3, 1, 1, 0, 0], [7, 3, 2, 1, 0, 0],
        [7, 3, 1, 1, 1, 2], [7, 3, 2, 1, 1, 2],
    ]
    assert transfers.tolist() == [[7, 3, 0, 0, 8192], [7, 3, 2, 0, 4096]]
    report = compare_split(**_partition_capture())
    assert report["jobs"] == 6 and report["words"] == 24
    assert report["partition"] == {
        "misses": 2, "transfers": 2, "transferred_part_bytes": 12288, "full_part_bytes": 36864,
    }
    jobs, transfers = plan_split(**{**_partition(), "device_parts": 2})
    assert jobs[:, 2:].tolist() == [[2, 0, 0, 2], [2, 1, 0, 0], [2, 1, 1, 2]]
    assert transfers[:, 2:].tolist() == [[0, 0, 8192], [0, 1, 4096], [2, 0, 4096], [2, 1, 8192]]
    assert compare_split(**_capture())["partition"] is None


def test_omitted_route_before_dispatch_needs_an_independent_miss_list():
    data = _partition_capture()
    for key in ("dispatched", "replay", "matched_input"):
        data[key] = data[key][1:]
    for key in ("completed", "worker"):
        data[key] = data[key][:-1]
    captured = {k: v for k, v in data.items() if k not in ("missed", "part_bytes", "device_parts", "transfers")}
    assert compare_split(**captured)["merged_vs_reference"]["changed_words"] == 0
    with pytest.raises(ValueError, match="dispatches must cover"):
        compare_split(**data)


@pytest.mark.parametrize("field", range(5))
def test_transfer_matches_generation_layer_expert_part_and_length(field):
    data = _partition_capture()
    data["transfers"][0, field] += 1
    with pytest.raises(ValueError, match="transfers"):
        compare_split(**data)


@pytest.mark.parametrize("field", ["missed", "part_bytes", "device_parts", "transfers"])
def test_partial_partition_metadata_is_rejected(field):
    data = _partition_capture()
    del data[field]
    with pytest.raises(ValueError):
        compare_split(**data)


@pytest.mark.parametrize("field,value", [
    ("device_parts", 0), ("device_parts", 3), ("device_parts", True),
    ("part_bytes", torch.ones((2, 3))), ("part_bytes", torch.ones((1, 3), dtype=torch.int64)),
    ("part_bytes", torch.tensor([[1, 1], [1, 1]])), ("part_bytes", torch.tensor([[1, 0, 2], [3, 4, 5]])),
    ("missed", torch.tensor([0, 0])), ("missed", torch.tensor([0, -1])),
    ("missed", torch.tensor([4, 2])), ("missed", torch.tensor([1, 2])),
    ("transfers", torch.tensor([[7, 3, 0, 0, 8192]])),
    ("transfers", torch.tensor([[7, 3, 0, 0, 8192], [7, 3, 0, 0, 8192]])),
])
def test_partition_rejects_invalid_or_incomplete_work(field, value):
    with pytest.raises(ValueError):
        compare_split(**{**_partition_capture(), field: value})


def test_only_padded_occurrences_cannot_justify_a_missing_expert():
    plan = _partition()
    plan["ids"][1, 0] = -1
    with pytest.raises(ValueError, match="live route"):
        plan_split(**plan)
