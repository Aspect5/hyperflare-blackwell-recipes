# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check routed expert outputs before reduction and across worker completion order."""

import json
import sys

import pytest
import torch

from qualify.expert_split import compare_split, main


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
