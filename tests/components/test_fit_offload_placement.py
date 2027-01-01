# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fit startup tables without reading any expert weights."""

import hashlib
from itertools import product
import json
import struct

import numpy as np
import pytest

from hyperflare_recipes.components.offload_placement import PlacementProfile, rate_digest
from scripts.fit_offload_placement import fit, read_extents, select_experts, startup


SIZES = [4096, 8192]
RATES = [[0, 1, 0], [1, 1, 0]]


def write_profile(path, **updates):
    data = {
        "format": "trellismx-placement-v1",
        "rate_sha256": rate_digest(SIZES, RATES),
        "layer_weights": [1, 2],
        "priority_order": [[2, 0, 1], [1, 0, 2]],
    }
    path.write_text(json.dumps({**data, **updates}))
    return path


def test_profile_matches_packed_rates(tmp_path):
    profile = PlacementProfile.read(write_profile(tmp_path / "profile.json"))
    expected = np.array([1 / 3, 2 / 3], dtype=np.float32)
    np.testing.assert_array_equal(profile.layer_weights, expected)
    assert profile.priority_order == ((2, 0, 1), (1, 0, 2))
    profile.check_rates(SIZES, RATES)
    shards = [size // 2 for size in SIZES]
    profile.check_rates(shards, RATES, world_size=2)
    with pytest.raises(ValueError, match="rate_sha256"):
        profile.check_rates(SIZES, RATES, world_size=2)
    with pytest.raises(ValueError, match="rate_sha256"):
        profile.check_rates(shards, RATES[::-1], world_size=2)
    with pytest.raises(ValueError, match="dimensions"):
        profile.check_rates(SIZES, RATES[:1])
    with pytest.raises(ValueError, match="rate_sha256"):
        profile.check_rates(SIZES[::-1], RATES)
    with pytest.raises(ValueError, match="rate_sha256"):
        profile.check_rates(SIZES, [[1, 0, 0], [1, 1, 0]])


@pytest.mark.parametrize("invalid", [
    {"layer_weights": w} for w in ([1], [0, 1], [-1, 2], [1e-50, 1], [True, 1], [float("nan"), 2], [1, float("inf")])
] + [
    {"priority_order": [[0, 1, 2], row]}
    for row in ([1, 1, 2], [2, 1], [-1, 0, 1], [1, 2, 3], [0, True, 2], [1.0, 0, 2])
] + [{"rate_sha256": "abc"}])
def test_invalid_placement(tmp_path, invalid):
    with pytest.raises(ValueError):
        PlacementProfile.read(write_profile(tmp_path / "profile.json", **invalid))


def test_static_placement_optimum():
    sizes = np.asarray(SIZES)[RATES]
    counts = np.array([[2, 5, 3], [12, 5, 1]])
    benefits = sizes * counts
    masks = np.array(list(product([False, True], repeat=sizes.size))).reshape(-1, *sizes.shape)
    bytes_needed = (sizes * masks).sum(axis=(1, 2))
    for budget in range(4096, int(sizes.sum()), 4096):
        optimum = (benefits * masks[bytes_needed <= budget]).sum(axis=(1, 2)).max()
        mask = select_experts(sizes, counts, budget)
        assert sizes[mask].sum() <= budget
        assert benefits[mask].sum() == optimum


@pytest.mark.parametrize("world", [1, 2])
def test_disjoint_placement_fit(tmp_path, world):
    sizes = np.asarray(SIZES)[RATES]
    sidecar = hashlib.sha256(sizes.tobytes()).hexdigest()
    manifest = {
        "format": "trellismx_p8_rate_grouped", "world_size": world, "rate_bytes": SIZES,
        "num_layers": 2, "num_experts": 3, "total_model_bytes": int(sizes.sum()),
        "sidecar_manifest_sha256": sidecar,
    }
    (tmp_path / "extents_manifest.json").write_text(json.dumps(manifest))
    offset = 0
    with (tmp_path / "directory.bin").open("wb") as directory:
        for size in sizes.flat:
            directory.write(struct.pack("<IIQQ", 0, 0, offset, size))
            offset += size

    def stats(name, prompt, counts):
        path = tmp_path / name
        path.write_text(json.dumps({
            "sidecar_manifest_sha256": sidecar,
            "prompt_sha256": [hashlib.sha256(prompt).hexdigest()],
            "tokens": 20,
            "counts": counts,
        }))
        return path

    train = stats("train", b"train", [[2, 5, 3], [12, 5, 1]])
    heldout = stats("heldout", b"test", [[2, 3, 1], [4, 2, 1]])
    first = tmp_path / "first.json"
    report = fit(tmp_path, train, heldout, 6 * 4096, 1, first)
    assert report["fit_static"]["heldout_miss_bytes"] == (2 + 1 + 2 * 2 + 1) * 4096
    assert report["baseline_static"]["heldout_miss_bytes"] == (3 * 2 + 2 * 2 + 1) * 4096
    assert report["fit_static"]["training_miss_bytes"] == report["static_training_min_miss_bytes"]
    profile = PlacementProfile.read(first)
    profile.check_rates(SIZES, RATES, world_size=world)
    profile.check_rates([world * size for size in SIZES], RATES)
    shares = tmp_path / "shares.json"
    result = fit(tmp_path, train, heldout, 6 * 4096, 1, shares, shares_only=True)
    assert result["fit_static"] == report["shares_static"]
    assert PlacementProfile.read(shares).layer_weights == PlacementProfile.read(first).layer_weights
    assert PlacementProfile.read(shares).priority_order == ((0, 1, 2), (0, 1, 2))
    changed = stats("other", b"test", [[0, 0, 0], [0, 0, 7]])
    second = tmp_path / "second.json"
    other = fit(tmp_path, train, changed, 6 * 4096, 1, second)
    assert report["fit_static"]["heldout_miss_bytes"] != other["fit_static"]["heldout_miss_bytes"]
    assert first.read_bytes() == second.read_bytes()
    overlap = stats("overlap", b"train", [[1, 2, 3], [4, 5, 6]])
    with pytest.raises(ValueError, match="prompt overlap"):
        fit(tmp_path, train, overlap, 6 * 4096, 1, tmp_path / "overlap.json")
    bad = stats("bad", b"distinct", [[1, 2, 3], [4, True, 6]])
    with pytest.raises(ValueError, match="nonnegative integer"):
        fit(tmp_path, bad, heldout, 6 * 4096, 1, tmp_path / "bad.json")
    manifest["sidecar_manifest_sha256"] = hashlib.sha256(b"other").hexdigest()
    (tmp_path / "extents_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="same sidecar"):
        fit(tmp_path, train, heldout, 6 * 4096, 1, tmp_path / "mismatch.json")


def test_e4m3_canonical_seven_size_profile(tmp_path):
    """Two equal 1152-wide atoms make one TP1 expert. Class IDs follow the manifest order."""
    from types import SimpleNamespace

    import torch

    from hyperflare_recipes.components.tiered_moe.packer import (
        Bvt33SlabLayout, TieredMoeConfig, bvt33_rate_w1_w2_bytes,
    )
    from hyperflare_recipes.components.tiered_moe.runtime import _placement_tensors

    classes = ((1, 1), (1, 3), (3, 3), (3, 5), (5, 5), (5, 6), (6, 6))
    parts = [bvt33_rate_w1_w2_bytes(5120, 1152, *rates, gated=True) for rates in classes]
    w1, w2 = zip(*parts, strict=True)
    atoms = tuple(sum(pair) for pair in parts)
    sizes = tuple(n * 2 for n in atoms)
    rates = [list(range(7)), list(reversed(range(7)))]
    sidecar = "1" * 64
    manifest = {
        "format": "canonical_bvt33_v1", "atoms_per_expert": 2, "world_size": 1,
        "num_layers": 2, "num_experts": 7, "total_model_bytes": 2 * sum(sizes),
        "sidecar_manifest_sha256": sidecar, "rate_bytes": sizes,
    }
    (tmp_path / "extents_manifest.json").write_text(json.dumps(manifest))
    offset = 0
    with (tmp_path / "directory.bin").open("wb") as directory:
        for row in rates:
            for cls in row:
                for atom in range(2):
                    directory.write(struct.pack("<IIQQ", atom, 0, offset, atoms[cls]))
                offset += atoms[cls]
    counts = [[10, 9, 8, 7, 6, 5, 4], [1, 1, 1, 1, 1, 1, 25]]
    for name in ("train", "heldout"):
        (tmp_path / name).write_text(json.dumps({
            "sidecar_manifest_sha256": sidecar, "tokens": 32, "counts": counts,
            "prompt_sha256": [hashlib.sha256(name.encode()).hexdigest()],
        }))
    output = tmp_path / "e4m3.json"
    result = fit(tmp_path, tmp_path / "train", tmp_path / "heldout", 7 * max(sizes), 2, output)
    profile = PlacementProfile.read(output)
    assert profile.rate_sha256 == rate_digest(sizes, rates) == result["rate_sha256"]
    assert result["fit_static"]["training_miss_bytes"] <= result["baseline_static"]["training_miss_bytes"]
    config = TieredMoeConfig(
        2, 7, 5120, 2304, 6, tmp_path, predictor_mode="direct-one", share_expert_slots=True,
        placement_profile=str(output), placement_sha256=profile.sha256,
    )
    layout = Bvt33SlabLayout(classes, w1, w2, atoms, sizes, max(sizes), 2 * sum(sizes), atoms_per_expert=2)
    packer = SimpleNamespace(bvt33_layout=layout, expert_rates_cpu=torch.tensor(rates))
    shares, order = _placement_tensors(config, packer)
    assert (shares > 0).all() and order[1, 0] == 6
    packer.expert_rates_cpu = packer.expert_rates_cpu.flip(0)
    with pytest.raises(ValueError, match="rate_sha256"):
        _placement_tensors(config, packer)
    raw = (tmp_path / "directory.bin").read_bytes()
    (tmp_path / "directory.bin").write_bytes(raw[:-24])
    with pytest.raises(ValueError, match="directory length"):
        read_extents(tmp_path)
    (tmp_path / "directory.bin").write_bytes(raw[:24] + raw[48:72] + raw[48:])
    with pytest.raises(ValueError, match="extent lengths"):
        read_extents(tmp_path)


def test_replay_reclaims_more_than_four_slots():
    sizes = np.array([[4096] * 32, [8192] * 32])
    order = np.broadcast_to(np.arange(32), sizes.shape)
    mask = startup(sizes, [0.5, 0.5], order, 88 * 4096)
    assert mask.sum(axis=1).tolist() == [32, 28]
