"""Regression checks for start-conditional balancing and unavailable outcomes."""

from pathlib import Path

import numpy as np
import pytest
import torch
from anchors import episode_ids, predictor_slots
from fit_imbalance import train_policy
from learning import sample
from suite import FOCUS, GLOBAL, LOCAL, MIXED, NATIVE, counts, matrix, worklist
from worker import global_episodes, locations, make_sampler

ROOT = Path(__file__).parent


@pytest.mark.parametrize("paired", [False, True])
def test_compensates_within_start(paired):
    right = np.array([0, 1, 250, 750, 999, 1000])
    cells, slots, eps = locations(right, 1000, np.random.default_rng(18), 240000, paired)
    goes_right = eps % 2000 >= 1000
    np.testing.assert_array_equal(eps // 2000, cells)
    np.testing.assert_array_equal(goes_right, slots >= 1000 - right[cells])
    assert np.all(eps % 1000 < np.where(goes_right, right[cells], 1000 - right[cells]))
    frequency = np.bincount(cells) / len(cells)
    np.testing.assert_allclose(frequency, 1 / len(right), atol=0.003)
    per_start = np.bincount(cells, weights=goes_right) / np.bincount(cells)
    np.testing.assert_allclose(per_start, [0, 0.5, 0.5, 0.5, 0.5, 1], atol=0 if paired else 0.009)
    if paired:
        np.testing.assert_array_equal(cells[::2], cells[1::2])


def test_detector_training_quota_and_manifest():
    rows = matrix(ROOT)
    assert [len(worklist(rows, stage)) for stage in ("base", "enhanced", "eval")] == [23, 15, 44]
    for name in dict.fromkeys(r["bank"] for r in rows):
        nr, total = counts(ROOT, name)
        slots = predictor_slots(len(nr), nr, total)
        assert np.all(np.diff(np.sort(slots, axis=1), axis=1) > 0)
        episodes = episode_ids(np.arange(len(nr))[:, None], slots, nr[:, None], total)
        side = episodes % 2000 >= 1000
        assert np.all(episodes % 1000 < np.where(side, nr[:, None], total - nr[:, None]))
        assert abs(side.sum() - 20 * nr.sum() / total) <= 1
    assert len({r["bank"] for r in rows}) == 18


def test_clean_and_focused_train_and_resume(tmp_path):
    torch.set_num_threads(1)
    # A small packed cache with the archive's actual 1,000-per-side addressing.
    n = 4 * 2000
    ends = np.arange(n + 1) * 8
    rng = np.random.default_rng(33)
    data = dict(
        ends=ends,
        template_id=np.zeros(8 * n, int),
        templates=np.zeros((1, 26), np.float32),
        dynamic=np.zeros((8 * n, 4), np.float32),
        starts=np.zeros((4, 23), np.float32),
        actions=rng.random((8 * n, 2), dtype=np.float32),
    )
    right = np.array([0, 25, 75, 100])
    selected = episode_ids(np.arange(4)[:, None], np.arange(100), right[:, None], 100)
    anchors = ends[selected] + 4
    for label, idx in (("base", None), ("enhanced", anchors)):
        sampler = make_sampler(data, right, 100, idx)
        path = tmp_path / label
        train_policy(path, label, {}, 0, (1,), sampler, idx is not None)
        train_policy(path, label, {}, 0, (1, 2), sampler, idx is not None)
        refdir = tmp_path / (label + "-uninterrupted")
        train_policy(refdir, label, {}, 0, (1, 2), sampler, idx is not None)
        kind = "raw" if idx is None else "ema"
        a = torch.load(path / f"{kind}-2.pt", weights_only=True)
        b = torch.load(refdir / f"{kind}-2.pt", weights_only=True)
        for key in a["actor"]:
            torch.testing.assert_close(a["actor"][key], b["actor"][key], rtol=0, atol=0)
    # Reused native policies must have exactly the same ordinary batch as the suite.
    native = np.array([0, 500, 1000, 500])
    a = make_sampler(data, native, 1000, None)(np.random.default_rng(5), np.random.default_rng(9))
    b = sample(data, native, np.random.default_rng(5))
    for actual, expected in zip(a[:4], b, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_new_bank_and_sampler_equivalence():
    nr, total = counts(ROOT, MIXED)
    levels, sizes = np.unique(nr, return_counts=True)
    assert levels.tolist() == [600, 900] and total == 1000 and sizes.tolist() == [1920, 1920]
    left = total - nr
    groups, episodes = global_episodes(
        np.random.default_rng(89), np.cumsum(np.stack([left, nr]), axis=1), 300000
    )
    right = episodes % 2000 >= 1000
    np.testing.assert_array_equal(episodes // 2000, groups)
    assert np.all(episodes % 1000 < np.where(right, nr[groups], left[groups]))
    assert abs(right.mean() - 0.5) < 0.003
    high = nr[groups] == 900
    assert abs(high.mean() - 0.4) < 0.003
    assert abs(right[high].mean() - 0.75) < 0.005 and abs(right[~high].mean() - 1 / 3) < 0.005
    for name in dict.fromkeys(r["bank"] for r in matrix(ROOT)):
        nr, total = counts(ROOT, name)
        mass = np.stack((total - nr, nr), axis=1)
        both = mass > 0
        laws = {
            NATIVE: mass / mass.sum(),
            GLOBAL: 0.5 * mass / mass.sum(0),
            LOCAL: both / both.sum(1, keepdims=True) / len(nr),
        }
        for r in matrix(ROOT):
            if r["bank"] == name and r["recipe"] != FOCUS:
                np.testing.assert_allclose(
                    laws[r["recipe"]], laws[r["fit_recipe"]], rtol=1e-12, atol=0
                )
