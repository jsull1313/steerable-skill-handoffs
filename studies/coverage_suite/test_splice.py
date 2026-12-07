from pathlib import Path

import numpy as np
import pytest
import torch
from anchors import chunks, episode_ids, load_predictors, observe, save_predictors, score_episodes
from branch_detection import fit_predictor
from data import collect_cell
from design import PER_SIDE, SCENES
from fit_imbalance import train_policy
from launch import stages
from splice import ATTEMPTS, archived_rows, eligible, generate, replay, target_masks
from splice_report import neighbors, scores, strata
from splice_worker import ema_work, make_sampler
from suite import counts, matrix
from worker import make_sampler as baseline_sampler

from plunger_bc.environment import PlungerEnv

ROOT = Path(__file__).parent


def test_design():
    rows = matrix(ROOT)
    assert len(eligible(rows)) == 11
    assert len(ema_work(rows)) == 26
    totals = np.zeros(3, int)
    for row in eligible(rows):
        nr, total = counts(ROOT, row["bank"])
        target, reserved = target_masks(nr, total)
        assert not (target & reserved).any()
        np.testing.assert_array_equal(target | reserved, (nr == 0) | (nr == total))
        totals += [target.sum(), reserved.sum(), target.sum() * ATTEMPTS]
    assert totals.tolist() == [14344, 3840, 114752]
    assert [(s[0], s[1]) for s in stages(rows) if s[0].startswith("splice")] == [
        ("splice-gen", 11),
        ("splice-fit", 11),
        ("splice-eval", 208),
        ("splice-report", 1),
    ]
    central = np.zeros(3840, bool)
    central[29 * 64 + 10] = True
    assert neighbors(central).sum() == 5 and not neighbors(central)[30 * 64 + 10]
    zero = np.zeros_like(central)
    g = strata(np.zeros(len(zero)), 10, central, zero, central)
    assert not (g["augmented"] & g["untouched_neighbors"]).any()
    out = np.array([[0, 0, 1, -1], [1, -1, -1, 0]])
    assert scores(out, np.ones(2, bool), np.array([0, 1]))["missing_side_success_pct"] == 37.5


def local_bank(ncells, total):
    """An actual simulator cache at the same archive addresses as production."""
    lengths = np.zeros(ncells * 2 * PER_SIDE, int)
    obs, action, starts = [], [], []
    for c in range(ncells):
        cell = collect_cell(c, per_side=total)
        lengths[
            c * 2 * PER_SIDE + np.repeat([0, PER_SIDE], total) + np.tile(np.arange(total), 2)
        ] = cell["duration"]
        obs.append(observe(cell, np.arange(len(cell["actions"]))))
        action.append(cell["actions"])
        starts.append(cell["start"])
    return dict(
        obs=np.concatenate(obs),
        actions=np.concatenate(action),
        starts=np.stack(starts),
        ends=np.r_[0, lengths.cumsum()],
    )


def test_masked_replay_and_training(tmp_path):
    torch.set_num_threads(1)
    total = 32
    nr = np.array([0, 32, 16, 16, 0, 32, 16, 16])
    data = local_bank(len(nr), total)
    cells = np.arange(len(nr))
    slots = np.arange(total)
    episodes = episode_ids(cells[:, None], slots, nr[:, None], total)
    side = slots >= total - nr[:, None]
    indices = np.empty_like(episodes)
    heads = []
    for fold, held in enumerate(np.array_split(cells, 2)):
        train = np.setdiff1d(cells, held)
        ctx, act, _, offsets = chunks(data, episodes[train].ravel())
        label = np.repeat(side[train].ravel(), np.diff(offsets))
        before = fit_predictor(ctx, label)
        after = fit_predictor(np.column_stack((ctx, act)), label)
        path = tmp_path / f"heads-{fold}.pt"
        save_predictors(path, before, after)
        heads.append(load_predictors(path))
        test_args = data, episodes[held].ravel(), side[held].ravel()
        cuts, _ = score_episodes(*test_args, *heads[-1])
        np.testing.assert_array_equal(cuts, score_episodes(*test_args, before, after)[0])
        indices[held] = cuts.reshape(len(held), -1)
    extra = generate(data, indices, nr, total, SCENES[: len(nr)], attempts=8)
    log = extra["ledger"]
    assert len(log) == 32 and len(set(zip(log["cell"], log["attempt"], strict=True))) == len(log)
    assert not np.any(log["realized"] == "prefix-mismatch")
    for field, expected in (
        ("recipient_id", ~log["target_right"]),
        ("donor_id", log["target_right"]),
    ):
        cell, within = np.divmod(log[field], 2 * PER_SIDE)
        side_id, reps = np.divmod(within, PER_SIDE)
        np.testing.assert_array_equal(side_id, expected)
        assert np.all(reps < np.where(expected, nr[cell], total - nr[cell]))
    assert extra["right"].any() and (~extra["right"]).any()
    with PlungerEnv() as env:
        for item in log[log["accepted_episode"] >= 0]:
            c, ep, donor = item["cell"], item["recipient_id"], item["donor_id"]
            rp, dp = item["recipient_cut"], item["donor_cut"]
            a, b = extra["ends"][item["accepted_episode"] : item["accepted_episode"] + 2]
            copied = np.vstack(
                (
                    data["actions"][data["ends"][ep] : data["ends"][ep] + rp],
                    data["actions"][
                        data["ends"][donor] + dp : data["ends"][donor] + dp + item["donor_steps"]
                    ],
                )
            )
            np.testing.assert_array_equal(copied, extra["actions"][a:b])
            obs, _ = env.reset(options={"scene": SCENES[c]})
            for t, action in enumerate(copied):
                np.testing.assert_array_equal(obs, extra["obs"][a + t])
                obs, _, _, _, info = env.step(action)
            np.testing.assert_array_equal(obs, extra["terminal_obs"][item["accepted_episode"]])
            assert info["success"] and env.red_clear_side() == (
                "right" if item["target_right"] else "left"
            )
        empty = np.empty((0, 2), np.float32)
        before, _ = env.reset(options={"scene": SCENES[0]})
        assert replay(env, SCENES[0], empty, empty, before)[0] == "suffix-exhausted"
        assert replay(env, SCENES[0], empty, empty, before + 1)[0] == "prefix-mismatch"
        assert (
            replay(env, SCENES[0], empty, np.zeros((env.max_steps, 2), np.float32), before)[0]
            == "horizon"
        )
    with pytest.raises(ValueError, match="masked bank"):
        archived_rows(np.array([0]), True, np.array([0]), nr, total, indices)

    extra["focus"] = np.full(len(extra["cells"]), -1)
    for fold, held in enumerate(np.array_split(cells, 2)):
        ids = np.flatnonzero(np.isin(extra["cells"], held))
        if len(ids):
            extra["focus"][ids] = score_episodes(extra, ids, extra["right"][ids], *heads[fold])[0]
    sampler = make_sampler(data, nr, total, indices, extra)
    # End-to-end call to the usual single-network training entry point.
    train_policy(tmp_path / "policy", "splice-smoke", {}, 0, (1,), sampler, use_ema=True)
    assert (tmp_path / "policy/ema-1.pt").is_file()
    empty = dict(
        obs=extra["obs"][:0],
        actions=extra["actions"][:0],
        ends=np.array([0]),
        cells=np.array([], int),
        right=np.array([], bool),
        focus=np.array([], int),
    )
    # Encode provenance in a test-only observation and check the actual batches.
    tagged = dict(data, obs=data["obs"].copy())
    archived_side = (np.arange(len(data["ends"]) - 1) % (2 * PER_SIDE)) >= PER_SIDE
    tagged["obs"][:, 0] = np.repeat(archived_side, np.diff(data["ends"]))
    tagged["obs"][:, 1] = 0
    synth = dict(extra, obs=extra["obs"].copy())
    synth["obs"][:, 0] = np.repeat(extra["right"], np.diff(extra["ends"]))
    synth["obs"][:, 1] = 1
    tagged["starts"] = data["starts"].copy()
    tagged["starts"][:, 0] = cells
    sampled = make_sampler(tagged, nr, total, indices, synth)
    state = np.random.default_rng(22), np.random.default_rng(44)
    histogram = np.zeros((len(cells), 2), int)
    for _ in range(200):
        obs, starts, *_ = sampled(*state)
        cc, side = starts[:, 0].astype(int), obs[:, 0].astype(int)
        real_missing = np.where(side, nr[cc], total - nr[cc]) == 0
        np.testing.assert_array_equal(obs[:, 1], real_missing)
        np.testing.assert_array_equal(cc[192::2], cc[193::2])
        np.testing.assert_array_equal(side[192::2], 1 - side[193::2])
        np.add.at(histogram, (cc, side), 1)
    np.testing.assert_allclose(histogram[:, 1] / histogram.sum(1), 0.5, atol=0.025)
    actual = make_sampler(data, nr, total, indices, empty)
    expected = baseline_sampler(data, nr, total, indices)
    for a, b in zip(
        actual(np.random.default_rng(3), np.random.default_rng(4)),
        expected(np.random.default_rng(3), np.random.default_rng(4)),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    print(
        f"Local cross-fitted replay: {len(extra['cells'])}/{len(log)} accepted; "
        f"{len(np.unique(extra['cells']))} augmented starts"
    )
