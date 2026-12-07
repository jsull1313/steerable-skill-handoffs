"""Outcome-specialist teachers and a single teacher-rollout-only diffusion student."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anchors import chunks, observe, score_episodes
from branch_detection import fit_predictor
from design import PER_SIDE, SCENES, digest, read
from evaluate import SHARDS
from evaluate_imbalance import evaluate_panel
from fit_imbalance import train_policy
from learning import open_data
from pilot import QUOTA, SEED, TEACHER_STEPS, npz, selectors
from rollouts import ATTEMPTS, record_attempts, verify_scalar
from suite import STEPS, counts
from worker import propose_sides

from plunger_bc.policy import load_policy

DENSE = Path("../dense-20261206a")
SIDES = ("left", "right")


def action_batch(data, cell, ep, anchor):
    stop = data["ends"][ep + 1, None]
    rows = anchor[:, None] + np.arange(4)
    actions = data["actions"][np.minimum(rows, stop - 1)].reshape(len(cell), 8)
    return (
        observe(data, anchor),
        data["starts"][cell],
        actions,
        np.repeat(rows < stop, 2, axis=1),
        np.ones(len(cell), np.float32),
    )


def teacher_sampler(data, available, side):
    eligible = np.flatnonzero(available)
    if not len(eligible):
        raise ValueError("No allowed expert trajectories for this teacher")

    def sample(rng, _focused):
        cell = eligible[rng.integers(len(eligible), size=256)]
        rep = rng.integers(available[cell])
        ep = 2 * PER_SIDE * cell + side * PER_SIDE + rep
        anchor = rng.integers(data["ends"][ep], data["ends"][ep + 1])
        return action_batch(data, cell, ep, anchor)

    return sample


def teacher(root, bank, side):
    nr, total = counts(root, bank)
    available = nr if side else total - nr
    cache = DENSE / "cache"
    assert read(root / "source-cache.json") == read(cache / "manifest.json")
    cfg = dict(
        bank=bank,
        side=SIDES[side],
        supported_starts=int((available > 0).sum()),
        expert_episodes=int(available.sum()),
        mask_sha256=digest(root / "suite-counts.npz"),
        updates=list(TEACHER_STEPS),
        width=128,
        seed=0,
    )
    train_policy(
        root / "fits" / bank / SIDES[side],
        f"{bank} {SIDES[side]}",
        cfg,
        0,
        TEACHER_STEPS,
        teacher_sampler(open_data(cache), available, side),
        use_ema=True,
    )


def generate_shard(root, bank, shard):
    models = [
        load_policy(root / "fits" / bank / side / f"ema-{TEACHER_STEPS[-1]}.pt") for side in SIDES
    ]
    cells = np.array_split(np.arange(len(SCENES)), SHARDS)[shard]
    obs, actions, lengths, attempts, starts = [], [], [], [], []
    outcome = np.empty((len(cells), 2, ATTEMPTS), np.int8)
    sizes = np.zeros((len(cells), 2), np.int32)
    for i, cell in enumerate(cells):
        for side, model in enumerate(models):
            env, o, a, start = record_attempts(model, SCENES[cell], 1000000 + 2 * int(cell) + side)
            if side == 0:
                starts.append(start)
            outcome[i, side] = env.outcome
            kept = np.flatnonzero(env.outcome == side)[:QUOTA]
            sizes[i, side] = len(kept)
            if len(kept):
                e = kept[0]
                verify_scalar(SCENES[cell], o[e, : env.steps[e]], a[e, : env.steps[e]], side)
            for e in kept:
                n = int(env.steps[e])
                obs.append(o[e, :n].copy())
                actions.append(a[e, :n].copy())
                lengths.append(n)
                attempts.append(e)
    assert np.array_equal(
        sizes, np.minimum(QUOTA, (outcome == np.arange(2)[None, :, None]).sum(-1))
    )
    npz(
        root / "synthetic" / bank / f"{shard}.npz",
        cells=cells,
        sizes=sizes,
        outcomes=outcome,
        attempt=np.asarray(attempts, np.int16),
        lengths=np.asarray(lengths, np.int32),
        starts=np.stack(starts),
        obs=np.concatenate(obs) if obs else np.empty((0, 26), np.float32),
        actions=np.concatenate(actions) if actions else np.empty((0, 2), np.float32),
    )
    print(bank, shard, "verified teacher trajectories", sizes.sum(), flush=True)


def read_synthetic(root, bank):
    parts = []
    for shard in range(SHARDS):
        with np.load(root / "synthetic" / bank / f"{shard}.npz") as f:
            part = {k: f[k] for k in ("obs", "actions", "starts", "lengths", "sizes", "cells")}
            assigned = np.array_split(np.arange(len(SCENES)), SHARDS)[shard]
            np.testing.assert_array_equal(part["cells"], assigned)
            outcomes = f["outcomes"]
            assert (
                outcomes.shape == (len(assigned), 2, ATTEMPTS)
                and np.isin(outcomes, [-1, 0, 1]).all()
            )
            hit = outcomes == np.arange(2)[None, :, None]
            np.testing.assert_array_equal(part["sizes"], np.minimum(QUOTA, hit.sum(-1)))
            attempts = f["attempt"]
            cell, side = np.divmod(
                np.repeat(np.arange(len(assigned) * 2), part["sizes"].ravel()), 2
            )
            assert len(attempts) == len(part["lengths"]) and hit[cell, side, attempts].all()
            assert part["lengths"].min(initial=4) >= 4 and part["lengths"].sum() == len(
                part["obs"]
            ) == len(part["actions"])
            parts.append(part)
    data = {
        k: np.concatenate([part[k] for part in parts])
        for k in ("obs", "actions", "starts", "lengths", "sizes")
    }
    data["ends"] = np.r_[0, data.pop("lengths").cumsum(dtype=np.int64)]
    data["cell"], data["side"] = np.divmod(
        np.repeat(np.arange(len(SCENES) * 2), data["sizes"].ravel()), 2
    )
    return data


def student_anchors(data):
    if np.all(data["sizes"] == QUOTA):
        return selectors(data, QUOTA, QUOTA)
    # The pilot takes all retained episodes (at most 64/start) in its training fold.
    # Here quotas may be underfilled. Cross-fit on the actual retained episodes only.
    folds = np.array_split(np.random.default_rng(SEED + 1).permutation(len(data["starts"])), 2)
    anchor = np.full(len(data["cell"]), -1, np.int64)
    for held in folds:
        test = np.isin(data["cell"], held)
        if not test.any():
            continue
        train = np.flatnonzero(~test)
        ctx, act, _, offsets = chunks(data, train)
        labels = np.repeat(data["side"][train], np.diff(offsets))
        before = fit_predictor(ctx, labels)
        after = fit_predictor(np.column_stack((ctx, act)), labels)
        del ctx, act, labels
        episodes = np.flatnonzero(test)
        for i in range(0, len(episodes), 256):
            ep = episodes[i : i + 256]
            anchor[ep], _ = score_episodes(data, ep, data["side"][ep], before, after)
    assert ((anchor >= data["ends"][:-1]) & (anchor + 4 <= data["ends"][1:])).all()
    return anchor


def student_sampler(data, anchor):
    sizes = data["sizes"]
    cells = np.flatnonzero(sizes.sum(1))
    starts = (np.r_[0, sizes.ravel().cumsum()[:-1]]).reshape(sizes.shape)

    def draw(rng, n, paired):
        pos, proposed = propose_sides(len(cells), rng, n, paired)
        cell = cells[pos]
        side = ((sizes[cell, 1] > 0) & ((sizes[cell, 0] == 0) | proposed)).astype(int)
        ep = starts[cell, side] + rng.integers(sizes[cell, side])
        return cell, ep

    def sample(ordinary, focused):
        oc, oe = draw(ordinary, 192, False)
        fc, fe = draw(focused, 64, True)
        a = ordinary.integers(data["ends"][oe], data["ends"][oe + 1])
        return action_batch(data, np.r_[oc, fc], np.r_[oe, fe], np.r_[a, anchor[fe]])

    return sample


def student(root, bank):
    data = read_synthetic(root, bank)
    sizes = data["sizes"]
    assert sizes.sum() and (sizes <= QUOTA).all()
    npz(root / "coverage" / f"{bank}.npz", sizes=sizes)
    cfg = dict(
        bank=bank,
        student_data="verified teacher trajectories only",
        seed=0,
        width=128,
        updates=list(STEPS),
        quota=QUOTA,
        attempts_per_teacher_start=ATTEMPTS,
        filled=int((sizes == QUOTA).all(1).sum()),
        one_sided=int(((sizes > 0).sum(1) == 1).sum()),
        empty=int((sizes.sum(1) == 0).sum()),
        retained=sizes.sum(0).tolist(),
        teacher_shards=[digest(root / "synthetic" / bank / f"{s}.npz") for s in range(SHARDS)],
    )
    anchor = student_anchors(data)
    train_policy(
        root / "fits" / bank / "student",
        bank + " student",
        cfg,
        0,
        STEPS,
        student_sampler(data, anchor),
        use_ema=True,
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["teachers", "generate", "student", "eval", "report"])
    cli.add_argument("bank", nargs="?")
    cli.add_argument("task", nargs="?", type=int, default=0)
    args = cli.parse_args()
    root = Path.cwd()
    torch.set_num_threads(1)
    if args.stage == "report":
        from specialist_report import report

        return report(root)
    if args.stage == "teachers":
        return teacher(root, args.bank, args.task)
    if args.stage == "generate":
        return generate_shard(root, args.bank, args.task)
    if args.stage == "student":
        return student(root, args.bank)
    for panel in ("grid", "heldout"):
        evaluate_panel(
            root / "fits" / args.bank / "student" / f"ema-{STEPS[-1]}.pt",
            root / "eval" / args.bank / f"{panel}-{STEPS[-1]}-{args.task}.npz",
            panel,
            STEPS[-1],
            args.task,
        )


if __name__ == "__main__":
    main()
