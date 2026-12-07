"""Local 90/10 specialist distillation. Run from repo root with local fit modules on PYTHONPATH."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anchors import chunks, score_episodes
from branch_detection import fit_predictor
from data import collect_cell
from design import DYNAMIC, SCENES, X, Y, atomic, read, record
from fit_imbalance import train_policy

from plunger_bc.environment import Scene

ROOT = Path("outputs/specialist-pilot-90-local-v1")
SEED = 20261206
QUOTA = 32
TEACHER_STEPS = (5000, 16000, 32000)
STUDENT_STEPS = (5000, 25000, 50000)


def npz(path, **arrays):
    atomic(path, lambda f: np.savez_compressed(f, **arrays))


def panels():
    rng = np.random.default_rng(SEED)
    ids = [
        int(rng.choice(xs) * len(Y) + rng.choice(ys))
        for xs in np.array_split(np.arange(len(X)), 8)
        for ys in np.array_split(np.arange(len(Y)), 8)
    ]
    held = [
        Scene(float(rng.uniform(0.32, 0.95) * rng.choice([-1, 1])), float(rng.uniform(-0.93, 0.93)))
        for _ in ids
    ]
    return ids, [SCENES[i] for i in ids], held


def prepare():
    ids, grid, held = panels()
    record(
        ROOT / "design.json",
        dict(
            grid_ids=ids,
            grid=[[s.purple, s.plunger] for s in grid],
            heldout=[[s.purple, s.plunger] for s in held],
            seed=SEED,
            real_counts_left_right=[100, 900],
            accepted_per_side=QUOTA,
            attempts_per_side=128,
            teacher_updates=TEACHER_STEPS[-1],
            student_updates=STUDENT_STEPS[-1],
            student_eval_draws=1024,
            teacher_probe_draws=128,
        ),
    )
    obs, actions, lengths, starts = [], [], [], []
    for cell in ids:
        src = collect_cell(cell, per_side=900)
        offsets = np.r_[0, src["duration"].astype(np.int64).cumsum()]
        # First 100 left and all 900 right replicas. Excluded left data never enter a learner.
        rows = np.r_[np.arange(offsets[100]), np.arange(offsets[900], offsets[-1])]
        states = src["templates"][src["template_id"][rows]]
        states[:, DYNAMIC] = src["dynamic"][rows]
        obs.append(states)
        actions.append(src["actions"][rows])
        lengths.append(np.r_[src["duration"][:100], src["duration"][900:]])
        starts.append(src["start"])
    npz(
        ROOT / "expert.npz",
        obs=np.concatenate(obs),
        actions=np.concatenate(actions),
        ends=np.r_[0, np.concatenate(lengths).astype(np.int64).cumsum()],
        starts=np.stack(starts),
        side=np.tile(np.repeat([0, 1], [100, 900]), len(ids)),
        cell=np.repeat(np.arange(len(ids)), 1000),
    )
    print("Real 90/10 bank ready", flush=True)


def selectors(data, nleft, nright):
    ncells = len(data["starts"])
    total = nleft + nright
    rng = np.random.default_rng(SEED + 1)
    folds = np.array_split(rng.permutation(ncells), 2)
    anchors = np.full(len(data["side"]), -1, np.int64)
    for fold, test in enumerate(folds):
        train = folds[1 - fold]
        n = min(100, total)
        nl = max(1, round(n * nleft / total))
        slots = np.stack(
            [
                np.r_[
                    rng.choice(nleft, nl, replace=False),
                    nleft + rng.choice(nright, n - nl, replace=False),
                ]
                for _ in train
            ]
        )
        episodes = (train[:, None] * total + slots).ravel()
        ctx, act, _, off = chunks(data, episodes)
        labels = np.repeat(data["side"][episodes], np.diff(off))
        before = fit_predictor(ctx, labels)
        after = fit_predictor(np.column_stack([ctx, act]), labels)
        for c in test:
            eps = c * total + np.arange(total)
            anchors[eps], _ = score_episodes(data, eps, data["side"][eps], before, after)
    assert (anchors >= data["ends"][:-1]).all() and (anchors + 4 <= data["ends"][1:]).all()
    return anchors


def prepare_expert_subset():
    rng = np.random.default_rng(SEED + 2)
    with np.load(ROOT / "expert.npz") as source:
        cells, sides = source["cell"], source["side"]
        ends, starts = source["ends"], source["starts"]
        episodes = np.concatenate(
            [
                rng.choice(np.flatnonzero((cells == cell) & (sides == side)), QUOTA, replace=False)
                for cell in range(len(starts))
                for side in (0, 1)
            ]
        )
        lengths = ends[episodes + 1] - ends[episodes]
        rows = np.concatenate([np.arange(ends[e], ends[e + 1]) for e in episodes])
        npz(
            ROOT / "expert_subset.npz",
            starts=starts,
            obs=source["obs"][rows],
            actions=source["actions"][rows],
            ends=np.r_[0, np.cumsum(lengths)],
            side=sides[episodes],
            cell=cells[episodes],
            source_episode=episodes,
        )


def run_fit(name, *, bank=None, focus_override=None, seed=0, root=ROOT, steps=None):
    teacher = name in ("left", "right")
    if bank is None:
        bank = {"student": "synthetic", "expert_student": "expert_subset"}.get(name, "expert")
    with np.load(root / f"{bank}.npz") as src:
        data = {k: src[k] for k in src.files}
    nleft, nright = (100, 900) if bank == "expert" else (QUOTA, QUOTA)
    ncells, total = len(data["starts"]), nleft + nright
    expected = np.tile(np.repeat([0, 1], [nleft, nright]), ncells)
    np.testing.assert_array_equal(data["side"], expected)
    np.testing.assert_array_equal(data["cell"], np.repeat(np.arange(ncells), total))
    if steps is None:
        steps = TEACHER_STEPS if teacher else STUDENT_STEPS
    focus = None
    if not teacher:
        focus = selectors(data, nleft, nright) if focus_override is None else focus_override
        assert focus.shape == data["side"].shape
        assert (focus >= data["ends"][:-1]).all() and (focus + 4 <= data["ends"][1:]).all()
    if focus is not None:
        npz(root / f"{name}-anchors.npz", anchor=focus)

    def sample(ordinary, focused):
        if teacher:
            cells = ordinary.integers(ncells, size=256)
            slots = (
                ordinary.integers(nleft, size=256)
                if name == "left"
                else nleft + ordinary.integers(nright, size=256)
            )
        else:
            oc = ordinary.integers(ncells, size=192)
            fc = np.repeat(focused.integers(ncells, size=32), 2)
            cells = np.r_[oc, fc]
            first = focused.integers(2, size=32)
            side = np.r_[
                ordinary.integers(2, size=192), np.column_stack([first, 1 - first]).ravel()
            ]
            u = np.r_[ordinary.random(192), focused.random(64)]
            slots = side * nleft + (u * np.where(side, nright, nleft)).astype(int)
        ep = cells * total + slots
        ends = data["ends"]
        stop = ends[ep + 1]
        if teacher:
            anchor = ordinary.integers(ends[ep], stop)
        else:
            anchor = np.r_[ordinary.integers(ends[ep[:192]], stop[:192]), focus[ep[192:]]]
        rows = anchor[:, None] + np.arange(4)
        mask = np.repeat(rows < stop[:, None], 2, axis=1)
        a = data["actions"][np.minimum(rows, stop[:, None] - 1)].reshape(-1, 8)
        return data["obs"][anchor], data["starts"][cells], a, mask, np.ones(256, np.float32)

    cfg = dict(
        name=name, bank=bank, design=read(root / "design.json"), seed=seed, updates=steps[-1]
    )
    train_policy(root / "fits" / name, name, cfg, seed, steps, sample, use_ema=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage", choices=["prepare", "left", "right", "student", "direct", "expert_student"]
    )
    stage = p.parse_args().stage
    torch.set_num_threads(1)
    if stage == "prepare":
        prepare()
    else:
        if stage == "expert_student":
            prepare_expert_subset()
        run_fit(stage)
