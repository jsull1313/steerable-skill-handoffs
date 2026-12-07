"""Verify and record local specialist trajectories, then evaluate deployed policies."""

import argparse
import csv

import numpy as np
import torch
from batched import Batch
from design import record
from measure import batch_outcomes
from pilot import QUOTA, ROOT, STUDENT_STEPS, TEACHER_STEPS, npz, panels
from summarize import metrics

from plunger_bc.environment import PlungerEnv
from plunger_bc.policy import load_policy

ATTEMPTS = 128


def actor(name, checkpoint=None, *, root=ROOT):
    steps = TEACHER_STEPS if name in ("left", "right") else STUDENT_STEPS
    step = steps[-1] if checkpoint is None else checkpoint
    return load_policy(root / "fits" / name / f"ema-{step}.pt")


@torch.inference_mode()
def record_attempts(model, scene, seed):
    env = Batch([scene], ATTEMPTS)
    gen = torch.Generator().manual_seed(seed)
    starts = env.raw() / np.float32(2)
    observations, actions = [], []
    while not env.done.all():
        live = np.flatnonzero(~env.done)
        encoded = model.encode(env.features()[live], starts[live])
        chunk = model.sample(encoded, generator=gen).numpy()
        for j in range(4):
            if env.done.all():
                break
            applied = np.zeros((ATTEMPTS, 2), np.float32)
            applied[live] = chunk[:, j]
            observations.append(env.features())
            actions.append(applied)
            env.step(applied)
    return env, np.stack(observations, axis=1), np.stack(actions, axis=1), starts[0]


def verify_scalar(scene, obs, actions, side):
    with PlungerEnv() as env:
        actual, _ = env.reset(options={"scene": scene})
        for t, (expected, action) in enumerate(zip(obs, actions, strict=True)):
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-6)
            actual, _, done, truncated, info = env.step(action)
            assert bool(done or truncated) == (t == len(actions) - 1)
        assert info["success"] and env.red_clear_side() == ("left", "right")[side]


def generate(*, omit_last_noise=False, root=ROOT, teacher_checkpoint=None):
    _, scenes, _ = panels()
    models = [actor(name, teacher_checkpoint, root=root) for name in ("left", "right")]
    bank, generation = "synthetic", "generation"
    if omit_last_noise:
        bank, generation = "synthetic_final_mean", "generation-final-mean"
        for model in models:
            model.std[0].zero_()
    obs, actions, lengths, starts, cells, sides, attempts = [], [], [], [], [], [], []
    outcome = np.empty((len(scenes), 2, ATTEMPTS), np.int8)
    for cell, scene in enumerate(scenes):
        for side, model in enumerate(models):
            env, o, a, s = record_attempts(model, scene, 1000000 + 2 * cell + side)
            outcome[cell, side] = env.outcome
            keep = np.flatnonzero(env.outcome == side)[:QUOTA]
            if side == 0:
                starts.append(s)
            if len(keep):
                ep = int(keep[0])
                verify_scalar(scene, o[ep, : env.steps[ep]], a[ep, : env.steps[ep]], side)
            for ep in keep:
                n = env.steps[ep]
                obs.append(o[ep, :n].copy())
                actions.append(a[ep, :n].copy())
                lengths.append(n)
                cells.append(cell)
                sides.append(side)
                attempts.append(int(ep))
    npz(root / f"{generation}.npz", outcomes=outcome)
    counts = (outcome == np.arange(2)[None, :, None]).sum(-1)
    record(
        root / f"{generation}.json",
        dict(
            attempts=int(outcome.size),
            accepted=len(obs),
            quota=QUOTA,
            filled_cells=int((counts >= QUOTA).all(axis=1).sum()),
            minimum_correct_per_128_by_side=counts.min(axis=0).tolist(),
            by_teacher_counts_left_right_fail=[
                [int((outcome[:, i] == k).sum()) for k in (0, 1, -1)] for i in (0, 1)
            ],
        ),
    )
    # A fixed-quota pilot is interpretable only if every cell is represented.
    if counts.min() < QUOTA:
        raise RuntimeError(f"Unfilled generation quota; inspect {generation}.json before fitting.")
    npz(
        root / f"{bank}.npz",
        obs=np.concatenate(obs),
        actions=np.concatenate(actions),
        starts=np.stack(starts),
        ends=np.r_[0, np.cumsum(lengths, dtype=np.int64)],
        cell=np.array(cells),
        side=np.array(sides),
        attempt=np.array(attempts),
    )
    print("Balanced verified bank:", len(obs), "trajectories,", len(scenes), "starts", flush=True)


def evaluate(name, checkpoint=None, *, scene_panels=None, root=ROOT):
    model = actor(name, checkpoint, root=root)
    tag = name if checkpoint is None else f"{name}-{checkpoint}"
    n = 128 if name in ("left", "right") else 1024
    if scene_panels is None:
        _, grid, held = panels()
        scene_panels = [("grid", grid, 2000000), ("heldout", held, 3000000)]
    for panel, scenes, base in scene_panels:
        outcomes = []
        for i, scene in enumerate(scenes):
            pieces = []
            for block in range(0, n, 256):
                size = min(256, n - block)
                g = torch.Generator().manual_seed(base + 100 * i + block // 256)

                def draws(step, active, gen=g, count=size):
                    return torch.randn((count, 9, 8), generator=gen)[active]

                pieces.append(batch_outcomes(model, [scene], draws, size)[0])
            outcomes.append(np.concatenate(pieces))
        npz(root / f"eval-{tag}-{panel}.npz", outcomes=np.stack(outcomes))
        print(tag, panel, n, flush=True)


def summarize():
    rows, bycell, probes = [], [], {}
    names = ["left", "right", "student", "direct"]
    if all((ROOT / f"eval-expert_student-{panel}.npz").exists() for panel in ("grid", "heldout")):
        names.append("expert_student")
    for panel in ("grid", "heldout"):
        vals = {}
        for name in names:
            with np.load(ROOT / f"eval-{name}-{panel}.npz") as f:
                vals[name] = f["outcomes"]
        rng = np.random.default_rng(4020 + (panel == "heldout"))
        vals["teacher_coin"] = np.where(
            rng.random(vals["left"].shape) < 0.5, vals["left"], vals["right"]
        )
        probes[panel] = [[int((vals[s] == k).sum()) for k in (0, 1, -1)] for s in ("left", "right")]
        for name, v in vals.items():
            left, right = (v == 0).sum(1), (v == 1).sum(1)
            m = metrics(left, right, v.shape[1], 0.5)
            rows.append(dict(panel=panel, model=name, rollouts=v.size, **m))
            for i, (nleft, nright) in enumerate(zip(left, right, strict=True)):
                bycell.append(
                    dict(
                        panel=panel,
                        model=name,
                        cell=i,
                        left=nleft,
                        right=nright,
                        failure=v.shape[1] - nleft - nright,
                    )
                )
    for path, table in [("scores.csv", rows), ("per-start-counts.csv", bycell)]:
        with (ROOT / path).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    record(ROOT / "teacher-probes.json", probes)
    for row in rows:
        print(
            row["panel"],
            row["model"],
            "RMS, success, right%:",
            *(round(row[k], 3) for k in ["rms_pp", "success_pct", "right_given_success_pct"]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage",
        choices=["generate", "left", "right", "direct", "student", "expert_student", "summarize"],
    )
    stage = p.parse_args().stage
    torch.set_num_threads(1)
    if stage == "generate":
        generate()
    elif stage == "summarize":
        summarize()
    else:
        evaluate(stage)
