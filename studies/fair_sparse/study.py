"""Fair expert, nested sparse banks, donor-diverse BC and native rollout checkpoints."""

import sys

import numpy as np
import torch

from plunger_bc.files import digest, read, record
from plunger_bc.policy import load_policy
from plunger_bc.rollout_evaluation import rollout, summarize
from studies.atlas_bc import verified_trial as trial
from studies.atlas_bc.fair_training import fit_weighted_bank, learned_sampler
from studies.atlas_bc.study import uniform
from studies.claw_confirm import splice
from studies.claw_confirm.protocol import RULES, verified
from studies.claw_round.common import OUT

SIZES = (50, 100, 300, 1000)
STEPS = (250, 1000, 5000, 25000, 50000, 100000, 200000)
DRAW_SEED = 813901
# Shared across banks, budgets and checkpoints. Confirmation is independent of the curve.
PANELS = {"curve": (256, 96, 813907, 813911), "final": (512, 256, 813917, 813923)}


def prepare(n, rep):
    folder = OUT / f"banks/n{n}/b{rep}"
    archive = trial.SOURCE / "banks"
    path = archive / "expert-01.npz"
    master = read(archive / "ready.json")
    assert master["experts"]["1"]["sha256"] == digest(path)
    assert master["master"] == read(trial.MASTER / "ready.json")["bank"]
    with np.load(path) as z:
        # The archive contains one fair coin draw per uniform layout; sample by layout alone.
        q = z["q"]
        assert np.all(q == 0.5)
        ix = (
            np.random.default_rng(DRAW_SEED)
            .choice(len(q), 3000, replace=False)
            .reshape(3, 1000)[rep, :n]
        )
        ids, right = z["ids"][ix], z["right"][ix]
    source = folder / "original"
    trial.compact_source(source, ids, right)
    xy = np.load(source / "scene.npy")
    trial.write_npz(
        folder / "demonstrations.npz", starts=xy, right=right, source_ids=ids, layout_ids=ix
    )
    for rule in RULES:
        splice.ledger(f"n{n}", rep, rule, original=source)
    splice.prepare(f"n{n}", rep, "diverse", original=source, full_only=True)
    full = folder / "diverse/full"
    bank = read(full / "bank.json")
    assert len(right) == n and bank["accepted"] <= n
    record(
        folder / "design.json",
        dict(
            originals=n,
            original_right=int(right.sum()),
            bank=rep,
            actor_seed=20 + rep,
            sampled_from_sha256=master["experts"]["1"]["sha256"],
            draw_seed=DRAW_SEED,
            **bank,
        ),
    )
    print(read(folder / "design.json"), flush=True)


def evaluate(folder, checkpoint, split, step):
    out = folder / split
    meta = out / f"u{step}.json"
    path = verified(checkpoint)
    token = digest(path)
    starts_n, repeats, layouts_seed, noise_seed = PANELS[split]
    starts = uniform(starts_n, layouts_seed)
    demos = np.load(folder / "demonstrations.npz")["starts"]
    assert not set(map(tuple, starts)).intersection(map(tuple, demos))
    if meta.exists():
        assert read(meta)["actor_sha256"] == token
        return
    model = load_policy(path)
    outcomes = np.empty((starts_n, repeats), np.int8)
    for lo in range(0, outcomes.size, 256):
        idx = np.arange(lo, min(lo + 256, outcomes.size))
        outcomes.flat[idx] = rollout(model, starts[idx // repeats], lo, noise_seed=noise_seed)[0]
    assert np.isin(outcomes, (-1, 0, 1)).all()
    hits = np.stack([(outcomes == a).sum(1) for a in (0, 1, -1)], axis=1)
    trial.write_npz(out / f"u{step}.npz", starts=starts, left_right_failure=hits)
    metrics = summarize(outcomes, starts, np.full(starts_n, 0.5))
    metrics["J4"] = (metrics["B_available_4"] + metrics["C_available_4"]) / 2
    record(
        meta,
        dict(
            actor_sha256=token,
            panel=split,
            updates=step,
            layout_seed=layouts_seed,
            noise_seed=noise_seed,
            repeats=repeats,
            **metrics,
        ),
    )
    print(split, step, metrics["J4"], metrics["success"], flush=True)


def train(n, rep):
    folder = OUT / f"banks/n{n}/b{rep}"
    if not (folder / "design.json").exists():
        prepare(n, rep)
    full = folder / "diverse/full"
    for step in STEPS:
        fit = fit_weighted_bank(
            full / "generic", full / "augmented", "self", 20 + rep, step, learned_sampler
        )
        path = fit / f"ema-{step}.pt"
        evaluate(folder, path, "curve", step)
    evaluate(folder, path, "final", step)


if __name__ == "__main__":
    torch.set_num_threads(1)
    n, rep = map(int, sys.argv[1:])
    assert n in SIZES and rep in (0, 1, 2)
    train(n, rep)
