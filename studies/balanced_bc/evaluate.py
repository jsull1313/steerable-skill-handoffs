"""Matched stochastic rollouts at frozen checkpoints with disjoint screening and final panels."""

import argparse
from pathlib import Path

import numpy as np
import torch
from design import SCENES, atomic
from measure import batch_outcomes
from train import STEPS

from plunger_bc.environment import Scene
from plunger_bc.policy import load_policy

VARIANTS = (("ordinary", "raw"), ("ordinary", "ema"), ("focus", "raw"), ("focus", "ema"))
SHARDS = 8


def panel(name, shard=0):
    if name == "screen":
        # One uniformly selected cell in each purple-column by 8-plunger-position stratum.
        strata = np.arange(3840).reshape(480, 8)
        gen = np.random.default_rng(131817)
        ids = strata[np.arange(len(strata)), gen.integers(8, size=len(strata))]
        return ids, [SCENES[i] for i in ids], 128, 19320001
    if name == "grid":
        ids = np.array_split(np.arange(len(SCENES)), SHARDS)[shard]
        return ids, [SCENES[i] for i in ids], 256, 19340001
    gen = np.random.default_rng(131819)
    purple = gen.uniform(0.32, 0.95, 512) * gen.choice([-1, 1], size=512)
    plunger = gen.uniform(-0.93, 0.93, 512)
    ids = np.array_split(np.arange(512), SHARDS)[shard]
    return ids, [Scene(purple[i], plunger[i]) for i in ids], 256, 19360001


def evaluate(root, name, step, seed, shard):
    dest = root / "eval" / f"{name}-{step}-{seed}-{shard}.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    actors = [
        load_policy(root / "fits" / f"{method}-{seed}" / f"{weights}-{step}.pt")
        for method, weights in VARIANTS
    ]
    ids, scenes, repeats, base = panel(name, shard)
    values = [[] for _ in actors]
    for i in range(0, len(ids), 2):
        noise = torch.empty(min(2, len(ids) - i), repeats, 50, 9, 8)
        for j, cell in enumerate(ids[i : i + 2]):
            noise[j].normal_(generator=torch.Generator().manual_seed(base + int(cell)))
        draw = noise.flatten(0, 1).numpy()
        for actor, rows in zip(actors, values, strict=True):
            rows.append(batch_outcomes(actor, scenes[i : i + 2], draw, repeats))
    outcomes = np.stack([np.concatenate(rows) for rows in values])
    assert outcomes.shape == (4, len(ids), repeats) and np.isin(outcomes, [-1, 0, 1]).all()
    atomic(
        dest,
        lambda f: np.savez_compressed(
            f,
            ids=ids,
            outcomes=outcomes,
            points=np.array([[s.purple, s.plunger] for s in scenes]),
            step=step,
            seed=seed,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("panel", choices=("screen", "final"))
    parser.add_argument("index", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.panel == "screen":
        step_id, seed = divmod(args.index, 3)
        evaluate(args.root, "screen", STEPS[step_id], seed, 0)
    else:
        seed, shard = divmod(args.index, SHARDS)
        for name in ("grid", "heldout"):
            evaluate(args.root, name, STEPS[-1], seed, shard)
