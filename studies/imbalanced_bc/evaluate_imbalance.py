"""Paired EMA rollout panels for the five skewed-bank BC conditions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from design import atomic
from evaluate import SHARDS, panel
from fit_imbalance import CONDITIONS, STEPS, fit_name
from measure import batch_outcomes

from plunger_bc.policy import load_policy


def evaluate(root, nr, method, seed, name, step, shard):
    fit = fit_name(nr, method, seed)
    dest = root / "eval" / fit / f"{name}-{step}-{shard}.npz"
    evaluate_panel(root / "fits" / fit / f"ema-{step}.pt", dest, name, step, shard)


def evaluate_panel(checkpoint, dest, name, step, shard):
    if dest.is_file():
        return
    actor = load_policy(checkpoint)
    ids, scenes, repeats, base = panel(name, shard)
    # Keep the same starts but give interim and final continuous checks separate draws.
    if name == "heldout" and step < STEPS[-1]:
        base += 1_000_000
    pieces = []
    for i in range(0, len(ids), 2):
        group = ids[i : i + 2]
        noise = torch.empty(len(group), repeats, 50, 9, 8)
        for chunk, cell in zip(noise, group, strict=True):
            chunk.normal_(generator=torch.Generator().manual_seed(base + int(cell)))
        pieces.append(
            batch_outcomes(actor, scenes[i : i + len(group)], noise.flatten(0, 1).numpy(), repeats)
        )
    out = np.concatenate(pieces)
    if out.shape != (len(ids), repeats) or not np.isin(out, [-1, 0, 1]).all():
        raise ValueError("Invalid rollout panel")
    atomic(
        dest,
        lambda f: np.savez_compressed(
            f,
            ids=ids,
            outcomes=out,
            step=step,
            points=np.array([[s.purple, s.plunger] for s in scenes]),
        ),
    )
    print(dest, flush=True)


def evaluate_shard(root, nr, method, seed, shard):
    params = (root, nr, method, seed)
    for step in STEPS[shard::SHARDS]:
        evaluate(*params, "screen", step, 0)
    for step in (50000, 100000, STEPS[-1]):
        evaluate(*params, "heldout", step, shard)
    evaluate(*params, "grid", STEPS[-1], shard)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("task", type=int, choices=range(3 * len(CONDITIONS) * SHARDS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit_index, shard = divmod(args.task, SHARDS)
    arm, seed = divmod(fit_index, 3)
    evaluate_shard(args.root, *CONDITIONS[arm], seed, shard)
