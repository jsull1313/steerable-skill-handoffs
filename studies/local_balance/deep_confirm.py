"""High-precision fresh native evaluation in bounded-memory independent blocks."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from core import OUT, array_record, evaluate, load_policy, metrics, record, sha
from filelock import FileLock
from precision import fixed_grid_interval


def run(spec):
    path, seed, reps = spec
    torch.set_num_threads(1)
    folder = (
        OUT
        / "deep"
        / f"s{seed}-n{reps}"
        / path.parents[2].name
        / path.parents[1].name
        / path.parent.name
        / path.stem
    )
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(folder / "writer.lock"):
        if (folder / "receipt.json").exists():
            return
        model = load_policy(path)
        total = 0
        episodes = []
        tic = time.monotonic()
        for i, n in enumerate(range(0, reps, 64)):
            o, steps = evaluate(
                model, np.arange(960), min(64, reps - n), seed + 7919 * i, return_steps=True
            )
            episodes.append(o)
            total += steps
        o = np.concatenate(episodes, 1)
        array_record(folder / "outcomes.npz", outcomes=o)
        rec = dict(
            path=str(path),
            sha256=sha(path),
            seed=seed,
            repeats=reps,
            episodes=o.size,
            environment_steps=total,
            seconds=time.monotonic() - tic,
            metrics=metrics(o),
            uncertainty=fixed_grid_interval(o),
        )
        record(folder / "receipt.json", rec)
        print(
            path.parent.name,
            path.parents[1].name,
            rec["metrics"]["success"],
            rec["metrics"]["rmse"],
            rec["uncertainty"]["rmse_interval"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--seed", type=int, default=973021)
    p.add_argument("--reps", type=int, default=512)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run, [(x.resolve(), a.seed, a.reps) for x in a.paths]))
