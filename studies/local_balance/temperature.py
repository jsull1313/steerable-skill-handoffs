"""Measure exploration support when changing only the Gaussian sampling temperature."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from core import DEV, OUT, array_record, evaluate, load_policy, metrics, record, sha, source
from filelock import FileLock


def run(spec):
    name, temp, reps, full, seed = spec
    torch.set_num_threads(1)
    cells = np.arange(960) if full else DEV
    d = OUT / "temperature" / f"s{seed}-n{reps}-cells{len(cells)}" / name / f"t{temp:g}"
    d.mkdir(parents=True, exist_ok=True)
    with FileLock(d / "writer.lock"):
        if (d / "receipt.json").is_file():
            return
        path = source(name)
        o, steps = evaluate(
            load_policy(path), cells, reps, seed, return_steps=True, noise_temperature=temp
        )
        result = metrics(o)
        array_record(d / "outcomes.npz", outcomes=o, cells=cells)
        record(
            d / "receipt.json",
            dict(
                path=str(path),
                sha256=sha(path),
                temperature=temp,
                episodes=o.size,
                steps=steps,
                metrics=result,
            ),
        )
        print(name, temp, result["both"], len(cells), result["success"], result["rmse"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--names",
        nargs="+",
        default=[
            "purple-side-split-w128-u240000",
            "wavy-boundary-w384-u240000",
            "plunger-ramp-w128-u60000",
            "right90-n50-u60000",
        ],
    )
    p.add_argument("--temperatures", nargs="+", type=float, default=[1, 1.5, 2, 3, 4, 6])
    p.add_argument("--reps", type=int, default=32)
    p.add_argument("--full", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=998701)
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(
            pool.map(run, [(n, t, a.reps, a.full, a.seed) for t in a.temperatures for n in a.names])
        )
