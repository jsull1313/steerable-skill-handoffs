"""Interleaved plunger positions at all four boundaries of the two purple bands."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from analyze import BEST, FINAL_VARIANTS
from core import OUT, array_record, record, sha
from filelock import FileLock
from hindsight import transition_metrics
from policy import PreparedMotor
from sweep import sources
from waypoint import inspect

from plunger_bc.environment import Scene


def run(args):
    variant, name, n, inner = args
    torch.set_num_threads(1)
    path = OUT / "waypoint" / variant / name / "best.pt"
    dest = OUT / "dense_edges" / (f"n{n}" + ("-inner" if inner else "")) / variant / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "receipt.json").exists():
            return
        motor = PreparedMotor(path)
        y = -0.93 + (np.arange(n) + 0.5) * 1.86 / n
        rows, steps = [], 0
        counts = {}
        purple = (-0.32, 0.32) if inner else (-0.95, -0.32, 0.32, 0.95)
        for x in purple:
            scenes = [Scene(x, float(v)) for v in y]
            o, d = inspect(motor.actor, np.arange(n), motor.decoder, motor.stride, scenes)
            rows.append(o)
            counts[str(x)] = transition_metrics(o)
            steps += d
        outcomes = np.concatenate(rows)
        array_record(
            dest / "outcomes.npz",
            plunger=y,
            purple=np.array(purple),
            outcomes=outcomes,
        )
        record(
            dest / "receipt.json",
            dict(
                path=str(path),
                sha256=sha(path),
                n=n,
                episodes=outcomes.size,
                steps=steps,
                counts=counts,
                metrics=transition_metrics(outcomes),
            ),
        )
        print(name, variant, [v["correct_pairs"] for v in counts.values()], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=16384)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--all-readouts", action="store_true")
    a = p.parse_args()
    names = [
        "purple-side-split-w128-u240000",
        "diagonal-gradient-w32-u2400",
        "plunger-ramp-w128-u60000",
        "wavy-boundary-w384-u240000",
    ]
    if a.all_readouts:
        tasks = [
            (v + "-irls", name, a.n, True) for name in sources("factorial") for v in FINAL_VARIANTS
        ]
    else:
        tasks = [(v, name, a.n, False) for name in names for v in (BEST, BEST + "-irls")]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run, tasks))
