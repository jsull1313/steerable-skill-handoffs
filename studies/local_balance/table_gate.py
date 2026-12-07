"""Fit arbitrary per-cell gate values from desired outcome examples on the 960 grid."""

import argparse
from pathlib import Path

import numpy as np
import torch
from core import OUT, SCENES, array_record, record, sha
from policy import PreparedMotor
from surface_study import draw
from targets import probability


def run(path, seed):
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    motor = PreparedMotor(path)
    xy = np.array([(s.purple, s.plunger) for s in SCENES])
    dest = OUT / "table_target" / f"s{seed}"
    targets = {
        "soft-shuffle": rng.uniform(0.04, 0.96, 960),
        "one-cell-checkerboard": probability("single-cell-checkerboard", *xy.T),
        "constant-0.6": np.full(960, 0.6),
        "asymmetric-wave": probability("asymmetric-wave", *xy.T),
    }
    summary = {}
    for name, t in targets.items():
        for n in [4, 16, 64, 256]:
            counts = rng.binomial(n, t)
            fitted = counts / n
            o, commands, steps = draw(motor, SCENES, fitted, 64, rng)
            key = f"{name}-n{n}"
            array_record(
                dest / (key + ".npz"),
                probabilities=fitted.reshape(30, 32),
                target=t.reshape(30, 32),
                labels_right=counts,
                ordinary_outcomes=o,
            )
            summary[key] = dict(
                target_examples=n * 960,
                episodes=o.size,
                environment_steps=steps,
                exact_target_rmse=float(np.sqrt(np.mean((fitted - t) ** 2))),
                expected_sampling_rmse=float(np.sqrt(np.mean(t * (1 - t)) / n)),
                command_errors=int((o != (commands > 0)).sum()),
                ordinary_success=float((o >= 0).mean()),
            )
    record(
        dest / "receipt.json",
        dict(path=str(path.resolve()), sha256=sha(path), seed=seed, panels=summary),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--seed", type=int, default=993083)
    run(**vars(p.parse_args()))
