"""Verify an ordinary side-masked checkpoint in the public singleton API and off grid."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from confirm_structured import positions
from core import OUT, SCENES, array_record, evaluate, metrics, record, sha
from policy import PreparedMotor
from precision import fixed_grid_interval

from plunger_bc.environment import Scene


def run(path, seed):
    torch.set_num_threads(1)
    motor = PreparedMotor(path)
    if motor.condition or motor.decoder != "stochastic":
        raise ValueError("Requires native side-masked diffusion")
    dest = OUT / "ordinary_public" / f"s{seed}"
    results = {}
    for panel, xy in positions(seed, 1024).items():
        tic = time.monotonic()
        ss = [Scene(*p) for p in xy]
        o, steps = evaluate(
            motor.actor, np.arange(len(ss)), 128, seed + 37, scenes=ss, return_steps=True
        )
        array_record(dest / (panel + ".npz"), positions=xy, outcomes=o)
        results[panel] = dict(
            metrics=metrics(o),
            uncertainty=fixed_grid_interval(o),
            steps=steps,
            episodes=o.size,
            seconds=time.monotonic() - tic,
        )
    tic = time.monotonic()
    rng = np.random.default_rng(seed + 47)
    draws = 16
    o = np.empty((960, draws), np.int8)
    steps = 0
    for cell, scene in enumerate(SCENES):
        for j in range(draws):
            r = motor.run(scene, 0.5, int(rng.integers(2**48)))
            o[cell, j] = {"left": 0, "right": 1, "failure": -1}[r["outcome"]]
            steps += r["steps"]
    array_record(dest / "singleton.npz", outcomes=o)
    results["singleton"] = dict(
        metrics=metrics(o),
        uncertainty=fixed_grid_interval(o),
        episodes=o.size,
        steps=steps,
        seconds=time.monotonic() - tic,
    )
    record(
        dest / "receipt.json",
        dict(path=str(path.resolve()), sha256=sha(path), panels=results, seed=seed),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--seed", type=int, default=995131)
    run(**vars(p.parse_args()))
