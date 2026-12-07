"""Refit Figure 3 from the measured right/left counts using R and mgcv."""

import csv
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from plunger_bc.files import atomic

DATA = Path(__file__).resolve().parent / "data"


def main():
    with np.load(DATA / "clearance-rollouts.npz") as measured:
        starts = measured["starts"]
        right = measured["right"]
        good = right + measured["left"]
        trials = int(measured["repeats"])
    holdout = np.zeros(len(starts), dtype=bool)
    holdout[np.random.default_rng(6317).choice(len(starts), len(starts) // 5, replace=False)] = True
    blue = np.array([np.linspace(-0.95, -0.32, 61), np.linspace(0.32, 0.95, 61)])
    claw = np.linspace(-0.93, 0.93, 121)
    fields = dict(blue=blue, claw=claw, starts=starts, holdout=holdout)
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        with (work / "counts.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["policy", "id", "x", "y", "holdout", "right", "good", "trials"])
            writer.writerows(
                ("ramp", i, *xy, int(holdout[i]), right[i], good[i], trials)
                for i, xy in enumerate(starts)
            )
        subprocess.run(
            ["Rscript", "--vanilla", Path(__file__).with_name("fit_start_surfaces.R"), work, work],
            check=True,
        )
        for name in ("ramp_direction", "ramp_clearance"):
            grids = [
                np.fromfile(work / f"{name}_{band}.bin", dtype="<f8").reshape(len(claw), 61)
                for band in ("negative", "positive")
            ]
            fields[name] = np.stack(grids)
    atomic(DATA / "start-surface-grids.npz", lambda f: np.savez_compressed(f, **fields))


if __name__ == "__main__":
    main()
