"""Confirm one checkpoint per demonstration budget selected on the common learning curve."""

import sys

import numpy as np
import torch

from plunger_bc.files import read, record
from studies.fair_sparse.study import OUT, STEPS, evaluate


def confirm(n, rep):
    root = OUT / f"banks/n{n}"
    # Choose one training duration for this budget across all three banks, using curve data only.
    scores = {
        s: float(np.mean([read(root / f"b{b}/curve/u{s}.json")["J4"] for b in range(3)]))
        for s in STEPS
    }
    step = max(STEPS, key=lambda s: (scores[s], -s))
    home = root / f"b{rep}"
    actor = home / f"diverse/full/generic/fits/self-nearest-s{20 + rep}/ema-{step}.pt"
    record(home / "selected.json", dict(updates=step, curve_J4=scores))
    evaluate(home, actor, "final", step)


if __name__ == "__main__":
    torch.set_num_threads(1)
    confirm(*map(int, sys.argv[1:]))
