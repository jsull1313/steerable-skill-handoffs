"""Paired low-data continuous-claw experiment design."""

import os
from itertools import product
from pathlib import Path

EXPERTS = (1, 2, 3, 5, 4)
BUDGETS = (20, 50, 100, 300, 1000)
METHODS = ("plain", "global", "local", "donor-diverse")
ARCHITECTURES = ("mlp", "ddpm-act", "temporal-unet")
SIZES = ("small", "standard")
BANKS = [(e, n, r) for r, n, e in product(range(3), BUDGETS, EXPERTS)]
SURFACE_STARTS = 10240
REPEAT_STARTS, REPEATS = 192, 32
LAYOUT_SEED, REPEAT_SEED, NOISE_SEED = 619530, 619531, 619532


def checkpoints(budget):
    cap = 50000 if budget <= 100 else (100000 if budget == 300 else 200000)
    return tuple(k for k in (250, 1000, 5000, 10000, 25000, 50000, 100000, 200000) if k <= cap)


def bank_folder(index):
    e, n, rep = BANKS[index]
    return Path(os.environ["PLUNGER_RUN"]) / f"e{e:02d}/banks/n{n}/b{rep}"


WIDTHS = {"mlp": (64, 128), "ddpm-act": (20, 36), "temporal-unet": (12, 20)}
