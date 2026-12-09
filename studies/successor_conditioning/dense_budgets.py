"""Independently refit and execute both methods at every nested prefix from 1 to 256."""

import argparse
from itertools import product
from pathlib import Path

import torch

from studies.handoff_steering.atlas_five import POLICIES
from studies.successor_conditioning.compare import run_cell

DEST = Path("outputs/dense-successor-budgets")
METHODS = ("direct", "conditional")
GROUPS = 32
WORKERS = list(product(range(GROUPS), POLICIES, METHODS))


def cell_directory(actor, n, method):
    return DEST / f"actor-{actor:02d}" / f"n{n:03d}-{method}"


def run(index):
    group, actor, method = WORKERS[index]
    for n in range(group + 1, 257, GROUPS):
        run_cell(actor, n, method, 0, cell_directory(actor, n, method), save_weights=False)
        print(f"Completed actor {actor}, {method}, {n} labeled A", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(len(WORKERS)))
    torch.set_num_threads(1)
    run(parser.parse_args().index)
