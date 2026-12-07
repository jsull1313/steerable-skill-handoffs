"""Evaluate frozen dense-grid policies at the 960 exact historical scene coordinates."""

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from design import atomic, digest, read, record
from evaluate import BLOCK, CONTEXT, DEST, N, counts, setup

from plunger_bc.environment import PLUNGER, PURPLE, Scene

SCENES = [Scene(x, y) for x in PURPLE for y in PLUNGER]
STEPS = (10_000, 100_000, 1_000_000)
# The original width-128 run predates the per-run width setting.
width_file = DEST / "width.json"
WIDTH = read(width_file)["width"] if width_file.exists() else 128
SEED = 0x26450000
TILE = 8


def work(spec):
    pattern, step, start = spec
    if CONTEXT.get("key") != (pattern, step):
        setup(pattern, WIDTH, step, "cpu")
        CONTEXT["key"] = (pattern, step)
    d = CONTEXT["dest"]
    path = d / f"s{start:04d}.npz"
    if path.exists():
        with np.load(path) as z:
            assert z["counts"].shape == (TILE, 3) and np.all(z["counts"].sum(1) == N[pattern])
            assert (
                z["sha"].item() == CONTEXT["sha"]
                and int(z["start"]) == start
                and int(z["seed"]) == SEED
            )
        return
    a = counts(start, start + TILE, range(N[pattern] // BLOCK), scenes=SCENES, seed_base=SEED)
    atomic(
        path, lambda f: np.savez_compressed(f, counts=a, start=start, seed=SEED, sha=CONTEXT["sha"])
    )


def run(shard):
    assert 0 <= shard < 8 and len(SCENES) == 960
    # Each allocation spans both purple-position bands and all nine checkpoints.
    starts = list(range(shard * TILE, len(SCENES), 8 * TILE))
    specs = list(itertools.product(reversed(N), STEPS, starts))
    with ProcessPoolExecutor(int(os.environ["SLURM_CPUS_PER_TASK"])) as pool:
        list(pool.map(work, specs))
    files = {}
    for p, u, i in specs:
        path = DEST / "counts" / f"{p}-w{WIDTH}" / f"u{u}" / f"s{i:04d}.npz"
        files[str(path.relative_to(DEST))] = digest(path)
    record(DEST / "receipts" / f"shard-{shard}.json", files)


if __name__ == "__main__":
    run(int(sys.argv[1]))
