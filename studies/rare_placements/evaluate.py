"""Fresh, reproducible evaluation of right-biased behavior clones on the full grid."""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from design import ROOT, SCENES, STEPS, WIDTHS, atomic, digest, read, record
from measure import batch_outcomes

from plunger_bc.policy import load_policy

DEST = Path(os.environ["RARE_RUN"])
N = {"constant-90": 1024, "constant-99": 4096, "constant-999": 16384}
BLOCK = 256
TILE = 64
# Disjoint 64-bit torch seed range. Stream coordinates identify a scene and repeat block.
# CPU torch uses the low 32 bits as well, so include the experiment namespace there.
SEED = 0x11230000
CONTEXT = {}


def tasks(lane):
    widths = WIDTHS[-1:] if lane == "gpu" else WIDTHS[:-1]
    # Publish final and early policies first for each split and width.
    return [(p, w, u) for u in (STEPS[-1], *STEPS[:-1]) for p in N for w in widths]


class Draws:
    def __init__(self, cells, block, device, seed_base=SEED):
        self.generators = [
            torch.Generator(device=device).manual_seed(seed_base + cell * 128 + block)
            for cell in cells
        ]
        self.buffer = torch.empty((len(cells), BLOCK, 9, 8), device=device)

    def __call__(self, tick, ids):
        for row, generator in zip(self.buffer, self.generators, strict=True):
            row.normal_(generator=generator)
        return self.buffer.flatten(0, 1)[ids]


def setup(p, w, u, device):
    torch.set_num_threads(1)
    path = ROOT / "fits" / f"{p}-w{w}" / f"u{u}.pt"
    sha = digest(path)
    assert sha == read(path.with_suffix(".json"))["sha256"]
    dest = DEST / "counts" / f"{p}-w{w}" / f"u{u}"
    dest.mkdir(parents=True, exist_ok=True)
    CONTEXT.update(
        actor=load_policy(path, device),
        sha=sha,
        dest=dest,
        n=N[p],
        device=device,
        batch=8 if device == "cuda" or w <= 128 else 2,
    )


def counts(start, stop, blocks, *, scenes=SCENES, seed_base=SEED):
    ctx = CONTEXT
    out = np.zeros((stop - start, 3), dtype=np.uint32)
    for i in range(start, stop, ctx["batch"]):
        end = min(i + ctx["batch"], stop)
        for block in blocks:
            draws = Draws(range(i, end), block, ctx["device"], seed_base)
            obs = batch_outcomes(ctx["actor"], scenes[i:end], draws, BLOCK)
            for col, k in enumerate((0, 1, -1)):
                out[i - start : end - start, col] += (obs == k).sum(1, dtype=np.uint32)
    assert np.all(out.sum(1) == len(blocks) * BLOCK)
    return out


def tile(start):
    c = CONTEXT
    path = c["dest"] / f"s{start:04}.npz"
    if path.exists():
        with np.load(path) as z:
            assert (
                z["sha"].item() == c["sha"] and int(z["start"]) == start and int(z["seed"]) == SEED
            )
            assert z["counts"].shape == (TILE, 3) and np.all(z["counts"].sum(1) == c["n"])
        return
    out = counts(start, start + TILE, range(c["n"] // BLOCK))
    atomic(path, lambda f: np.savez_compressed(f, counts=out, sha=c["sha"], start=start, seed=SEED))


def main(lane, index, pilot):
    device = "cuda" if lane == "gpu" else "cpu"
    p, w, u = tasks(lane)[index]
    if pilot:
        w = 3456 if device == "cuda" else 1152
        setup(p, w, u, device)
        # Check the streamed input path against the original tensor-input evaluator.
        cpu_noise = np.random.default_rng(77896).standard_normal((32, 50, 9, 8), dtype=np.float32)
        z = torch.from_numpy(cpu_noise).to(device)
        args = (CONTEXT["actor"], SCENES[:2])
        ref = batch_outcomes(*args, cpu_noise, 16)
        np.testing.assert_array_equal(ref, batch_outcomes(*args, lambda t, ids: z[ids, t], 16))
        start = time.monotonic()
        first = counts(0, 8, range(2))
        np.testing.assert_array_equal(first, counts(0, 8, range(2)))
        record(
            DEST / f"pilot-{lane}.json",
            dict(
                seconds=(time.monotonic() - start) / 2,
                trials=int(first.sum()),
                width=w,
                device=device,
                counts=first.sum(0).tolist(),
            ),
        )
        return
    starts = range(0, len(SCENES), TILE)
    workers = int(os.environ["SLURM_CPUS_PER_TASK"]) if lane == "cpu" else 1
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=setup, initargs=(p, w, u, device)) as pool:
            list(pool.map(tile, starts))
    else:
        setup(p, w, u, device)
        for start in starts:
            tile(start)
    dest = DEST / "counts" / f"{p}-w{w}" / f"u{u}"
    files = {x.name: digest(x) for x in dest.glob("s*.npz")}
    assert len(files) == len(starts)
    record(dest / "complete.json", dict(pattern=p, width=w, updates=u, attempts=N[p], files=files))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("lane", choices=("cpu", "gpu"))
    a.add_argument("index", type=int)
    a.add_argument("--pilot", action="store_true")
    args = a.parse_args()
    main(args.lane, args.index, args.pilot)
