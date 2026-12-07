"""Local factorial queues and full-grid measurement of actual fine-tuned models."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from core import OUT, SCENES, array_record, evaluate, load_policy, metrics, record, sha
from filelock import FileLock
from online import train

from plunger_bc.datasets import PATTERNS


def task(spec):
    name, mode, end, seed, epochs, lr, beta, full, compact = spec
    train(
        name,
        mode,
        seed,
        end,
        [0, 16, 64, 128, 256, 512, 1024, 1536, 2048, 4096, 8192],
        lr,
        epochs,
        beta,
        compact,
    )
    if not full:
        return
    folder = OUT / "online" / f"{mode}-s{seed}-lr{lr:g}-e{epochs}-b{beta:g}" / name
    if compact:
        folder = folder.parent.with_name(folder.parent.name + f"-compact{end}") / name
    receipt = folder / f"grid-{end}.json"
    with FileLock(folder / f"grid-{end}.lock"):
        if receipt.exists():
            return
        model = load_policy(folder / f"u{end}.pt")
        torch.set_num_threads(1)
        o = evaluate(model, np.arange(len(SCENES)), 16, 916007)
        array_record(folder / f"grid-{end}.npz", outcomes=o)
        record(
            receipt, dict(weights=sha(folder / f"u{end}.pt"), seed=916007, step=end, **metrics(o))
        )


def sources(which):
    patterns = list(PATTERNS)
    stages = [2400, 12000, 60000, 120000, 240000]
    if which == "factorial":
        names = [f"{p}-w{w}-u{k}" for p in patterns for w in [32, 128, 384] for k in stages]
        np.random.default_rng(528140).shuffle(names)
        return names
    balanced = [
        "purple-side-split-w128-u240000",
        "wavy-boundary-w384-u240000",
        "plunger-ramp-w128-u60000",
        "single-cell-checkerboard-w32-u240000",
        "right90-n50-u60000",
        "even-n50-u60000",
        "balanced-shuffle-w384-u2400",
        "broad-checkerboard-w128-u12000",
        "soft-quadrants-w32-u2400",
    ]
    return balanced


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--which", choices=["factorial", "representative"], default="factorial")
    p.add_argument("--names", nargs="+")
    p.add_argument("--mode", default="rarity")
    p.add_argument("--end", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=916010)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.00008)
    p.add_argument("--beta", type=float, default=0.015)
    p.add_argument("--no-full", action="store_true")
    p.add_argument("--compact", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--bc-stage", type=int)
    a = p.parse_args()
    names = a.names or sources(a.which)
    if a.bc_stage:
        names = [n for n in names if n.endswith("-u" + str(a.bc_stage))]
    if a.reverse:
        names = list(reversed(names))
    tasks = [
        (n, a.mode, a.end, a.seed, a.epochs, a.lr, a.beta, not a.no_full, a.compact) for n in names
    ]
    with ProcessPoolExecutor(max_workers=a.workers) as workers:
        list(workers.map(task, tasks, chunksize=1))
