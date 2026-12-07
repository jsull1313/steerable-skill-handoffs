"""Independent remeasurement of the most imbalanced starts of the ordinary sampler."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from analyze import load
from core import OUT, SCENES, array_record, evaluate, load_policy, metrics, record, sha
from filelock import FileLock
from package_policy import NAME, ORDINARY
from precision import fixed_grid_interval


def tail_bounds(outcomes, alpha=0.05):
    """Simultaneous two-sided Hoeffding bounds conditional on the success counts."""
    successes = (outcomes >= 0).sum(1)
    if not np.all(successes):
        raise ValueError("The conditional side fraction needs successful trials in every cell")
    probabilities = (outcomes == 1).sum(1) / successes
    error = np.abs(probabilities - 0.5)
    width = np.sqrt(np.log(2 * len(successes) / alpha) / (2 * successes))
    return dict(
        observed_max=float(error.max()),
        simultaneous_lower=float(np.maximum(0, error - width).max()),
        simultaneous_upper=float(np.minimum(0.5, error + width).max()),
    )


def run(seed, repeats, count, challenger=None):
    torch.set_num_threads(1)
    initial = OUT / "deep" / "s995121-n1024" / "mixture" / ORDINARY / NAME / "selected"
    ck = OUT / "selected" / "ordinary-diffusion.pt" if challenger is None else challenger.resolve()
    digest = sha(ck)
    if challenger is None and load(initial / "receipt.json")["sha256"] != digest:
        raise ValueError("Source scan and exported checkpoint differ")
    a = np.load(initial / "outcomes.npz")["outcomes"]
    rates = (a == 1).sum(1) / (a >= 0).sum(1)
    cells = np.argsort(-np.abs(rates - 0.5), kind="stable")[:count]
    dest = OUT / "tails" / f"s{seed}-n{repeats}-k{count}"
    if challenger is not None:
        dest = dest / digest[:16]
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "receipt.json").exists():
            return
        model = load_policy(ck)
        blocks = []
        steps = 0
        tic = time.monotonic()
        for block, start in enumerate(range(0, repeats, 64)):
            o, d = evaluate(
                model, cells, min(64, repeats - start), seed + 7919 * block, return_steps=True
            )
            blocks.append(o)
            steps += d
        o = np.concatenate(blocks, 1)
        array_record(dest / "outcomes.npz", outcomes=o, cells=cells, selection_right=rates[cells])
        k = np.argmax(np.abs((o == 1).sum(1) / (o >= 0).sum(1) - 0.5))
        scene = SCENES[cells[k]]
        rec = dict(
            seed=seed,
            source_scan=str(initial),
            checkpoint=str(ck),
            sha256=digest,
            count=count,
            repeats=repeats,
            episodes=o.size,
            steps=steps,
            corrected=fixed_grid_interval(o),
            metrics=metrics(o),
            tail=tail_bounds(o),
            seconds=time.monotonic() - tic,
            largest_measured_cell=int(cells[k]),
            purple=float(scene.purple),
            plunger=float(scene.plunger),
        )
        record(dest / "receipt.json", rec)
        print(rec, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1800000029)
    p.add_argument("--repeats", type=int, default=32768)
    p.add_argument("--count", type=int, default=32)
    p.add_argument(
        "--challenger", type=Path, help="Measure another policy on the frozen original top-32 cells"
    )
    run(**vars(p.parse_args()))
