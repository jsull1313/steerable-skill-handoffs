"""Simultaneous per-start validation of the ordinary calibrated diffusion checkpoint."""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from analyze import load
from core import OUT, array_record, evaluate, load_policy, metrics, record, sha
from filelock import FileLock
from precision import fixed_grid_interval

CK = OUT / "native_calibration" / "s998901" / "selected.pt"
SEED = 2000000011


def simultaneous_absolute_bound(o, alpha=0.05):
    """Bonferroni over both tails of each conditional binomial proportion."""
    good = (o >= 0).sum(1)
    right = (o == 1).sum(1)
    if np.any(good == 0):
        return 0.5
    log_cut = np.log(alpha / (2 * len(good)))
    worst = 0.0
    for n in np.unique(good):
        rr = right[good == n]
        k = int(np.maximum(rr, n - rr).max())
        if k == n:
            return 0.5
        j = np.arange(k + 1)
        coef = np.array(
            [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in j]
        )
        lo = k / n
        hi = 1.0
        for _ in range(45):
            mid = (lo + hi) / 2
            logmass = coef + j * np.log(mid) + (n - j) * np.log1p(-mid)
            top = logmass.max()
            logcdf = top + np.log(np.exp(logmass - top).sum())
            if logcdf > log_cut:
                lo = mid
            else:
                hi = mid
        worst = max(worst, hi - 0.5)
    return float(worst)


def shard(spec):
    dest, part, ids, repeats, digest = spec
    torch.set_num_threads(1)
    d = dest / f"part-{part:02d}"
    d.mkdir(parents=True, exist_ok=True)
    with FileLock(d / "writer.lock"):
        if (d / "receipt.json").exists():
            if load(d / "receipt.json")["sha256"] != digest:
                raise ValueError("Stored evaluation has different weights")
            return
        model = load_policy(CK)
        blocks = []
        steps = 0
        for b, start in enumerate(range(0, repeats, 64)):
            o, q = evaluate(
                model, ids, min(64, repeats - start), SEED + b * 7919, return_steps=True
            )
            blocks.append(o)
            steps += q
        o = np.concatenate(blocks, axis=1)
        array_record(d / "outcomes.npz", outcomes=o, cells=ids)
        record(d / "receipt.json", dict(sha256=digest, episodes=o.size, steps=steps))
        print(part, len(ids), o.size, flush=True)


def run(repeats, workers):
    dest = OUT / "exhaustive_native" / f"s{SEED}-n{repeats}"
    digest = sha(CK)
    chunks = np.array_split(np.arange(960), 40)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(shard, [(dest, i, v, repeats, digest) for i, v in enumerate(chunks)]))
    blocks = []
    steps = 0
    for i, ids in enumerate(chunks):
        d = dest / f"part-{i:02d}"
        with np.load(d / "outcomes.npz") as f:
            np.testing.assert_array_equal(f["cells"], ids)
            blocks.append(f["outcomes"])
        steps += load(d / "receipt.json")["steps"]
    if sha(CK) != digest:
        raise RuntimeError("Model changed during confirmation")
    o = np.concatenate(blocks)
    array_record(dest / "outcomes.npz", outcomes=o)
    info = dict(
        path=str(CK),
        sha256=digest,
        seed=SEED,
        repeats=repeats,
        episodes=o.size,
        steps=steps,
        metrics=metrics(o),
        uncertainty=fixed_grid_interval(o),
        simultaneous_absolute_bound=simultaneous_absolute_bound(o),
    )
    record(dest / "receipt.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=16384)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
