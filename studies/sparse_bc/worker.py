"""Six ordinary BC fits per allocation, with available CPUs measuring saved checkpoints."""

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock, Timeout
from plunger_bc.evaluation import scene_metrics
from plunger_bc.policy import load_policy

from design import ROOT, REPEATS, SCENES, X, Y, atomic, digest, read, record
from learning import fitdir, open_data, train
from measure import batch_outcomes, evaldir


def targets(archive, name, parent):
    names = archive["names"].tolist()
    bank = names.index(name)
    full = names.index(f"{parent}-full")
    right, left = archive["right"], archive["left"]
    total = right[bank] + left[bank]
    empirical = np.divide(right[bank], total, out=np.full(total.shape, np.nan), where=total > 0)
    return total, empirical, right[full] / (left[full] + right[full])


def score(outcomes, target, group):
    if not group.any():
        return dict(starts=0)
    trials, reference = outcomes[group], target[group]
    successes = (trials >= 0).sum(1)
    valid = successes > 0
    rmse = None
    if valid.any():
        p_right = (trials[valid] == 1).sum(1) / successes[valid]
        rmse = float(np.sqrt(np.mean((p_right - reference[valid])**2)))
    return dict(starts=len(trials), zero_success_starts=int((~valid).sum()), raw_scene_rmse=rmse,
                **scene_metrics(trials, reference))


def evaluate(name, width, step, signature, noise, references):
    source = fitdir(name, width) / f"u{step}.pt"
    weights = read(source.with_suffix(".json"))
    assert weights["signature"] == signature and weights["sha256"] == digest(source)
    model = load_policy(source, "cpu")
    results = np.empty((len(SCENES), REPEATS), dtype=np.int8)
    for start in range(0, len(SCENES), 8):
        stop = min(start + 8, len(SCENES))
        results[start:stop] = batch_outcomes(model, SCENES[start:stop], noise[start*REPEATS:stop*REPEATS])
    assert np.isin(results, [-1, 0, 1]).all()
    o = results.reshape(len(X), len(Y), REPEATS)
    counts, empirical, parent = references
    out = evaldir(name, width) / f"u{step}.npz"
    atomic(out, lambda f: np.savez_compressed(f, outcomes=o, target_right=empirical, parent_right=parent,
                                              counts=counts, purple=X, plunger=Y))
    record(out.with_suffix(".json"), dict(bank=name, width=width, updates=step, weights=weights["sha256"],
           data=digest(out), signature=signature, trials=o.size, at=time.time(),
           left=int((o == 0).sum()), right=int((o == 1).sum()), failed=int((o < 0).sum()),
           empirical_observed=score(o, empirical, counts > 0),
           parent_all=score(o, parent, np.ones_like(counts, dtype=bool)),
           parent_empty=score(o, parent, counts == 0), parent_observed=score(o, parent, counts > 0)))


def work(shard, slot):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = read(ROOT / "design.json")
    signature = digest(ROOT / "design.json")
    dense = Path(config["reference"])
    steps = tuple(config["steps"])
    names = [f"{parent}-{config['masks'][shard]}" for parent in config["parents"]]
    fits = [(name, width) for name in names for width in config["widths"]]
    if slot < len(fits):
        name, width = fits[slot]
        folder = fitdir(name, width)
        folder.mkdir(exist_ok=True, parents=True)
        with FileLock(folder / "train.lock"):
            if not (folder / "complete.json").exists():
                path = ROOT / "episodes" / f"{name}.npy"
                assert digest(path) == config["banks"][name]["pool_sha256"]
                print(f"Training {name} width {width}", flush=True)
                train(name, width, "cpu", open_data(dense / "cache"), signature,
                      episode_pool=np.load(path, mmap_mode="r"), milestones=steps)
    noise = np.load(dense / "noise/noise.npy", mmap_mode="r")
    with np.load(ROOT / "expert-counts.npz") as archive:
        refs = {name: targets(archive, name, config["banks"][name]["parent"]) for name in names}
    # Begin with a different fit per worker. Locks allow concurrent evaluation of distinct milestones.
    offset = slot % len(fits)
    ordered = fits[offset:] + fits[:offset]
    pending = {(name, width, step) for name, width in fits for step in steps}
    while pending:
        claimed = False
        for name, width in ordered:
            dest = evaldir(name, width)
            dest.mkdir(exist_ok=True, parents=True)
            for path in dest.glob("u*.json"):
                pending.discard((name, width, int(path.stem[1:])))
            available = sorted(int(p.stem[1:]) for p in fitdir(name, width).glob("u*.json"))
            for step in available:
                if (name, width, step) not in pending:
                    continue
                try:
                    with FileLock(dest / f"u{step}.lock", timeout=0):
                        if not (dest / f"u{step}.json").exists():
                            print(f"Evaluating {name} width {width} step {step}", flush=True)
                            evaluate(name, width, step, signature, noise, refs[name])
                        pending.discard((name, width, step))
                        claimed = True
                except Timeout:
                    continue
                break
            if claimed:
                break
        if pending and not claimed:
            time.sleep(6 + slot % 3)


if __name__ == "__main__":
    work(int(os.environ["SLURM_ARRAY_TASK_ID"]), int(os.environ["SLURM_PROCID"]))
