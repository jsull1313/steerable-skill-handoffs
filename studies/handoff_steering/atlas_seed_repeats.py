"""Refit the original five steering experiments on fixed rollout banks and test layouts."""

import argparse

import numpy as np
import torch

from plunger_bc.files import digest, read, record
from studies.handoff_steering.atlas_five import (
    PANELS,
    POLICIES,
    ROOT,
    STEPS,
    classifier_panels,
    evaluate,
    fit_budget,
    load_data,
    load_frozen,
)
from studies.handoff_steering.rollouts import sample_scenes

DEST = ROOT / "training-seeds"
REPEATS = range(5)


def run_dir(idx, repeat):
    if repeat == 0:
        return ROOT / f"actor-{idx:02d}"
    return DEST / f"actor-{idx:02d}" / f"repeat-{repeat}"


def run(idx, repeat):
    original, out = run_dir(idx, 0), run_dir(idx, repeat)
    actor, successors, actor_hash = load_frozen(idx)
    source = read(original / "sources.json")
    assert (source["actor_sha256"], source["checkpoints"]) == (actor_hash, list(STEPS))
    assert source["panels"] == {k: list(v) for k, v in PANELS.items()}
    fair = ROOT / "actor-01" / "curve.npz"
    source.update(
        repeat=repeat,
        budgets=[1024],
        steerer_seed=source["steerer_seed"] + 100 * repeat,
        classifier_seed=source["classifier_seed"] + 100 * repeat,
        bank_hashes={name: digest(original / f"{name}.npz") for name in PANELS},
        fair_curve_hash=digest(fair),
    )
    receipt = out / "sources.json"
    if receipt.exists():
        if read(receipt) != source:
            raise ValueError(f"Inputs or seeds differ from the saved run at {out}")
    else:
        record(receipt, source)
    banks = {name: load_data(original / f"{name}.npz") for name in PANELS}
    for name, (n, seed, _) in PANELS.items():
        np.testing.assert_array_equal(banks[name]["starts"], sample_scenes(n, seed))
    fit_budget(
        idx,
        out,
        banks["labeled"],
        banks["extra"],
        classifier_panels(banks["curve"], load_data(fair)),
        1024,
        steerer_seed=source["steerer_seed"],
        classifier_seed=source["classifier_seed"],
    )
    evaluate(idx, out, actor, successors, budgets=(1024,))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=int, choices=POLICIES)
    parser.add_argument("repeat", type=int, choices=REPEATS[1:])
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.actor, args.repeat)
