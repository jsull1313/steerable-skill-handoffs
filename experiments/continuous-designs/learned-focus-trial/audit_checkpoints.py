"""Check recorded weights and independently replay three slices of each held-out panel."""

import argparse
from pathlib import Path

import numpy as np
import torch

from plunger_bc.batched import verify_native
from plunger_bc.files import digest, read, record
from plunger_bc.policy import load_policy
from plunger_bc.rollout_evaluation import rollout


def run(root):
    checks = {}
    for f in sorted(root.glob("e*/*/result.json")):
        result = read(f)
        (path,) = f.parent.glob("fits/*/ema-200000.pt")
        token = digest(path)
        assert token == result["policy_sha256"] == read(path.with_suffix(".json"))["sha256"]
        actor = load_policy(path)
        with np.load(f.parent / "heldout.npz") as panel:
            starts = panel["starts"]
            labels = panel["outcomes"]
        assert labels.shape == (512, 256) and np.isin(labels, (-1, 0, 1)).all()
        for first in (0, 65536, 130560):
            ix = np.arange(first, first + 64)
            xy = starts[ix // 256]
            outcomes, lengths, actions, final = rollout(actor, xy, first, noise_seed=871334)
            np.testing.assert_array_equal(outcomes, labels.ravel()[ix])
            verify_native(xy[0], actions[: lengths[0]], final[0], outcomes[0])
        checks[f"{result['expert']}-{result['arm']}"] = dict(
            checkpoint_sha256=token, replayed=192, native=3
        )
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checks = run(args.root)
    record(args.destination, checks)
    print(len(checks), "verified checkpoints")
