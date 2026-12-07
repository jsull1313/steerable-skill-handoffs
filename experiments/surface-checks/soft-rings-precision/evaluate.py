"""Recreate the Soft rings confirmation with the benchmark simulator and released weights."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from plunger_bc.datasets import scene_ids
from plunger_bc.evaluation import evaluate_batch
from plunger_bc.policy import load_policy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NAME = "soft-rings-w384-u240000"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/recreated/soft-rings")
    parser.add_argument("--check-only", action="store_true", help="Verify two original batches")
    args = parser.parse_args()
    torch.set_num_threads(1)
    weight = ROOT / "artifacts/checkpoints/patterns" / (NAME + ".pt")
    manifest = json.loads((HERE / "manifest.json").read_text())
    with weight.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == manifest["sha256"]
    actor = load_policy(weight)
    scenes = scene_ids()

    def sample(first, seed):
        return evaluate_batch(actor, scenes[first : first + 4], range(first, first + 4), 32, seed)

    with np.load(ROOT / "experiments/patterns/outcomes/grid" / (NAME + ".npz")) as previous:
        base = previous["outcomes"].reshape(960, 32)
        axes = {k: previous[k] for k in ("purple", "plunger", "target_right")}
        for first in (0, 720):
            np.testing.assert_array_equal(sample(first, 884579), base[first : first + 4])
    if args.check_only:
        print("Matched the original 256 replay outcomes.")
        return
    seeds = manifest["noise_bases"]
    out = np.empty((960, 32 * len(seeds)), dtype=np.int8)
    for first in range(0, len(scenes), 4):
        out[first : first + 4] = np.concatenate([sample(first, seed) for seed in seeds], axis=1)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "fresh-rollouts.npz",
        outcomes=out.reshape(30, 32, -1),
        noise_bases=seeds,
        **axes,
    )


if __name__ == "__main__":
    main()
