"""Export paired continuous evaluation starts and audited outcomes for mgcv."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def prepare(run, work):
    path = run / "continuous-rollout-outcomes.npz"
    with path.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != json.loads((run / "complete.json").read_text())["outcomes_sha256"]
        ):
            raise ValueError("Evaluation file failed its checksum")
    work.mkdir(parents=True, exist_ok=True)
    with np.load(path, allow_pickle=False) as z:
        starts = z["starts"]
        outcomes = z["outcomes"]
        starts[:, 0].astype("<f8").tofile(work / "purple.bin")
        starts[:, 1].astype("<f8").tofile(work / "plunger.bin")
        holdout = np.zeros(len(starts), dtype="uint8")
        holdout[
            np.random.default_rng(6317).choice(len(starts), len(starts) // 5, replace=False)
        ] = 1
        holdout.tofile(work / "holdout.bin")
        with (work / "checkpoints.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "right_percent", "demonstrations", "width", "updates"])
            for fit, (rate, n, width) in enumerate(
                zip(z["right_percent"], z["demonstrations"], z["width"], strict=True)
            ):
                for j, step in enumerate(z["updates"]):
                    label = f"right{rate}-n{n}-w{width}-u{step}"
                    writer.writerow([label, rate, n, width, step])
                    outcomes[fit, j].astype("int8").tofile(work / f"{label}.bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    prepare(args.run, args.work)
