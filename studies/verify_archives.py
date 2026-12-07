"""Cross-check the compact trial archives against the published tables and receipts."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "outputs"


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dense():
    root = ROOT / "dense-grid"
    snapshot = root / "final-snapshot"
    design = json.loads((snapshot / "design.json").read_text())
    hashes = json.loads((snapshot / "snapshot.json").read_text())["packed_sha256"]
    idx = {
        (r["pattern"], int(r["width"]), int(r["updates"])): r
        for r in records(root / "results/checkpoints.csv")
    }
    checked = total = 0
    for name in design["patterns"]:
        path = snapshot / "packed" / (name + ".npz")
        assert digest(path) == hashes[name]
        with np.load(path) as z:
            good, right = z["good"], z["right"]
        assert np.all(right <= good) and np.all(good <= design["rollouts"])
        for i, width in enumerate(design["widths"]):
            for j, step in enumerate(design["updates"]):
                row = idx[name, width, step]
                successes, nr = int(good[i, j].sum()), int(right[i, j].sum())
                trials = design["rollouts"] * good[i, j].size
                assert (successes - nr, nr, trials - successes) == tuple(
                    int(row[k]) for k in ("left", "right", "failed")
                )
                total += trials
                checked += 1
    receipt = json.loads((root / "results/complete.json").read_text())
    assert checked == len(idx) == receipt["checkpoints"] and total == receipt["rollouts"]
    return total


def rare(directory):
    root = ROOT / directory / "results"
    idx = {(r["pattern"], int(r["updates"])): r for r in records(root / "checkpoints.csv")}
    with np.load(root / "scene-counts.npz") as z:
        counts = z["counts"]
        for i, name in enumerate(z["patterns"]):
            assert np.all(counts[i].sum(-1) == z["attempts_per_scene"][i])
            for j, step in enumerate(z["updates"]):
                row = idx[name, step]
                np.testing.assert_array_equal(
                    counts[i, j].sum((0, 1)), [int(row[k]) for k in z["outcomes"]]
                )
    return int(counts.sum())


def sparse():
    root = ROOT / "sparse-bc16"
    with np.load(root / "checkpoint-counts.npz") as z:
        assert str(z["design_sha256"]) == digest(root / "design.json")
        left, right = z["left"], z["right"]
        assert left.shape == right.shape == (16, 3, 20, 60, 64)
        repeats = int(z["repeats"])
        assert np.all(left.astype(int) + right <= repeats)
        return repeats * left.size


def continuous():
    root = ROOT / "continuous-uniform-200k"
    receipt = json.loads((root / "complete.json").read_text())
    path = root / "continuous-rollout-outcomes.npz"
    scores = root / "checkpoint-scores.csv"
    assert digest(path) == receipt["outcomes_sha256"] and digest(scores) == receipt["scores_sha256"]
    idx = {
        tuple(int(r[k]) for k in ("rate", "episodes", "width", "updates")): r
        for r in records(scores)
    }
    with np.load(path) as z:
        outcomes = z["outcomes"]
        assert len(np.unique(z["starts"], axis=0)) == outcomes.shape[-1]
        assert outcomes.shape == (24, 8, 65536) and outcomes.size == receipt["trials"]
        for i, key in enumerate(
            zip(z["right_percent"], z["demonstrations"], z["width"], strict=True)
        ):
            for j, step in enumerate(z["updates"]):
                row = idx[*key, step]
                expected = [int(row[k]) for k in ("failed", "left", "right")]
                np.testing.assert_array_equal(
                    np.bincount(outcomes[i, j] + 1, minlength=3), expected
                )
        return outcomes.size


if __name__ == "__main__":
    checks = {
        "Dense": dense(),
        "Rare (128)": rare("rare-placements-960"),
        "Rare (384)": rare("rare-placements-960-w384"),
        "Sparse": sparse(),
        "Continuous": continuous(),
    }
    for name, count in checks.items():
        print(f"{name}: {count:,} trials")
