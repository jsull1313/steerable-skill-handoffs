"""Reproduce the within-budget ranking comparison for the 15 EMA clones."""

import argparse
import csv
import io
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "upsampling"
BUDGETS = (1_000, 10_000, 100_000, 1_000_000)
REPEATS = 256


def collect(run_root, records):
    counts = []
    for row in records:
        n, expert = int(row["demonstrations"]), int(row["expert"])
        run = "atlas-fair-bc" if n == 1_000_000 else f"atlas-fair-n{n}"
        path = run_root / f"{run}-20261207a/evaluation/expert-{expert:02d}/ema/repeated.zip"
        with ZipFile(path) as archive:
            outcomes = np.load(io.BytesIO(archive.read("outcomes.npy")))
        assert outcomes.shape == (512, REPEATS) and np.isin(outcomes, [-1, 0, 1]).all()
        # At each layout, one of the two equally likely requests needs each side.
        hits = np.concatenate([(outcomes == side).sum(axis=1) for side in (0, 1)])
        counts.append(np.bincount(hits, minlength=REPEATS + 1))
    np.savez_compressed(
        DATA / "reciprocal-hit-counts.npz",
        histograms=np.asarray(counts, dtype=np.uint16),
        keys=[(int(r["demonstrations"]), int(r["expert"])) for r in records],
    )


def score_by_count():
    """Condition on the number of hits and average over all orders of the pool."""
    hits = np.arange(REPEATS + 1)
    miss = np.ones(REPEATS + 1)
    reciprocal = np.zeros(REPEATS + 1)
    for draw in range(1, REPEATS + 1):
        remaining = REPEATS - draw + 1
        first_hit = miss * hits / remaining
        reciprocal += first_hit / draw
        miss *= np.maximum(0, remaining - hits) / remaining
        if draw == 4:
            j4 = 1 - miss
    return reciprocal, j4


def write_table(records):
    with np.load(DATA / "reciprocal-hit-counts.npz") as stored:
        keys = [(int(r["demonstrations"]), int(r["expert"])) for r in records]
        np.testing.assert_array_equal(stored["keys"], keys)
        histograms = stored["histograms"]
    assert len(set(keys)) == len(keys) == 60
    np.testing.assert_array_equal(histograms.sum(axis=1), np.full(len(records), 2 * 512))
    freq = histograms / (2 * 512)
    reciprocal, j4 = (freq @ values for values in score_by_count())
    np.testing.assert_allclose(j4, [float(r["J4"]) for r in records], rtol=0, atol=1e-12)

    # Compare with infinite geometric retries at the measured per-layout hit rates.
    p = np.arange(REPEATS + 1) / REPEATS
    credit = p.copy()
    interior = p[1:-1]
    credit[1:-1] = -interior * np.log(interior) / (1 - interior)
    extrapolated = freq @ credit
    reversals, gaps = [], []
    for n in BUDGETS:
        indices = [i for i, (budget, _) in enumerate(keys) if budget == n]
        assert len(indices) == 15
        np.testing.assert_array_equal(
            np.argsort(reciprocal[indices]), np.argsort(extrapolated[indices])
        )
        flipped = [
            abs(j4[i] - j4[j])
            for i, j in combinations(indices, 2)
            if (j4[i] - j4[j]) * (reciprocal[i] - reciprocal[j]) < 0
        ]
        reversals.append(str(len(flipped)))
        gaps.append(f"{100 * max(flipped, default=0):.3f}")
    rows = [
        "Pairs reordered (of 105) & " + " & ".join(reversals),
        r"Largest \(J_4\) gap reordered (pp) & " + " & ".join(gaps),
    ]
    (HERE / "tables" / "reciprocal-rank-comparison.tex").write_text(
        (r" \\" + "\n").join(rows) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, help="Recollect from the four archived run directories"
    )
    args = parser.parse_args()
    with (DATA / "budget-results.csv").open() as fp:
        records = [r for r in csv.DictReader(fp) if r["weights"] == "ema"]
    if args.runs:
        collect(args.runs, records)
    write_table(records)
