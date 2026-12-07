"""Aggregate fresh rollouts by start and keep the seed-level comparisons visible."""

import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np
from design import SCENES, record
from evaluate import SHARDS
from fit_imbalance import CONDITIONS, STEPS, fit_name

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def collect(directory, name, step):
    ids, left, right = [], [], []
    for shard in range(1 if name == "screen" else SHARDS):
        with np.load(directory / f"{name}-{step}-{shard}.npz") as part:
            outcomes = part["outcomes"]
            ids.extend(part["ids"])
            left.extend((outcomes == 0).sum(axis=1))
            right.extend((outcomes == 1).sum(axis=1))
    expected = {"screen": 480, "grid": len(SCENES), "heldout": 512}[name]
    if len(set(ids)) != expected or len(ids) != expected:
        raise ValueError("Missing or duplicate starting states")
    order = np.argsort(ids)
    return np.array(left)[order], np.array(right)[order], 128 if name == "screen" else 256


def metrics(left, right, repeats, target):
    successes = left + right
    valid = successes >= 2
    p = right[valid] / successes[valid]
    mse = ((p - target) ** 2 - p * (1 - p) / (successes[valid] - 1)).mean()
    return dict(
        success_pct=100 * successes.mean() / repeats,
        right_pct=100 * right.mean() / repeats,
        left_pct=100 * left.mean() / repeats,
        failure_pct=100 * (1 - successes.mean() / repeats),
        right_given_success_pct=100 * right.sum() / successes.sum(),
        valid_starts=int(valid.sum()),
        signed_mse=mse,
        rms_pp=100 * np.sqrt(max(0.0, mse)),
    )


def csvfile(path, rows):
    with path.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def compare_methods(curves):
    comparisons = []
    for nr in (600, 900):
        for panel in ("grid", "heldout"):
            for seed in range(3):
                group = {
                    r["method"]: r
                    for r in curves
                    if r["right_per_start"] == nr
                    and r["seed"] == seed
                    and r["panel"] == panel
                    and r["updates"] == STEPS[-1]
                }
                comparisons.append(
                    dict(
                        right_per_start=nr,
                        panel=panel,
                        seed=seed,
                        balanced_minus_weighted_rms_pp=group["balanced"]["rms_pp"]
                        - group["weighted"]["rms_pp"],
                        balanced_minus_weighted_success_pp=group["balanced"]["success_pct"]
                        - group["weighted"]["success_pct"],
                    )
                )
    return comparisons


def main(root, conditions=CONDITIONS, bank_sizes=None, compare=compare_methods):
    out = root / "results"
    out.mkdir(exist_ok=True)
    curves, thresholds = [], []
    fig, panels = plt.subplots(len(conditions), 3, figsize=(11, 2.6 * len(conditions)), sharex=True, sharey=True)
    for arm, (nr, method) in enumerate(conditions):
        total = bank_sizes[nr] if bank_sizes is not None else 1000
        for seed in range(3):
            name = fit_name(nr, method, seed)
            previous, first = None, None
            for panel, steps in (
                ("screen", STEPS),
                ("heldout", (50000, 100000, STEPS[-1])),
                ("grid", (STEPS[-1],)),
            ):
                for step in steps:
                    left, right, n = collect(root / "eval" / name, panel, step)
                    scores = metrics(left, right, n, 0.5)
                    curves.append(
                        dict(
                            right_per_start=nr,
                            demos_per_start=total,
                            method=method,
                            seed=seed,
                            panel=panel,
                            updates=step,
                            **scores,
                            rms_to_demo_pp=metrics(left, right, n, nr / total)["rms_pp"],
                        )
                    )
                    if panel == "screen":
                        passed = scores["rms_pp"] <= 2 and scores["success_pct"] >= 99.9
                        if first is None and previous is not None and passed:
                            first = previous
                        previous = step if passed else None
                    if panel == "grid":
                        p = np.divide(
                            right,
                            left + right,
                            out=np.full(len(right), np.nan),
                            where=left + right > 0,
                        )
                        ax = panels[arm, seed]
                        image = ax.imshow(
                            100 * (p.reshape(60, 64).T - 0.5),
                            origin="lower",
                            cmap="RdBu_r",
                            vmin=-25,
                            vmax=25,
                            aspect="auto",
                            interpolation="nearest",
                        )
                        ax.set_title(f"{nr}R / {total - nr}L · {method} · seed {seed}")
            thresholds.append(
                dict(right_per_start=nr, method=method, seed=seed, first_sustained_updates=first)
            )
    comparisons = compare(curves)
    fig.supxlabel("Purple-box start index")
    fig.supylabel("Plunger start index")
    fig.subplots_adjust(hspace=0.35, right=0.86)
    fig.colorbar(
        image,
        ax=panels,
        label="Right share among successes minus 50% (pp)",
        extend="both",
        fraction=0.025,
    )
    fig.savefig(out / "per-start-bias.png", dpi=140)
    plt.close(fig)
    csvfile(out / "scores.csv", curves)
    csvfile(out / "speed.csv", thresholds)
    csvfile(out / "paired-final.csv", comparisons)
    record(
        out / "complete.json",
        dict(fits=len(conditions) * 3, score_rows=len(curves), paired_final_rows=len(comparisons)),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
