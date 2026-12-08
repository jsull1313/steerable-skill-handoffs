"""Rebuild the paired, one-seed pilot comparison from both sets of raw evaluations."""

import argparse
import csv
from pathlib import Path

import numpy as np

from plunger_bc.files import digest, read, record
from studies.branch_adaptation.run import ARMS
from studies.policy_adaptation.run import METRICS, SOURCES

from .plot import plot

PLOT_ARMS = ("source", "lucas", *ARMS, "upsampling")


def save(previous, current, dest, seed):
    dest.mkdir(parents=True, exist_ok=True)
    scores, contrasts, maps, hashes = [], [], [], {}
    starts = delivery_starts = None
    for source in SOURCES:
        old = previous / source / f"s{seed}"
        new = current / source / f"s{seed}"
        original = read(old / "result.json")
        baseline = original["arms"]["source"]
        hashes[source] = dict(
            old_design=digest(old / "design.json"), new_design=digest(new / "design.json")
        )
        panels, counts = {}, []
        for arm in (*PLOT_ARMS, "upsampling_matched_steps"):
            if arm in ARMS:
                folder = new / "evaluation" / arm
                result = read(new / arm / "result.json")
                budget = {
                    k: result[k] for k in ("completions", "simulator_steps", "optimizer_updates")
                }
            else:
                folder = old / "evaluation" / arm
                result = original["arms"][arm]
                budget = dict(completions=0, simulator_steps=0, optimizer_updates=result["updates"])
                if arm != "source":
                    bank = arm.startswith("upsampling")
                    budget["simulator_steps"] = original[
                        "bank_simulator_steps" if bank else "lucas_simulator_steps"
                    ]
                    budget["completions"] = original[
                        "bank_attempts" if bank else "online_training_attempts"
                    ]
            with (
                np.load(folder / "outcomes.npz") as panel,
                np.load(folder / "delivery.npz") as chain,
            ):
                if starts is None:
                    starts = panel["starts"]
                    delivery_starts = chain["starts"]
                np.testing.assert_array_equal(starts, panel["starts"])
                np.testing.assert_array_equal(delivery_starts, chain["starts"])
                y = panel["outcomes"]
                native = np.stack((panel["J4"], (y >= 0).mean(1)), axis=1)
                delivered = (chain["delivery_B_k4"].mean(1) + chain["delivery_C_k4"].mean(1)) / 2
                np.testing.assert_allclose(native.mean(0), [result["J4"], result["success"]])
                np.testing.assert_allclose(delivered.mean(), result["delivery_k4"])
                panels[arm] = (native, delivered)
                if arm in PLOT_ARMS:
                    counts.append(np.stack([(y == j).sum(1) for j in (0, 1, -1)], axis=1))
            scores.append(
                dict(
                    source=source,
                    seed=seed,
                    arm=arm,
                    **budget,
                    **{k: result[k] for k in METRICS},
                    delta_J4_pp=100 * (result["J4"] - baseline["J4"]),
                    delta_clearance_pp=100 * (result["success"] - baseline["success"]),
                )
            )
        maps.append(counts)
        for arm in ARMS:
            for other in ("source", "lucas", "upsampling"):
                rng = np.random.default_rng(772991)
                native = 100 * (panels[arm][0] - panels[other][0])
                delivery = 100 * (panels[arm][1] - panels[other][1])
                resampled = native[rng.integers(len(native), size=(2000, len(native)))].mean(1)
                d_sample = delivery[rng.integers(len(delivery), size=(2000, len(delivery)))].mean(1)
                for code, diffs, draws in (
                    ("J4", native[:, 0], resampled[:, 0]),
                    ("clearance", native[:, 1], resampled[:, 1]),
                    ("delivery_k4", delivery, d_sample),
                ):
                    lo, hi = np.percentile(draws, [2.5, 97.5])
                    contrasts.append(
                        dict(
                            source=source,
                            seed=seed,
                            arm=arm,
                            versus=other,
                            metric=code,
                            delta_pp=diffs.mean(),
                            lower_95_pp=lo,
                            upper_95_pp=hi,
                        )
                    )
    for filename, rows in (("scores.csv", scores), ("contrasts.csv", contrasts)):
        with (dest / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    np.savez_compressed(
        dest / "direction-counts.npz",
        starts=starts,
        counts=maps,
        sources=["90%-right clone", "Claw ramp", "B specialist"],
        arms=[
            "Starting policy",
            "Lucas",
            "Branch · equal endings",
            "Branch · step budget",
            "Upsampled BC",
        ],
    )
    for metric in ("direction", "clearance"):
        plot(dest / "direction-counts.npz", dest / (metric + "-maps.png"), metric)
    record(
        dest / "manifest.json",
        dict(
            seed=seed,
            design_files=hashes,
            layouts=len(starts),
            repeats=int(np.sum(maps[0][0][0])),
            bootstrap_draws=2000,
            interval_unit="paired held-out layout, conditional on the single training seed",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("previous", "current", "dest"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    save(args.previous, args.current, args.dest, args.seed)
