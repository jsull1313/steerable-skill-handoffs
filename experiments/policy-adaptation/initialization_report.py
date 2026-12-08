"""Report paired initialization and upsampling effects on the held-out adaptation panels."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plunger_bc.files import digest, read, record
from studies.initialization.run import ARMS, DEFAULT_OUT, UPDATES
from studies.policy_adaptation.run import METRICS, ROOT, SOURCES

LABELS = ("Fresh, upsampled", "Pretrained, upsampled", "Pretrained, observed frequencies")
SOURCE_LABELS = {"right90": "90%-right policy", "ramp": "Claw ramp", "specialist": "B specialist"}


def plot_curves(summary, dest, seed_count, layout_count):
    fig, axes = plt.subplots(2, 3, figsize=(10.7, 5.9), sharex=True, sharey="row")
    colors = ("#2365a2", "#cc5326", "#308168")
    for col, source in enumerate(SOURCES):
        for row, metric in enumerate(("J4", "success")):
            ax = axes[row, col]
            baseline = next(r for r in summary if r["source"] == source and r["arm"] == "source")
            ax.axhline(
                100 * baseline[metric], color="#999999", lw=1, ls=":", label="Starting policy"
            )
            for arm, color, label, marker in zip(
                ARMS, colors, LABELS, ("o", "s", "^"), strict=True
            ):
                data = [r for r in summary if r["source"] == source and r["arm"] == arm]
                ax.plot(
                    UPDATES,
                    [100 * r[metric] for r in data],
                    color=color,
                    marker=marker,
                    label=label,
                    markersize=5,
                    lw=1.8,
                    markerfacecolor="white",
                )
            ax.set_xscale("log")
            ax.set_xticks(UPDATES, labels=["256", "2,500", "25,000"])
            ax.minorticks_off()
            ax.set_ylim(0, 105)
            ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e2e4e8", lw=0.6)
            if row == 0:
                ax.set_title(SOURCE_LABELS[source], loc="left", fontsize=12, weight="bold")
            if col == 0:
                ax.set_ylabel("Four-proposal availability" if row == 0 else "Native clearance")
    fig.suptitle(
        "Adapting from the policy’s own rollouts", x=0.08, ha="left", fontsize=17, weight="bold"
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.93),
        frameon=False,
        fontsize=9,
    )
    fig.supxlabel("Optimizer updates", y=0.055, fontsize=10)
    fig.text(
        0.08,
        0.012,
        f"Means across {seed_count} paired training seeds. "
        f"Each policy received 64 attempts at each of {layout_count} held-out layouts.",
        fontsize=8,
        color="#555555",
    )
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.15, top=0.78, wspace=0.16, hspace=0.25)
    fig.savefig(dest, dpi=160)
    plt.close(fig)


def save(root, dest, seeds):
    dest.mkdir(parents=True, exist_ok=True)
    scores, summary, contrasts, receipts = [], [], [], {}
    starts = chain_starts = None
    for source in SOURCES:
        panels = defaultdict(list)
        grouped = defaultdict(list)
        for seed in seeds:
            trial = root / source / f"s{seed}"
            receipt = read(trial / "complete.json")
            receipts[f"{source}/s{seed}"] = dict(
                bank_sha256=receipt["bank_sha256"],
                source_sha256=SOURCES[source][1],
                views=receipt["views"],
                design_sha256=digest(trial / "design.json"),
                archived_fresh_reproduced=receipt["archive_reproduced"],
            )
            for arm in ("source", *ARMS):
                for n in (0,) if arm == "source" else UPDATES:
                    folder = trial / "evaluation" / arm
                    if arm != "source":
                        folder = folder / str(n)
                    result = read(folder / "metrics.json")
                    metrics = {k: result[k] for k in METRICS}
                    scores.append(dict(source=source, seed=seed, arm=arm, updates=n, **metrics))
                    grouped[(arm, n)].append(metrics)
                    with (
                        np.load(folder / "outcomes.npz") as bank,
                        np.load(folder / "delivery.npz") as chain,
                    ):
                        if starts is None:
                            starts, chain_starts = bank["starts"], chain["starts"]
                        np.testing.assert_array_equal(starts, bank["starts"])
                        np.testing.assert_array_equal(chain_starts, chain["starts"])
                        success = (bank["outcomes"] >= 0).mean(1)
                        delivery = (
                            chain["delivery_B_k4"] + chain["delivery_C_k4"].astype(float)
                        ).mean(1) / 2
                        for metric, values in (
                            ("J4", bank["J4"]),
                            ("success", success),
                            ("delivery_k4", delivery),
                        ):
                            np.testing.assert_allclose(values.mean(), result[metric])
                            panels[(arm, n, metric)].append(values)
        for (arm, n), rows in grouped.items():
            summary.append(
                dict(
                    source=source,
                    arm=arm,
                    updates=n,
                    **{k: np.mean([r[k] for r in rows]) for k in METRICS},
                )
            )
        for n in UPDATES:
            for first, second in ((ARMS[1], ARMS[0]), (ARMS[1], ARMS[2]), (ARMS[0], ARMS[2])):
                for metric in ("J4", "success", "delivery_k4"):
                    diffs = 100 * (
                        np.array(panels[(first, n, metric)]) - panels[(second, n, metric)]
                    )
                    # Crossed pairing: draw the same layout indices for all sampled training seeds.
                    rng = np.random.default_rng(772991)
                    ns, nx = diffs.shape
                    si = rng.integers(ns, size=(4000, ns, 1))
                    xi = rng.integers(nx, size=(4000, 1, nx))
                    lo, hi = np.percentile(diffs[si, xi].mean(axis=(1, 2)), [2.5, 97.5])
                    contrasts.append(
                        dict(
                            source=source,
                            updates=n,
                            first=first,
                            second=second,
                            metric=metric,
                            delta_pp=diffs.mean(),
                            lower_95_pp=lo,
                            upper_95_pp=hi,
                        )
                    )
    for filename, rows in (
        ("per-seed.csv", scores),
        ("means.csv", summary),
        ("paired.csv", contrasts),
    ):
        with (dest / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    record(
        dest / "manifest.json",
        dict(
            seeds=seeds,
            updates=list(UPDATES),
            attempts_per_bank=7680,
            eval_layouts=len(starts),
            eval_attempts_per_layout=64,
            bootstrap_draws=4000,
            trials=receipts,
        ),
    )
    plot_curves(summary, dest / "learning-curves.png", len(seeds), len(starts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--dest", type=Path, default=ROOT / "experiments/policy-adaptation/initialization-pilot"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9])
    args = parser.parse_args()
    save(args.root, args.dest, args.seeds)
