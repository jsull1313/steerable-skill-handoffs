"""Plot the balanced radial BC comparison from the OSCAR scores and plain rollouts."""

import argparse
import csv
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

EXPERTS = {
    "uniform": "Uniform expert",
    "nearest": "Nearest expert",
    "keep-nearest-open": "Keep-nearest-open expert",
}
METHODS = {
    "plain": ("Plain BC", "#596579", "o", "--"),
    "global": ("Global upsampling", "#336cb0", "s", "-"),
    "local": ("Local upsampling", "#ad5c26", "^", "-"),
    "donor-diverse": ("Donor diverse", "#157566", "D", "-"),
}
STEPS = np.array([120, 240, 360, 480, 600])
ATTEMPTS = 2048


def plain_metrics(path):
    with np.load(path) as data:
        outcomes = data["outcomes"]
    if outcomes.shape != (128, 16):
        raise ValueError(f"Unexpected rollout panel in {path}")
    counts = np.stack([(outcomes == k).sum(axis=1) for k in (0, 1, 2, -1)], axis=1)
    availability = [1 - comb(16 - int(c), 4) / comb(16, 4) for c in counts[:, :3].flat]
    return (
        int(counts[:, 3].sum()),
        float(np.mean(availability)),
        float(0.5 * np.abs(counts / 16 - [1 / 3, 1 / 3, 1 / 3, 0]).sum(axis=1).mean()),
        int((counts[:, :3] > 0).all(axis=1).sum()),
    )


def figures(root):
    with (root / "scores.csv").open() as handle:
        results = {
            (r["expert"], r["method"], int(r["updates"])): (
                int(r["failed"]),
                float(r["mean_target_availability_at_4"]),
                float(r["empirical_fair_tv"]),
                int(r["starts_seen_all_three"]),
            )
            for r in csv.DictReader(handle)
        }
    if len(results) != 48:
        raise ValueError("Expected all nine runs and the three plain endpoints")
    for expert in EXPERTS:
        for step in STEPS * 1000:
            if step == 120000:
                path = root.parent / "plain-bc-100-120k" / f"{expert}.npz"
            else:
                suffix = "" if step == 600000 else f"-{step}"
                path = root.parent / "plain-bc-100-600k" / f"{expert}{suffix}.npz"
            point = plain_metrics(path)
            key = (expert, "plain", step)
            if key in results:
                np.testing.assert_allclose(results[key], point)
            results[key] = point

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, panels = plt.subplots(2, 3, figsize=(11.6, 6.1), sharex=True, layout="constrained")
    for col, (expert, title) in enumerate(EXPERTS.items()):
        failure, available = panels[:, col]
        failure.set_title(title, weight="bold")
        for method, (label, color, marker, linestyle) in METHODS.items():
            values = np.array([results[expert, method, step] for step in STEPS * 1000])
            failure.plot(
                STEPS,
                values[:, 0],
                label=label,
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=1.8,
            )
            available.plot(
                STEPS, values[:, 1], color=color, marker=marker, linestyle=linestyle, linewidth=1.8
            )
        failure.set_yscale("log", base=2)
        failure.set(ylim=(2, 320), yticks=[4, 8, 16, 32, 64, 128, 256])
        failure.set_yticklabels(["4", "8", "16", "32", "64", "128", "256"])
        available.axhline(1 - (2 / 3) ** 4, color="#858585", lw=1, ls=":")
        available.set(ylim=(0.25, 0.85), xticks=STEPS, xlabel="Training updates (thousands)")
        available.yaxis.set_major_formatter(PercentFormatter(1))
        for ax in (failure, available):
            ax.grid(axis="y", color="#e3e7ea")
            ax.set_axisbelow(True)
            if col:
                ax.tick_params(labelleft=False)
    panels[0, 0].set_ylabel("Failures per 2,048 attempts")
    panels[1, 0].set_ylabel("Requested hallway found in 4 tries")
    handles, labels = panels[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc="outside lower center", frameon=False)
    fig.suptitle("Three-hallway behavior cloning · 100 demonstrations per expert", weight="bold")
    fig.savefig(root / "balanced-learning-curves.png", dpi=180)
    plt.close(fig)

    fig, panels = plt.subplots(1, 2, figsize=(10.8, 4.4), layout="constrained")
    positions = np.arange(len(EXPERTS))
    width = 0.19
    for i, (method, (label, color, _, _)) in enumerate(METHODS.items()):
        values = np.array([results[expert, method, 600000] for expert in EXPERTS])
        x = positions + (i - 1.5) * width
        for ax, metric, fmt in (
            (panels[0], values[:, 2], "%.2f"),
            (panels[1], values[:, 3], "%.0f"),
        ):
            bars = ax.bar(x, metric, width, label=label, color=color)
            ax.bar_label(bars, fmt=fmt, padding=3, fontsize=8)
    names = ["Uniform", "Nearest", "Keep nearest open"]
    panels[0].set(
        title="Distance from the fair target ↓",
        ylabel="Mean empirical total variation",
        ylim=(0, 0.78),
    )
    panels[1].set(
        title="All three hallways observed ↑",
        ylabel="Starts out of 128",
        ylim=(0, 145),
        yticks=[0, 32, 64, 96, 128],
    )
    for ax in panels:
        ax.set_xticks(positions, names)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3e7ea")
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc="outside lower center", frameon=False)
    fig.suptitle("Hallway balance at 600,000 updates", weight="bold")
    fig.savefig(root / "balanced-final-comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    figures(parser.parse_args().root)
