"""Render per-layout direction or clearance for the three policies and adaptation methods."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from plunger_bc.plots.colors import DIRECTION, GAP, INK, MUTED


def plot(bank, dest, metric="direction"):
    with np.load(bank) as data:
        starts, counts = data["starts"], data["counts"]
        sources, arms = data["sources"], data["arms"]
    if counts.shape != (len(sources), len(arms), len(starts), 3):
        raise ValueError("Expected per-layout left, right and failure counts for every policy")
    clearance = metric == "clearance"
    palette = plt.get_cmap("OrRd_r") if clearance else DIRECTION
    scale = Normalize(0.95 if clearance else 0, 1)
    title = (
        "Skill A clearance rate after adaptation"
        if clearance
        else "Clearance direction after adaptation"
    )
    fig = plt.figure(figsize=(10.8 + 2.3 * (len(arms) - 3), 8.6), facecolor="white")
    fig.text(0.065, 0.943, title, fontsize=22, weight="bold", color=INK)
    repeats = counts[0, 0, 0].sum()
    fig.text(
        0.065,
        0.902,
        f"Single-seed pilot   ·   {len(starts)} held-out layouts   ·   "
        f"{repeats} unsteered attempts per layout",
        fontsize=12,
        color=MUTED,
    )
    grid = fig.add_gridspec(
        len(sources),
        len(arms),
        left=0.19,
        right=0.975,
        top=0.82,
        bottom=0.155,
        hspace=0.30,
        wspace=0.12,
    )
    y = np.linspace(-0.93, 0.93, 120)
    for row, source in enumerate(sources):
        for col, arm in enumerate(arms):
            ax = fig.add_subplot(grid[row, col], facecolor=GAP)
            left, right, failed = counts[row, col].T
            good = left + right
            total = good + failed
            hits, trials = (good, total) if clearance else (right, good)
            for lo, hi in ((-0.95, -0.32), (0.32, 0.95)):
                use = (starts[:, 0] >= lo) & (starts[:, 0] <= hi)
                x = np.linspace(lo, hi, 90)
                kx = np.exp(-0.5 * ((x[:, None] - starts[use, 0]) / (0.10 * (hi - lo))) ** 2)
                ky = np.exp(-0.5 * ((y[:, None] - starts[use, 1]) / (0.10 * 1.86)) ** 2)
                denominator = (ky * trials[use]) @ kx.T
                probability = np.divide(
                    (ky * hits[use]) @ kx.T,
                    denominator,
                    out=np.full_like(denominator, np.nan),
                    where=denominator > 0,
                )
                ax.imshow(
                    probability,
                    extent=(lo, hi, -0.93, 0.93),
                    origin="lower",
                    aspect="auto",
                    interpolation="nearest",
                    norm=scale,
                    cmap=palette,
                )
            if clearance:
                ax.text(
                    0.5,
                    0.55,
                    "Mean",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color=MUTED,
                    fontsize=9,
                )
                ax.text(
                    0.5,
                    0.42,
                    f"{good.sum() / total.sum():.2%}",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color=INK,
                    fontsize=12,
                    weight="bold",
                )
            ax.set(
                xlim=(-0.95, 0.95),
                ylim=(-0.93, 0.93),
                xticks=[-0.95, 0.95],
                yticks=[-0.93, 0, 0.93],
            )
            ax.tick_params(
                labelsize=8,
                colors=MUTED,
                length=2,
                labelbottom=row == len(sources) - 1,
                bottom=row == len(sources) - 1,
                labelleft=col == 0,
                left=col == 0,
            )
            ax.spines[:].set(color="#8d98a2", linewidth=0.5)
            if row == 0:
                ax.set_title(arm, fontsize=13, weight="bold", color=INK, pad=8)
            if col == 0:
                fig.text(
                    0.026,
                    (ax.get_position().y0 + ax.get_position().y1) / 2,
                    source,
                    color=INK,
                    weight="bold",
                    fontsize=11,
                    va="center",
                )
    fig.text(0.58, 0.102, "Initial blue-block position", ha="center", color=MUTED, fontsize=10)
    fig.text(
        0.065,
        0.043,
        "Chance of clearing red within the time limit"
        if clearance
        else "Blue = left     ·     Off-white = 50/50     ·     Red = right",
        fontsize=10,
        color=INK,
    )
    cbar = fig.colorbar(
        ScalarMappable(scale, palette),
        orientation="horizontal",
        cax=fig.add_axes([0.55, 0.048, 0.35, 0.013]),
        ticks=[0.95, 0.96, 0.97, 0.98, 0.99, 1] if clearance else [0, 0.5, 1],
    )
    cbar.ax.set_xticklabels(
        ["95%", "96%", "97%", "98%", "99%", "100%"]
        if clearance
        else ["All left", "50/50", "All right"]
    )
    cbar.ax.tick_params(length=2, labelsize=9, colors=MUTED)
    cbar.outline.set_linewidth(0.5)
    fig.text(
        0.065,
        0.012,
        "Claw position increases upward. Gray marks excluded layouts. "
        "Maps smooth counts within each blue-position band.",
        fontsize=8.5,
        color=MUTED,
    )
    fig.savefig(dest, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--metric", choices=["direction", "clearance"], default="direction")
    args = parser.parse_args()
    plot(args.bank, args.output, args.metric)
