"""Show the remaining per-start error of the ordinary sampler before and after calibration."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze import REPORT
from core import OUT, metrics
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from figures import surface
from plunger_bc.environment import PLUNGER
from plunger_bc.plots.patterns import DIRECTION


def run():
    raw = next((OUT / "deep" / "s998201-n4096").rglob("outcomes.npz"))
    extra = OUT / "exhaustive_native" / "s2000000011-n16384"
    data = [
        (
            "Before terminal-reward calibration",
            np.load(raw)["outcomes"],
        ),
        (
            "After terminal-reward calibration",
            np.load(extra / "outcomes.npz")["outcomes"][:, :4096],
        ),
    ]
    fig = plt.figure(figsize=(10.1, 7.5))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.12,
        right=0.84,
        top=0.83,
        bottom=0.10,
        hspace=0.58,
        wspace=0.34,
        height_ratios=[1.25, 1],
    )
    fig.suptitle(
        "The ordinary sampler's residual bias depends on the plunger start",
        x=0.04,
        y=0.975,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.912,
        "Purple-side-split source after diffusion fine-tuning. The color scale expands differences close to 50/50.",
        color="#48505a",
    )
    curve = fig.add_subplot(gs[1, :])
    for i, (label, o) in enumerate(data):
        m = metrics(o)
        ax = fig.add_subplot(gs[0, i])
        good = (o >= 0).sum(1)
        frac = (o == 1).sum(1) / good
        surface(frac, ax, DIRECTION, 0.43, 0.57)
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.set_xlabel("Initial purple position")
        if i == 0:
            ax.set_ylabel("Initial plunger position")
        ax.text(
            0.5,
            -0.26,
            f"{o.shape[1]:,} trials/start   ·   RMS {m['rmse']:.4f}",
            transform=ax.transAxes,
            ha="center",
            fontsize=9,
        )
        y = (o == 1).sum(1).reshape(30, 32).sum(0) / good.reshape(30, 32).sum(0)
        half = 1.96 * 0.5 / np.sqrt(good.reshape(30, 32).sum(0))
        c = ["#596b9e", "#c26642"][i]
        curve.plot(PLUNGER, 100 * (y - 0.5), color=c, marker="o", ms=3, lw=1.6, label=label)
        curve.fill_between(
            PLUNGER, 100 * (y - 0.5 - half), 100 * (y - 0.5 + half), color=c, alpha=0.16
        )
    cax = fig.add_axes([0.875, 0.535, 0.019, 0.255])
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(0.43, 0.57), cmap=DIRECTION), cax=cax, ticks=[0.43, 0.5, 0.57]
    )
    cb.ax.set_yticklabels(["43%", "50%", "57%"])
    cb.set_label("Successful placements to the right", fontsize=9)
    curve.set_xlabel("Initial plunger position")
    curve.set_ylabel("Right minus 50%\n(percentage points)")
    curve.axhline(0, color="#414854", lw=0.8, ls="--")
    curve.grid(axis="y", alpha=0.2)
    curve.legend(frameon=False, ncols=2, fontsize=8, loc="upper left")
    curve.set_title(
        "Mean across the 30 purple positions at each plunger coordinate",
        loc="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.savefig(REPORT / "native-bias.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def learned_targets():
    root = OUT / "archive_gates" / "s998801-conservative"
    names = ["plunger-ramp", "single-cell-checkerboard", "wavy-boundary", "balanced-shuffle"]
    fig, axes = plt.subplots(3, 4, figsize=(11, 6.6))
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.12, top=0.83, hspace=0.22, wspace=0.16)
    fig.suptitle(
        "Inferring a desired surface from sparse demonstrations",
        x=0.037,
        y=0.975,
        ha="left",
        fontsize=18,
        fontweight="bold",
    )
    fig.text(
        0.037,
        0.905,
        "Each column uses 16 archived labels at 192 starts. Dark gray marks unobserved starts. Light gray marks the physical gap.",
        color="#48505a",
    )
    for j, name in enumerate(names):
        with np.load(root / name / "cells192-labels16-s998801" / "gate.npz") as f:
            observed = np.divide(
                f["right"], f["total"], out=np.full((30, 32), np.nan), where=f["total"] > 0
            )
            for i, (m, lab) in enumerate(
                [
                    (observed, "Observed fraction right"),
                    (f["probabilities"], "Fitted gate"),
                    (f["target"], "Full archive"),
                ]
            ):
                ax = axes[i, j]
                surface(m, ax, DIRECTION)
                if i == 0:
                    ax.set_title(name.replace("-", " ").title(), fontsize=10)
                if j == 0:
                    ax.set_ylabel(lab, fontsize=9, fontweight="bold")
                else:
                    ax.tick_params(labelleft=False)
                if i != 2:
                    ax.tick_params(labelbottom=False)
    cax = fig.add_axes([0.31, 0.042, 0.40, 0.015])
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=DIRECTION),
        cax=cax,
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    )
    cb.ax.set_xticklabels(["All left", "50/50", "All right"])
    fig.savefig(REPORT / "learned-targets.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run()
    learned_targets()
