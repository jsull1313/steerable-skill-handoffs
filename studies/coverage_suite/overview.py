"""Plot the frozen 18-bank suite on the original physical axes."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch, Rectangle
from suite import MIXED, mixed_maps

from plunger_bc.plots.patterns import DIRECTION, GAP, INK, MUTED, panel

LABELS = {
    MIXED: "60/40 and 90/10 patches",
    "constant-50": "50/50 everywhere",
    "constant-60": "60/40 everywhere",
    "constant-90": "90/10 everywhere",
    "constant-99": "99/1 everywhere",
    "moderate": "25–75% right",
    "strong": "0.1–99.9% right",
    "noisy-gaps": "Noisy with one-sided cells",
    "single-side": "36 isolated one-sided cells",
    "horizontal-three": "Horizontal runs of three",
    "vertical-three": "Vertical runs of three",
    "square-three": "One-sided 3 × 3 patches",
    "without-islands": "Regions without islands",
    "with-islands": "Regions with eight islands",
    "one-side-random": "Random one-sided cells",
    "one-side-fine": "Single-cell checkerboard",
    "one-side-coarse": "8 × 8 checkerboard",
    "one-side-split": "Split at plunger midpoint",
}


def render_mixed(root, x, y, clumped):
    fine, expected = mixed_maps(x, y)
    np.testing.assert_array_equal(clumped, expected / 1000)
    fig = plt.figure(figsize=(10.2, 5.9))
    fig.text(
        0.08, 0.94, "Spatial clustering of the expert split", fontsize=21, weight="bold", color=INK
    )
    fig.text(
        0.08,
        0.88,
        "Each map has 1,920 starts of each type and 75% right placements overall.",
        fontsize=12,
        color=MUTED,
    )
    for left, title, values in [
        (0.08, "Original shuffle", fine / 1000),
        (0.55, "Clustered shuffle", clumped),
    ]:
        agreement = []
        for band in (values[x < 0], values[x > 0]):
            agreement.extend(
                [(band[1:] == band[:-1]).ravel(), (band[:, 1:] == band[:, :-1]).ravel()]
            )
        fig.text(left, 0.79, title, fontsize=14, weight="bold", color=INK)
        fig.text(
            left,
            0.75,
            f"{np.concatenate(agreement).mean():.1%} of adjacent pairs share a split",
            fontsize=10,
            color=MUTED,
        )
        panel(fig, [left, 0.22, 0.38, 0.49], values, x, y, DIRECTION, xticks=True, yticks=True)
    fig.supylabel("Initial plunger position", x=0.006, fontsize=11, color=MUTED)
    fig.supxlabel("Initial purple-box position", y=0.12, fontsize=11, color=MUTED)
    fig.legend(
        handles=[
            Patch(color=DIRECTION(0.6), label="60% right / 40% left"),
            Patch(color=DIRECTION(0.9), label="90% right / 10% left"),
            Patch(color=GAP, label="Infeasible start"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.028),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    fig.savefig(root / "mixed-spatial-comparison.png", dpi=155)
    plt.close(fig)


def render(root):
    with np.load(root / "suite-counts.npz") as d:
        x, y = d["purple"], d["plunger"]
        names = d["names"]
        p = d["right"] / (d["left"] + d["right"])
    render_mixed(root, x, y, p[names.tolist().index(MIXED)])
    fig, axs = plt.subplots(5, 4, figsize=(13.4, 10.8))
    for ax in axs.flat:
        ax.set_visible(False)
    dx, dy = (x[1] - x[0]) / 2, (y[1] - y[0]) / 2
    for i, name in enumerate(names):
        ax = axs.flat[i]
        ax.set_visible(True)
        ax.set_facecolor(GAP)
        for band in (np.flatnonzero(x < 0), np.flatnonzero(x > 0)):
            ax.imshow(
                p[i, band].T,
                extent=(x[band[0]] - dx, x[band[-1]] + dx, y[0] - dy, y[-1] + dy),
                origin="lower",
                interpolation="nearest",
                aspect="auto",
                cmap=DIRECTION,
                vmin=0,
                vmax=1,
            )
        if name == "with-islands":
            ix, iy = np.where((p[i] == 0.01) | (p[i] == 0.99))
            ax.scatter(x[ix], y[iy], s=12, facecolors="none", edgecolors="white", linewidths=0.8)
        ax.set(xlim=(x[0] - dx, x[-1] + dx), ylim=(y[0] - dy, y[-1] + dy))
        ax.set_xticks([x[0], 0, x[-1]], ["−.95", "0", "+.95"])
        ax.set_yticks([y[0], 0, y[-1]], ["−.93", "0", "+.93"])
        ax.tick_params(labelsize=7, length=2, colors=MUTED, labelleft=i % 4 == 0)
        ax.set_title(LABELS[name], loc="left", fontsize=11, weight="bold", color=INK)
        for sp in ax.spines.values():
            sp.set_color("#9ca5ac")
            sp.set_linewidth(0.55)
    fig.subplots_adjust(left=0.073, right=0.978, top=0.815, bottom=0.065, hspace=0.57, wspace=0.19)
    fig.text(
        0.073, 0.961, "Expert demonstration distributions", fontsize=25, weight="bold", color=INK
    )
    fig.text(
        0.074,
        0.928,
        "3,840 covered starts in each bank. The 99/1 bank has 100 demonstrations per start. All others have 1,000.",
        fontsize=11,
        color=MUTED,
    )
    cax = fig.add_axes([0.075, 0.876, 0.34, 0.012])
    cb = fig.colorbar(
        ScalarMappable(cmap=DIRECTION, norm=plt.Normalize(0, 1)),
        cax=cax,
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    )
    cb.ax.set_xticklabels(["100% left", "50/50", "100% right"])
    cb.ax.tick_params(length=0, labelsize=9)
    cb.outline.set_visible(False)
    fig.add_artist(Rectangle((0.50, 0.874), 0.016, 0.016, transform=fig.transFigure, color=GAP))
    fig.text(0.523, 0.877, "Infeasible position", fontsize=10, color=MUTED)
    fig.text(0.69, 0.877, "Rings mark rare demonstration islands.", fontsize=10, color=MUTED)
    fig.supylabel("Initial plunger position", x=0.015, fontsize=11, color=MUTED)
    fig.supxlabel("Initial purple-box position", y=0.018, fontsize=11, color=MUTED)
    fig.savefig(root / "expert-distributions.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    render(Path(__file__).resolve().parent)
