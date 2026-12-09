"""Build draft two's Table 2: python -m manuscript.steerability_score_table."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from manuscript.clearance_direction_table import maps
from plunger_bc.plots.colors import DIRECTION, GAP, INK, MUTED

DIRECTION_NAMES = (
    "Fair at\neach start",
    "90% right",
    "Smooth\npreference",
    "Fine\ncheckerboard",
    "Center-biased\npreference",
)
CLEARANCE_NAMES = ("Uniform 100%", "Uniform 20%", "Gaussian")


def fields(nodes):
    directions, clearances = maps(nodes)
    cells = np.minimum(((nodes + 1) * 8).astype(int), 15)
    checkerboard = np.add.outer(cells, cells) % 2
    # In the negative-blue band the center preference is reversed. For equally
    # likely side requests all three scores are invariant to swapping sides.
    center_bias = np.broadcast_to(
        0.5 + 0.4 * np.cos(np.pi * nodes[:, None] / 2), checkerboard.shape
    )
    return (*directions, checkerboard, center_bias), clearances


def reciprocal_credit(p):
    credit = p.copy()
    interior = (p > 0) & (p < 1)
    credit[interior] = -p[interior] * np.log(p[interior]) / (1 - p[interior])
    return credit


def score_grid(order=64):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    directions, clearances = fields(nodes)
    area = np.outer(weights, weights) / 4
    scores = np.empty((len(clearances), len(directions), 3))
    for i, success in enumerate(clearances):
        for j, right_share in enumerate(directions):
            left, right = success * (1 - right_share), success * right_share
            miss_left, miss_right = (1 - left) ** 4, (1 - right) ** 4
            request = 1 - (miss_left + miss_right) / 2
            reciprocal = (reciprocal_credit(left) + reciprocal_credit(right)) / 2
            both = 1 - miss_left - miss_right + (1 - success) ** 4
            scores[i, j] = [np.sum(area * field) for field in (request, reciprocal, both)]
    return scores


def thumbnail(fig, rect, negative, positive, cmap):
    ax = fig.add_axes(rect, facecolor=GAP)
    for limits, band in zip(((-0.95, -0.32), (0.32, 0.95)), (negative, positive), strict=True):
        ax.imshow(
            band,
            extent=(*limits, -0.93, 0.93),
            cmap=cmap,
            vmin=0,
            vmax=1,
            origin="lower",
            interpolation="nearest",
            aspect="auto",
        )
    ax.set(xlim=(-0.95, 0.95), xticks=[], yticks=[])
    ax.spines[:].set(color=MUTED, linewidth=0.5)


def plot():
    fig = plt.figure(figsize=(7.7, 3.65))
    plt.rcParams.update({"pdf.fonttype": 42, "text.color": INK})
    nodes = (np.arange(192) + 0.5) / 96 - 1
    directions, clearances = fields(nodes)
    scores = score_grid()
    columns = np.linspace(0.30, 0.936, len(directions))
    headings = dict(ha="center", va="center", fontsize=9.6, weight="bold")
    fig.text(0.072, 0.79, "Clearance", **headings)
    fig.text(0.175, 0.79, "Score", **headings)
    for j, (x, title, field) in enumerate(zip(columns, DIRECTION_NAMES, directions, strict=True)):
        fig.text(x, 0.945, title, **headings)
        negative = 1 - field if j == 4 else field
        thumbnail(fig, (x - 0.060, 0.752, 0.120, 0.112), negative, field, DIRECTION)
    for i, (y, title, field) in enumerate(
        zip((0.612, 0.407, 0.202), CLEARANCE_NAMES, clearances, strict=True)
    ):
        fig.text(0.072, y + 0.058, title, fontsize=9.2, ha="center", va="center")
        thumbnail(fig, (0.016, y - 0.080, 0.112, 0.102), field, field, "YlGn")
        for k, label in enumerate((r"$J_4$", r"$\mathbb{E}[1/T_\pi]$", r"$C_4$")):
            line = y + 0.060 * (1 - k)
            fig.text(0.175, line, label, ha="center", va="center", fontsize=9.6)
            for j, x in enumerate(columns):
                value = scores[i, j, k]
                cell = f"{value:.3f}" if k == 1 else f"{max(0, value):.2%}"
                fig.text(x, line, cell, ha="center", va="center", fontsize=10)
    for y in (0.718, 0.509, 0.304, 0.100):
        fig.add_artist(
            Line2D([0.008, 0.997], [y, y], transform=fig.transFigure, color=MUTED, linewidth=0.55)
        )
    for x, label, cmap in (
        (0.015, "Clearance probability", "YlGn"),
        (0.49, "Right given clearance", DIRECTION),
    ):
        fig.text(x, 0.040, label, va="center", fontsize=8.4)
        ax = fig.add_axes((x + 0.175, 0.042, 0.208, 0.023))
        bar = fig.colorbar(
            plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)),
            cax=ax,
            orientation="horizontal",
            ticks=[0, 0.5, 1],
        )
        bar.ax.set_xticklabels(["0%", "50%", "100%"])
        bar.ax.tick_params(labelsize=7.2, pad=1, length=1.5)
        bar.outline.set_linewidth(0.5)
    fig.savefig(
        Path(__file__).parent / "figures/steerability-score-table.pdf",
        bbox_inches="tight",
        pad_inches=0.04,
        dpi=300,
    )
    plt.close(fig)


if __name__ == "__main__":
    plot()
