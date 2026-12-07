"""Build the handoff table with python -m manuscript.clearance_direction_table."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from manuscript.theory_figure import smooth_preference
from plunger_bc.plots.colors import DIRECTION, GAP, INK, MUTED

# The root of (sqrt(pi/k) * erf(sqrt(k)) / 2)**2 = 0.20 on the uniform square.
GAUSSIAN_DECAY = 3.8853987752938943
DIRECTIONS = ("Fair at each start", "90% right", "Smooth preference")
CLEARANCES = ("Uniform 100%", "Uniform 20%", "Gaussian")


def maps(nodes):
    """Evaluate the maps on a square grid in folded reset coordinates."""
    u, v = np.meshgrid(nodes, nodes)
    directions = (np.full_like(u, 0.5), np.full_like(u, 0.9), smooth_preference(0.93 * v))
    clearances = (np.ones_like(u), np.full_like(u, 0.2), np.exp(-GAUSSIAN_DECAY * (u**2 + v**2)))
    return directions, clearances


def scores(clearance, direction, weights):
    left = clearance * (1 - direction)
    right = clearance * direction
    j2, j4 = [np.sum(weights * (1 - 0.5 * ((1 - left) ** n + (1 - right) ** n))) for n in (2, 4)]
    wait = np.sum(weights * 0.5 * (1 / left + 1 / right))
    return j2, j4, wait


def draw_map(fig, rect, field, cmap):
    ax = fig.add_axes(rect, facecolor=GAP)
    for bounds, values in [((-0.95, -0.32), field[:, ::-1]), ((0.32, 0.95), field)]:
        ax.imshow(
            values,
            extent=(*bounds, -0.93, 0.93),
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            vmin=0,
            vmax=1,
        )
    ax.set(xlim=(-0.95, 0.95), xticks=[], yticks=[])
    ax.spines[:].set(color=MUTED, linewidth=0.5)


def plot():
    # The two reflected reset bands carry equal mass and have identical scores.
    nodes, weights = np.polynomial.legendre.leggauss(64)
    area_weights = np.outer(weights, weights) / 4
    directions, clearances = maps(nodes)
    pixel_centers = (np.arange(192) + 0.5) * 2 / 192 - 1
    direction_images, clearance_images = maps(pixel_centers)

    plt.rcParams.update({"text.color": INK, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.1, 3.75))
    columns = (0.436, 0.655, 0.874)
    rows = (0.678, 0.467, 0.256)
    fig.text(0.013, 0.814, "Clearance map", weight="bold", fontsize=10)
    for x, title, field in zip(columns, DIRECTIONS, direction_images, strict=True):
        fig.text(x, 0.982, title, ha="center", va="top", weight="bold", fontsize=10)
        draw_map(fig, [x - 0.075, 0.802, 0.15, 0.114], field, DIRECTION)

    for y, title, field, a in zip(rows, CLEARANCES, clearance_images, clearances, strict=True):
        fig.text(0.090, y + 0.055, title, ha="center", va="bottom", fontsize=9.5)
        draw_map(fig, [0.015, y - 0.081, 0.15, 0.112], field, "YlGn")
        lines = (y + 0.055, y, y - 0.055)
        for line, label in zip(lines, (r"$J_2$", r"$J_4$", r"$\mathbb{E}[T]$"), strict=True):
            fig.text(0.300, line, label, ha="right", va="center", fontsize=10, color=MUTED)
        for x, q in zip(columns, directions, strict=True):
            j2, j4, wait = scores(a, q, area_weights)
            for line, value in zip(lines, (f"{j2:.2%}", f"{j4:.2%}", f"{wait:.2f}"), strict=True):
                fig.text(x, line, value, ha="center", va="center", fontsize=10.5)

    for y in (0.785, 0.573, 0.362, 0.150):
        fig.add_artist(
            Line2D(
                [0.003, 0.985], [y, y], transform=fig.transFigure, color="#99a3aa", linewidth=0.55
            )
        )
    for left, bar_left, label, cmap in [
        (0.015, 0.179, r"Clearance $a(x)$", "YlGn"),
        (0.500, 0.766, r"Right given clearance $q(x)$", DIRECTION),
    ]:
        fig.text(left, 0.082, label, va="center", fontsize=8.8)
        ax = fig.add_axes([bar_left, 0.070, 0.195, 0.026])
        bar = fig.colorbar(
            ScalarMappable(norm=Normalize(0, 1), cmap=cmap),
            cax=ax,
            orientation="horizontal",
            ticks=(0, 0.5, 1),
        )
        bar.ax.set_xticklabels(("0%", "50%", "100%"))
        bar.ax.tick_params(labelsize=7.6, length=2, pad=1.5, colors=MUTED)
        bar.outline.set_linewidth(0.45)

    destination = Path(__file__).resolve().parent / "figures" / "clearance-direction-grid.pdf"
    fig.savefig(destination, bbox_inches="tight", pad_inches=0.035, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plot()
