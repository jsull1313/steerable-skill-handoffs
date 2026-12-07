"""Draw the analytical right-clearance laws. Run with python -m manuscript.theory_figure."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from plunger_bc.plots.colors import DIRECTION, GAP, INK, MUTED


def smooth_preference(claw_position):
    return 0.5 + 0.4 * np.sin(np.pi * claw_position / 1.86)


def plot():
    candidates = 4
    titles = [
        "B specialist",
        "Fair at each start",
        "Smooth preference",
        "Coarse checkerboard",
        "Fine checkerboard",
    ]
    fig, axes = plt.subplots(1, len(titles), figsize=(8.05, 2.50), sharey=True)
    fig.subplots_adjust(left=0.084, right=0.98, bottom=0.355, top=0.82, wspace=0.15)
    plt.rcParams["pdf.fonttype"] = 42
    for col, (ax, title) in enumerate(zip(axes, titles, strict=True)):
        ax.set_facecolor(GAP)
        band_rates = []
        for low, high in [(-0.95, -0.32), (0.32, 0.95)]:
            if col < 3:
                height = 256
                c = -0.93 + (np.arange(height) + 0.5) * 1.86 / height
                if col == 0:
                    values = np.full(height, float(high < 0))
                elif col == 1:
                    values = np.full(height, 0.5)
                else:
                    values = smooth_preference(c)
                field = values[:, None]
            else:
                cells = 4 if col == 3 else 16
                i, j = np.indices((cells, cells))
                field = (i + j) % 2
            miss_probability = 0.5 * (field**candidates + (1 - field) ** candidates)
            band_rates.append(1 - np.mean(miss_probability))
            ax.imshow(
                field,
                cmap=DIRECTION,
                vmin=0,
                vmax=1,
                extent=(low, high, -0.93, 0.93),
                origin="lower",
                interpolation="nearest",
                aspect="auto",
            )
        ax.set(
            xlim=(-0.95, 0.95), ylim=(-0.93, 0.93), xticks=[-0.95, 0.95], yticks=[-0.93, 0, 0.93]
        )
        ax.set_title(title, fontsize=8.9, color=INK, pad=5)
        ax.tick_params(length=2, pad=2, labelsize=7, colors=MUTED)
        ax.get_xticklabels()[0].set_ha("left")
        ax.get_xticklabels()[-1].set_ha("right")
        ax.spines[:].set(color=MUTED, linewidth=0.55)
        ax.text(
            0.5,
            -0.24,
            f"$J_{{{candidates}}}$ = {np.mean(band_rates):.2%}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8.6,
            color=INK,
        )
    axes[0].set_ylabel("Initial claw, $c$", fontsize=8, color=INK, labelpad=2)
    bar = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=DIRECTION),
        cax=fig.add_axes([0.085, 0.11, 0.34, 0.042]),
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    )
    bar.ax.set_xticklabels(["0 (left)", "0.5", "1 (right)"])
    bar.ax.tick_params(labelsize=7, colors=MUTED, pad=2, length=2)
    bar.outline.set_linewidth(0.5)
    fig.text(
        0.46,
        0.13,
        "Probability of clearing right at a given start",
        va="center",
        color=INK,
        fontsize=9,
    )
    destination = Path(__file__).resolve().parent / "figures" / "theoretical-policy-maps.pdf"
    fig.savefig(destination, bbox_inches="tight", pad_inches=0.045, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plot()
