"""Build Figure 3 of draft two with python -m manuscript.claw_handoff_surfaces."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from manuscript.clearance_direction_table import GAUSSIAN_DECAY
from manuscript.theory_figure import smooth_preference
from plunger_bc.plots.colors import DIRECTION, GAP
from studies.atlas_bc.experts import BANDS

HERE = Path(__file__).resolve().parent


def plot():
    plt.rcParams.update({"font.size": 9.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.55), sharey=True)
    fig.subplots_adjust(left=0.096, right=0.98, bottom=0.36, top=0.88, wspace=0.16)
    # Cell centers in each admissible rectangle, normalized to [-1, 1].
    nodes = -1 + (np.arange(501) + 0.5) * 2 / 501
    u, v = np.meshgrid(nodes, nodes)
    right_share = smooth_preference(0.93 * v)
    success = np.exp(-GAUSSIAN_DECAY * (u**2 + v**2))
    panels = (
        (right_share, "Right among successful clears", DIRECTION),
        (success, "Success on all attempts", "YlGn"),
    )
    for ax, (field, title, cmap) in zip(axes, panels, strict=True):
        ax.set_facecolor(GAP)
        for low, high in BANDS:
            image = ax.imshow(
                field,
                extent=(low, high, -0.93, 0.93),
                origin="lower",
                aspect="auto",
                interpolation="nearest",
                cmap=cmap,
                vmin=0,
                vmax=1,
            )
        ax.set(
            xlim=(-0.95, 0.95),
            xlabel="Initial blue position, $b$",
            title=title,
            xticks=[-0.95, -0.32, 0.32, 0.95],
            yticks=[-0.93, 0, 0.93],
        )
        ax.tick_params(length=2, pad=2)
        rect = ax.get_position()
        legend = fig.add_axes((rect.x0 + 0.01, 0.12, rect.width - 0.02, 0.045))
        bar = fig.colorbar(
            image,
            cax=legend,
            orientation="horizontal",
            ticks=[0, 0.5, 1],
            format=PercentFormatter(1, decimals=0),
        )
        bar.ax.minorticks_off()
        bar.ax.tick_params(length=2, pad=2, labelsize=8)
    axes[0].set_ylabel("Initial claw position, $c$")
    fig.savefig(
        HERE / "figures/claw-handoff-surfaces.pdf", bbox_inches="tight", pad_inches=0.05, dpi=300
    )
    plt.close(fig)


if __name__ == "__main__":
    plot()
