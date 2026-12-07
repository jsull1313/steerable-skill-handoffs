"""Full-grid early comparison at a common width and checkpoint for the three rare splits."""

import matplotlib.pyplot as plt
import numpy as np
from design import ROOT, read
from evaluate import DEST, N
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from report import color_scale, load_counts

from plunger_bc.plots.patterns import GAP, SUCCESS


def main():
    w, u = 32, 1_000_000
    design = read(ROOT / "design.json")
    x, y = np.array(design["purple"]), np.array(design["plunger"])
    dx = (x[1] - x[0]) / 2
    dy = (y[1] - y[0]) / 2
    scale, cmap, ticks, _ = color_scale()
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.98, top=0.82, bottom=0.23, wspace=0.095, hspace=0.15)
    fig.text(0.105, 0.95, "How often does the policy place right?", fontsize=23, weight="bold")
    fig.text(
        0.105,
        0.904,
        "Width 32  ·  1,000,000 updates  ·  3,840 starting scenes per policy",
        fontsize=12,
        color="#445367",
    )
    for col, (p, n) in enumerate(N.items()):
        a = load_counts(p, w, u).reshape(len(x), len(y), 3)
        good = a[:, :, 0] + a[:, :, 1]
        direction = np.divide(a[:, :, 1], good, out=np.full(good.shape, np.nan), where=good > 0)
        axes[0, col].set_title(
            f"{['90%', '99%', '99.9%'][col]} right demonstrations\n{n:,} rollouts per scene",
            fontsize=11,
        )
        for row, (field, palette) in enumerate(((scale(direction), cmap), (good / n, SUCCESS))):
            ax = axes[row, col]
            ax.set_facecolor(GAP)
            for band in (np.flatnonzero(x < 0), np.flatnonzero(x > 0)):
                ax.imshow(
                    field[band].T,
                    cmap=palette,
                    vmin=0,
                    vmax=1,
                    aspect="auto",
                    interpolation="nearest",
                    origin="lower",
                    extent=(x[band[0]] - dx, x[band[-1]] + dx, y[0] - dy, y[-1] + dy),
                )
            ax.set_xticks([-0.95, 0, 0.95])
            ax.set_yticks([-0.93, 0, 0.93])
            ax.tick_params(length=2, labelsize=9)
        axes[1, col].set_xlabel("Purple starting position", fontsize=10)
    axes[0, 0].set_ylabel("Direction\nPlunger starting position")
    axes[1, 0].set_ylabel("Success\nPlunger starting position")
    for start, width, palette, ts, labels, title in [
        (
            0.105,
            0.46,
            cmap,
            [t[0] for t in ticks],
            [t[1] for t in ticks],
            "Right among successes · nonlinear scale",
        ),
        (
            0.66,
            0.31,
            SUCCESS,
            [0, 0.5, 0.75, 1],
            ["0%", "50%", "75%", "100%"],
            "Successful placements · linear scale",
        ),
    ]:
        ax = fig.add_axes([start, 0.121, width, 0.018])
        cb = fig.colorbar(
            ScalarMappable(norm=Normalize(0, 1), cmap=palette),
            cax=ax,
            orientation="horizontal",
            ticks=ts,
        )
        cb.ax.set_xticklabels(labels)
        cb.ax.tick_params(labelsize=9, length=2)
        fig.text(start, 0.153, title, fontsize=10, weight="bold")
    fig.text(
        0.105,
        0.045,
        "Gray = excluded purple positions. Slate = zero successes. 100% right means no left placement was observed among successes.",
        fontsize=9,
        color="#445367",
    )
    folder = DEST / "first-figure"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / "three-right-biased-policies.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
