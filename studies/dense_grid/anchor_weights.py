"""Recover the expert side proportions among reset anchors of the constant-50 fit."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from data import collect_cell
from design import SCENES, atomic


def reset_weights(cell):
    # The constant-50 training view uses the first 500 replicate IDs on each side.
    durations = collect_cell(cell, per_side=500)["duration"].reshape(2, 500)
    # Each trajectory has one reset anchor and is picked with equal probability.
    weights = (1.0 / durations).sum(axis=1)
    return *durations.mean(axis=1), weights[1] / weights.sum()


def plot_maps(dest, reset):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from design import X, Y
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    with np.load(dest / "fresh-w128-u250000.npz") as data:
        np.testing.assert_array_equal(data["ids"], np.arange(len(SCENES)))
        outcomes = data["outcomes"]

    def block_sum(values):
        return values.reshape(20, 3, 16, 4).sum(axis=(1, 3)).T

    maps = [
        block_sum(reset) / 12,
        block_sum((outcomes == 1).sum(axis=1)) / block_sum((outcomes >= 0).sum(axis=1)),
    ]
    cmap = LinearSegmentedColormap.from_list("direction", ["#27659e", "#f8f7f0", "#ad3738"])
    norm = Normalize(44, 56)
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.3, 4.5))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.31, wspace=0.12)
    fig.suptitle("Where does the 50/50 split drift?", x=0.06, ha="left", weight="bold")
    titles = ["Expert episodes among reset examples", "Policy outcomes among successful placements"]
    for ax, grid, title in zip(axes, maps, titles, strict=True):
        ax.set_title(title, fontsize=10)
        ax.set_facecolor("#cdd3d9")
        for i, xs in enumerate(np.split(X, 2)):
            dx = xs[1] - xs[0]
            dy = Y[1] - Y[0]
            im = ax.imshow(
                100 * grid[:, i * 10 : (i + 1) * 10],
                origin="lower",
                extent=(xs[0] - dx / 2, xs[-1] + dx / 2, Y[0] - dy / 2, Y[-1] + dy / 2),
                cmap=cmap,
                norm=norm,
                aspect="auto",
                interpolation="nearest",
            )
        ax.set_xlabel("Initial purple box position")
        ax.set_xticks([-0.95, -0.32, 0.32, 0.95])
    axes[0].set_ylabel("Initial plunger position")
    axes[0].set_yticks([-0.93, 0, 0.93])
    fig.colorbar(
        im,
        cax=fig.add_axes([0.36, 0.145, 0.32, 0.027]),
        orientation="horizontal",
        ticks=[44, 47, 50, 53, 56],
        extend="both",
    )
    fig.text(0.34, 0.157, "Right (%)", ha="right", va="center", fontsize=9)
    fig.text(
        0.06,
        0.026,
        "Each tile pools 12 starts. The expert dataset has 500 left and 500 right episodes at every start.\n"
        "Policy panel uses 256 trials per start, width 128 at 250k updates. Gray marks excluded starts.",
        fontsize=8,
    )
    fig.savefig(dest / "reset-anchors-and-policy.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(reset_weights, range(len(SCENES)), chunksize=8))
    left, right, reset = np.array(rows).T
    dest = Path(__file__).resolve().parents[2] / "outputs/dense-grid/constant-splits/success-50"
    atomic(
        dest / "reset-anchor-weights.npz",
        lambda f: np.savez_compressed(
            f,
            mean_left_duration=left,
            mean_right_duration=right,
            reset_right_share=reset,
            purple=[s.purple for s in SCENES],
            plunger=[s.plunger for s in SCENES],
        ),
    )
    plot_maps(dest, reset)
