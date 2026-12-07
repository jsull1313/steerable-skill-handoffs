"""Build the selected sparse count masks and plot their starting-state coverage."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from numpy.lib.stride_tricks import sliding_window_view

from plunger_bc.plots.patterns import GAP, INK, MUTED, panel
from studies.imbalanced_bc.count_masks import (
    LIMIT,
    META,
    SEED,
    count_palette,
    plateau_counts,
    ranked,
)

TITLES = {
    "K2": "More isolated empty starts",
    "K3": "Isolated empty starts, 10 demos elsewhere",
    "L2": "Expanded square holes",
    "L3": "Expanded square holes, 10 demos elsewhere",
    "F2": "Smooth valleys with 35% empty",
    "F3": "Smooth valleys with 60% empty",
}


def expand_squares(original):
    """Grow each existing square while keeping it inside its feasible band."""
    holes = original == 0
    upper = np.pad(holes[:-1], ((1, 0), (0, 0)))
    left = np.pad(holes[:, :-1], ((0, 0), (1, 0)))
    corners = np.argwhere(holes & ~upper & ~left)
    grown = holes.copy()
    for i, j in corners:
        side = 0
        while i + side < len(holes) and holes[i + side, j]:
            side += 1
        new_side = {2: 3, 3: 4, 4: 5, 5: 6, 6: 9}[side]
        grown[i : i + side, j : j + side] = False
        # Prefer the closest center subject to containing the old square and no overlap.
        positions = [
            (a, b)
            for a in range(max(0, i + side - new_side), min(i, holes.shape[0] - new_side) + 1)
            for b in range(max(0, j + side - new_side), min(j, holes.shape[1] - new_side) + 1)
            if not grown[a : a + new_side, b : b + new_side].any()
        ]
        if not positions:
            raise ValueError(f"Cannot expand the square at {(i, j)} to {new_side} cells per side")
        a, b = min(
            positions,
            key=lambda p: (
                (2 * (p[0] - i) + new_side - side) ** 2 + (2 * (p[1] - j) + new_side - side) ** 2
            ),
        )
        grown[a : a + new_side, b : b + new_side] = True
    return grown


def add_isolated_holes(original, target, rng):
    holes = original == 0
    available = ~sliding_window_view(np.pad(holes, 1), (3, 3)).any(axis=(-2, -1))
    available[[0, -1], :] = False
    available[:, [0, -1]] = False
    remaining = target - holes.sum()
    for i, j in rng.permutation(np.argwhere(available)):
        if remaining == 0:
            break
        if available[i, j]:
            holes[i, j] = True
            available[i - 1 : i + 2, j - 1 : j + 2] = False
            remaining -= 1
    if remaining:
        raise ValueError("Cannot match the square mask with isolated holes")
    return holes


def make_comparison_masks(original, x):
    masks = {k: original[k] for k in "CDFHKL"}
    masks.update({k: np.empty_like(original["K"]) for k in TITLES})
    for index, band in enumerate((x < 0, x > 0)):
        squares = expand_squares(original["L"][band])
        isolated = add_isolated_holes(
            original["K"][band], squares.sum(), np.random.default_rng([SEED, index, 2])
        )
        for key, holes in (("K", isolated), ("L", squares)):
            masks[key + "2"][band] = np.where(holes, 0, LIMIT)
            masks[key + "3"][band] = np.where(holes, 0, 10)
        valley = original["F"][band]
        for key, fraction in (("F2", 0.35), ("F3", 0.60)):
            masks[key][band] = ranked(plateau_counts(valley.size, fraction), valley)
    return masks


def scattered_islands(original, x):
    """Place 16 separated islands per feasible band, independently of the expert outcomes."""
    counts = np.zeros_like(original)
    for index, band in enumerate((x < 0, x > 0)):
        field = counts[band]
        blocked = np.zeros(field.shape, dtype=bool)
        rng = np.random.default_rng([SEED, index, 13])
        for side in [3] * 4 + [2] * 6 + [1] * 6:
            occupied = sliding_window_view(blocked, (side, side)).any(axis=(-2, -1))
            candidates = np.argwhere(~occupied)
            if not len(candidates):
                raise ValueError("There is no room left for a separated island")
            i, j = candidates[rng.integers(len(candidates))]
            field[i : i + side, j : j + side] = LIMIT
            # Keep at least three empty cells between islands, including along diagonals.
            blocked[max(0, i - 3) : i + side + 3, max(0, j - 3) : j + side + 3] = True
        counts[band] = field
    return counts


def make_active_masks(original, x):
    previous = make_comparison_masks(original, x)
    selected = {key: previous[key] for key in ("C", "D", "F3", "H", "K3", "L3")}
    selected["M"] = scattered_islands(original["K"], x)
    return selected


def plot_islands(counts, x, y, dest):
    fig = plt.figure(figsize=(9.6, 8.0), facecolor="white")
    fig.text(
        0.13,
        0.935,
        "Mask M  ·  Scattered demonstration islands",
        fontsize=19,
        weight="bold",
        color=INK,
    )
    observed = np.count_nonzero(counts)
    fig.text(
        0.13,
        0.892,
        f"{observed:,} observed starts   ·   {counts.size - observed:,} empty   ·   "
        f"{100 * observed / counts.size:.1f}% coverage",
        fontsize=12,
        color=MUTED,
    )
    cmap = count_palette()
    for left, color, caption in [
        (0.13, cmap(1.0), "1,000 demonstrations"),
        (0.465, "black", "Zero demonstrations"),
        (0.755, GAP, "Infeasible start"),
    ]:
        fig.add_artist(
            Rectangle((left, 0.833), 0.021, 0.023, facecolor=color, transform=fig.transFigure)
        )
        fig.text(left + 0.033, 0.845, caption, fontsize=10, color=INK, va="center")
    left, width, bottom = 0.13, 0.803, 0.105
    height = (
        width * fig.get_figwidth() / fig.get_figheight() * len(y) / (np.ptp(x) / (x[1] - x[0]) + 1)
    )
    panel(
        fig,
        [left, bottom, width, height],
        (counts.astype(float) - 1) / (LIMIT - 1),
        x,
        y,
        cmap,
        xticks=True,
        yticks=True,
    )
    fig.text(
        0.048,
        bottom + height / 2,
        "Initial plunger position",
        rotation=90,
        color=MUTED,
        fontsize=11,
        va="center",
    )
    fig.text(
        left + width / 2,
        0.035,
        "Initial purple-box position",
        color=MUTED,
        fontsize=11,
        ha="center",
    )
    fig.savefig(dest / "M-scattered-islands.png", dpi=180)
    plt.close(fig)


def compare_levels(masks, x, y, dest):
    fig = plt.figure(figsize=(13.4, 11.75), facecolor="white")
    fig.text(0.072, 0.951, "Harder starting-state masks", fontsize=24, weight="bold", color=INK)
    fig.text(
        0.073,
        0.919,
        "Retained demonstrations across 3,840 feasible starts",
        fontsize=12,
        color=MUTED,
    )
    cmap = count_palette()
    fig.text(0.641, 0.963, "Demonstrations per start", fontsize=10.5, weight="bold", color=INK)
    axis = fig.add_axes((0.642, 0.936, 0.30, 0.014))
    bar = fig.colorbar(
        ScalarMappable(norm=Normalize(1, LIMIT), cmap=cmap),
        cax=axis,
        orientation="horizontal",
        ticks=[1, 250, 500, 750, 1000],
    )
    bar.ax.set_xticklabels(["1", "250", "500", "750", "1,000"])
    bar.ax.tick_params(labelsize=8.5, colors=MUTED, length=2)
    bar.outline.set_visible(False)
    for xx, color, text in [(0.642, "black", "Zero demos"), (0.797, GAP, "Infeasible start")]:
        fig.add_artist(
            Rectangle((xx, 0.892), 0.016, 0.015, transform=fig.transFigure, facecolor=color)
        )
        fig.text(xx + 0.021, 0.899, text, fontsize=9.3, va="center", color=INK)
    width = 0.258
    height = (
        width * fig.get_figwidth() / fig.get_figheight() * len(y) / (np.ptp(x) / (x[1] - x[0]) + 1)
    )
    for col, (family, heading) in enumerate(
        [("K", "Isolated holes"), ("L", "Square holes"), ("F", "Smooth valleys")]
    ):
        xx = 0.074 + 0.322 * col
        fig.text(xx, 0.853, heading, fontsize=16, weight="bold", color=INK)
        for row, suffix in enumerate(("", "2", "3")):
            key = family + suffix
            field = masks[key]
            yy = (0.581, 0.318, 0.055)[row]
            empty = (field == 0).sum()
            fig.text(
                xx,
                yy + height + 0.034,
                f"{key}   ·   {empty:,} empty ({100 * empty / field.size:.1f}%)",
                color=INK,
                fontsize=11.8,
                weight="bold",
            )
            if family == "F":
                caption = "Smooth counts up to 1,000"
            else:
                caption = f"{field.max():,} at every observed start"
            fig.text(xx, yy + height + 0.013, caption, fontsize=10.2, color=MUTED)
            panel(
                fig,
                [xx, yy, width, height],
                (field.astype(float) - 1) / (LIMIT - 1),
                x,
                y,
                cmap,
                xticks=row == 2,
                yticks=col == 0,
            )
    fig.text(
        0.020,
        0.45,
        "Initial plunger position",
        fontsize=10.5,
        rotation=90,
        va="center",
        color=MUTED,
    )
    fig.text(0.523, 0.010, "Initial purple-box position", fontsize=10.5, ha="center", color=MUTED)
    fig.savefig(dest / "harder-KLF.png", dpi=175)
    plt.close(fig)


def write_active(original, x, y, dest):
    masks = make_active_masks(original, x)
    titles = (
        {k: title for k, (title, _) in META.items()}
        | TITLES
        | {"M": "Scattered demonstration islands"}
    )
    np.savez_compressed(
        dest / "count-masks.npz",
        ids=list(masks),
        titles=[titles[k] for k in masks],
        counts=np.stack(list(masks.values())),
        purple=x,
        plunger=y,
        axis_order=["mask", "purple", "plunger"],
        seed=SEED,
    )
    plot_islands(masks["M"], x, y, dest)
