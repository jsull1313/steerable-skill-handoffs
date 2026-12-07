"""Generate the archived overnight count masks and the current mask selection."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

from plunger_bc.plots.patterns import GAP, INK, MUTED, panel

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "figures/steerability/coverage-design/count-masks"
SEED = 20261207
LIMIT = 1000
META = {
    "B": ("Uniform 0–1,000", "Each start draws an integer independently from 0 to 1,000."),
    "C": (
        "Random counts with empty starts",
        "10% empty, 10% full, with other counts spread from 1 to 999.",
    ),
    "D": ("Mostly small counts", "Log-uniform draws favor starts with just a few demonstrations."),
    "E": ("Smooth hills, positive valleys", "Positive counts from 1 to 1,000 form rolling hills."),
    "F": ("Smooth hills with dead zones", "The counts from C, with empty valleys and full peaks."),
    "H": ("Larger dead zones", "Broad valleys leave 25% of starts empty and 10% full."),
    "K": ("360 isolated empty starts", "Each empty cell is surrounded by observed starts."),
    "L": (
        "360 empty starts in squares",
        "Twenty scattered squares, four of each size from 2 × 2 to 6 × 6.",
    ),
}
SHEETS = (
    ("random-counts", "Random counts per starting state", "BCD"),
    ("smooth-counts", "Smooth variation in demonstration counts", "EFH"),
    ("empty-regions", "Empty starts on an otherwise full grid", "KL"),
)


def ranked(values, field):
    """Assign the smallest counts to the lowest values of a continuous field."""
    result = np.empty(field.size, dtype=np.int16)
    result[np.argsort(field, axis=None, kind="stable")] = np.sort(values, axis=None)
    return result.reshape(field.shape)


def smooth(noise, x, y, sigma):
    def kernel(axis):
        weight = np.exp(-0.5 * ((axis[:, None] - axis) / sigma) ** 2)
        return weight / weight.sum(axis=1, keepdims=True)

    return kernel(x) @ noise @ kernel(y).T


def plateau_counts(size, empty_fraction):
    empty, full = round(size * empty_fraction), round(size * 0.10)
    middle = np.rint(np.linspace(1, LIMIT - 1, size - empty - full))
    return np.r_[np.zeros(empty), middle, np.full(full, LIMIT)].astype(np.int16)


def hole_mask(shape, sizes, rng):
    """Place holes with at least one observed cell separating them."""
    counts = np.full(shape, LIMIT, np.int16)
    for size in sizes:
        while True:
            i, j = rng.integers(1, np.asarray(shape) - size)
            neighborhood = counts[i - 1 : i + size + 1, j - 1 : j + size + 1]
            if np.all(neighborhood):
                counts[i : i + size, j : j + size] = 0
                break
    return counts


def make_overnight_masks(x, y):
    rng = np.random.default_rng(SEED)
    unit = rng.random((len(x), len(y)))
    masks = {key: np.empty(unit.shape, np.int16) for key in META}
    masks["B"][:] = ((LIMIT + 1) * unit).astype(int)
    masks["D"][:] = np.exp(np.log(LIMIT + 1) * unit).astype(int)
    for band in (x < 0, x > 0):
        local = unit[band]
        noise = rng.standard_normal(local.shape)
        medium = smooth(noise, x[band], y, 0.07)
        broad = smooth(noise, x[band], y, 0.155)
        profile = plateau_counts(local.size, 0.10)
        masks["C"][band] = ranked(profile, local)
        masks["E"][band] = ranked(1 + (LIMIT * local).astype(int), medium)
        masks["F"][band] = ranked(profile, medium)
        masks["H"][band] = ranked(plateau_counts(local.size, 0.25), broad)
        masks["K"][band] = hole_mask(local.shape, [1] * 180, rng)
        masks["L"][band] = hole_mask(local.shape, [6, 5, 4, 3, 2] * 2, rng)
    return masks


def count_palette():
    return LinearSegmentedColormap.from_list(
        "counts", ["#fff1a3", "#c6e8a8", "#80d1b7", "#44aab4", "#236ca0"], N=1000
    ).with_extremes(under="#000000")


def render(slug, title, keys, masks, x, y, dest):
    cmap = count_palette()
    sheet_height = 6.37 if len(keys) == 2 else 10.6
    fig = plt.figure(figsize=(10.7, sheet_height), facecolor="white")

    def y_from_top(y):
        return 1 - (1 - y) * 10.6 / sheet_height

    fig.text(0.083, y_from_top(0.95), title, fontsize=22, weight="bold", color=INK)
    fig.text(
        0.084,
        y_from_top(0.913),
        "Demonstrations retained per feasible starting state",
        fontsize=11,
        color=MUTED,
    )
    cax = fig.add_axes((0.084, y_from_top(0.863), 0.39, 0.018 * 10.6 / sheet_height))
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(1, LIMIT), cmap=cmap),
        cax=cax,
        orientation="horizontal",
        ticks=[1, 250, 500, 750, 1000],
    )
    cb.ax.set_xticklabels(["1", "250", "500", "750", "1,000"])
    cb.ax.tick_params(labelsize=9, colors=MUTED, length=2)
    cb.outline.set_visible(False)
    for pos, color, label in (
        (0.55, "#000000", "0 demonstrations"),
        (0.76, GAP, "Infeasible start"),
    ):
        fig.add_artist(
            Rectangle(
                (pos, y_from_top(0.861)),
                0.019,
                0.022 * 10.6 / sheet_height,
                transform=fig.transFigure,
                color=color,
            )
        )
        fig.text(pos + 0.027, y_from_top(0.872), label, fontsize=10.5, color=INK, va="center")
    # Give every feasible grid cell equal height and width on the page.
    width = 0.399
    columns_including_gap = np.ptp(x) / (x[1] - x[0]) + 1
    height = width * fig.get_figwidth() / fig.get_figheight() * len(y) / columns_including_gap
    for idx, key in enumerate(keys):
        left = (0.084, 0.555)[idx % 2]
        if len(keys) == 3 and idx == 2:
            left = (0.084 + 0.555) / 2
        bottom = y_from_top((0.473, 0.074)[idx // 2])
        field = masks[key]
        heading, caption = META[key]
        fig.text(
            left,
            bottom + height + 0.061 * 10.6 / sheet_height,
            f"{key}   {heading}",
            fontsize=13.5,
            color=INK,
            weight="bold",
        )
        fig.text(
            left, bottom + height + 0.036 * 10.6 / sheet_height, caption, fontsize=9.5, color=MUTED
        )
        empty = int((field == 0).sum())
        fig.text(
            left,
            bottom + height + 0.014 * 10.6 / sheet_height,
            f"{empty:,} empty  ·  {field.mean():,.1f} demos/start on average",
            fontsize=9.2,
            color=MUTED,
        )
        panel(
            fig,
            [left, bottom, width, height],
            (field.astype(float) - 1) / (LIMIT - 1),
            x,
            y,
            cmap,
            xticks=True,
            yticks=True,
        )
    fig.supylabel("Initial plunger position", x=0.012, fontsize=11, color=MUTED)
    fig.supxlabel(
        "Initial purple-box position", y=0.023 * 10.6 / sheet_height, fontsize=11, color=MUTED
    )
    fig.savefig(dest / f"{slug}.png", dpi=180)
    plt.close(fig)


def overview(masks, x, y, dest):
    fig = plt.figure(figsize=(15.8, 7.95), facecolor="white")
    cmap = count_palette()
    fig.text(
        0.059,
        0.924,
        "Demonstration counts by starting state",
        fontsize=23,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.060,
        0.879,
        "Each mask applies to both expert distributions across 3,840 feasible starts.",
        fontsize=11.5,
        color=MUTED,
    )
    cax = fig.add_axes([0.642, 0.911, 0.312, 0.022])
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(1, LIMIT), cmap=cmap),
        cax=cax,
        orientation="horizontal",
        ticks=[1, 250, 500, 750, 1000],
    )
    cb.ax.set_xticklabels(["1", "250", "500", "750", "1,000"])
    cb.ax.tick_params(labelsize=9, length=2, colors=MUTED)
    cb.outline.set_visible(False)
    fig.text(0.642, 0.950, "Demonstrations per start", fontsize=10, weight="bold", color=INK)
    for xpos, color, text in [
        (0.642, "black", "Zero demonstrations"),
        (0.81, GAP, "Infeasible start"),
    ]:
        fig.add_artist(
            Rectangle(
                (xpos, 0.844),
                0.012,
                0.019,
                transform=fig.transFigure,
                facecolor=color,
                edgecolor="none",
            )
        )
        fig.text(xpos + 0.018, 0.854, text, color=INK, fontsize=9.5, va="center")
    width = 0.207
    height = (
        width * fig.get_figwidth() / fig.get_figheight() * len(y) / (np.ptp(x) / (x[1] - x[0]) + 1)
    )
    titles = {
        "B": "Uniform random counts",
        "C": "Scattered empty starts",
        "D": "Mostly small counts",
        "K": "Isolated empty starts",
        "E": "Smooth hills, positive valleys",
        "F": "Smooth hills, empty valleys",
        "H": "Larger empty regions",
        "L": "Empty squares",
    }
    for idx, key in enumerate("BCDKEFHL"):
        row, col = divmod(idx, 4)
        x0, y0 = 0.060 + col * 0.234, (0.481, 0.077)[row]
        counts = masks[key]
        fig.text(
            x0,
            y0 + height + 0.042,
            f"{key}   {titles[key]}",
            fontsize=12.8,
            weight="bold",
            color=INK,
        )
        fig.text(
            x0,
            y0 + height + 0.013,
            f"{int((counts == 0).sum()):,} empty   ·   {counts.mean():,.1f} demos/start on average",
            fontsize=9.2,
            color=MUTED,
        )
        panel(
            fig,
            [x0, y0, width, height],
            (counts.astype(float) - 1) / (LIMIT - 1),
            x,
            y,
            cmap,
            xticks=row == 1,
            yticks=col == 0,
        )
    fig.text(
        0.020,
        0.427,
        "Initial plunger position",
        fontsize=10.5,
        rotation=90,
        va="center",
        color=MUTED,
    )
    fig.text(0.513, 0.015, "Initial purple-box position", fontsize=10.5, ha="center", color=MUTED)
    fig.savefig(dest / "all-eight-masks.png", dpi=180)
    plt.close(fig)


def main():
    from studies.imbalanced_bc.harder_masks import write_active

    source = ROOT / "studies/coverage_suite/suite-counts.npz"
    with np.load(source) as d:
        x, y = d["purple"], d["plunger"]
    masks = make_overnight_masks(x, y)
    DEST.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        DEST / "overnight-count-masks.npz",
        ids=list(masks),
        titles=[m[0] for m in META.values()],
        counts=np.stack(list(masks.values())),
        purple=x,
        plunger=y,
        axis_order=["mask", "purple", "plunger"],
        seed=SEED,
    )
    write_active(masks, x, y, DEST)
    overview(masks, x, y, DEST)
    for slug, title, keys in SHEETS:
        render(slug, title, keys, masks, x, y, DEST)


if __name__ == "__main__":
    main()
