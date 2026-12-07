"""Create the placement-ratio and sample-count key and the matched sparse expert banks."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from plunger_bc.plots.patterns import GAP, INK, MUTED

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "figures/steerability/coverage-design"
DEST = DESIGN / "masked-distributions"
MAX_COUNT = 1000
SEED = 20261208
B4_LIGHTNESS = (16, 83)


def colors(right_share, total, *, lightness_range=B4_LIGHTNESS):
    """Equal relative luminance for every hue at a given count, black for zero."""
    share, n = np.broadcast_arrays(right_share, total)
    # Choose vivid blue, purple and red. Solve for green in linear sRGB so a
    # change in placement direction leaves the luminance of a cell unchanged.
    red = np.interp(share, [0, 0.5, 1], [0.16, 0.72, 0.995])
    blue = np.interp(share, [0, 0.5, 1], [0.995, 0.98, 0.41])
    red, blue = ((v + 0.055) / 1.055 for v in (red, blue))
    red, blue = red**2.4, blue**2.4
    base_luminance = ((66 + 16) / 116) ** 3
    green = (base_luminance - 0.2126 * red - 0.0722 * blue) / 0.7152
    bright = np.stack((red, green, blue), axis=-1)
    # Equal ratios in the count have equal steps in CIE lightness (L*).
    low, high = lightness_range
    lightness = low + (high - low) * np.log10(np.maximum(n, 1)) / np.log10(MAX_COUNT)
    luminance = ((lightness + 16) / 116) ** 3
    linear = bright * (luminance / base_luminance)[..., None]
    # Above the original palette's lightness, tint toward white in linear sRGB.
    # The tint fraction sets the same target luminance for every hue.
    tint = np.maximum(luminance - base_luminance, 0) / (1 - base_luminance)
    linear = np.where(
        (luminance > base_luminance)[..., None], bright + (1 - bright) * tint[..., None], linear
    )
    rgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.where((n == 0)[..., None], 0.0, rgb)


def render_key(dest):
    fig = plt.figure(figsize=(7.2, 8.3), facecolor="white")
    fig.text(
        0.08, 0.948, "Placement direction and sample count", fontsize=21, weight="bold", color=INK
    )
    fig.text(0.081, 0.906, "B4 color scale for one starting state", fontsize=12.5, color=MUTED)
    side = 5.32
    ax = fig.add_axes([0.164, 0.205, side / 7.2, side / 8.3])
    share = np.linspace(0, 1, 601)
    amount = np.geomspace(1, MAX_COUNT, 601)
    ax.imshow(
        colors(share[None, :], amount[:, None]),
        extent=(0, 1, 0, 3),
        origin="lower",
        interpolation="nearest",
        aspect="auto",
    )
    ticks = [1, 3, 10, 30, 100, 300, 1000]
    ax.set_yticks(np.log10(ticks), [f"{t:,}" for t in ticks])
    ax.set_ylabel("Demonstrations per start", fontsize=12, labelpad=10, color=INK)
    ax.set_xticks(
        [0, 0.25, 0.5, 0.75, 1], ["All left", "25% right", "50/50", "75% right", "All right"]
    )
    ax.tick_params(colors=MUTED, labelsize=10, length=3.5, width=0.7, pad=5)
    ax.add_patch(
        Rectangle(
            (0, -0.02),
            1,
            0.02,
            transform=ax.transAxes,
            facecolor="black",
            edgecolor="none",
            clip_on=False,
        )
    )
    ax.tick_params(axis="x", length=0, pad=12)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for left, label, color in [
        (0.081, "0 demos", "black"),
        (0.286, "1 left", colors(0, 1)),
        (0.461, "1 right", colors(1, 1)),
        (0.655, "Infeasible start", GAP),
    ]:
        fig.add_artist(
            Rectangle(
                (left, 0.096),
                0.038,
                0.033,
                transform=fig.transFigure,
                facecolor=color,
                edgecolor="none",
            )
        )
        fig.text(left + 0.05, 0.112, label, va="center", color=INK, fontsize=10.5)
    fig.text(0.081, 0.045, "Positive counts use a logarithmic scale.", color=MUTED, fontsize=10.5)
    fig.savefig(dest / "color-key.png", dpi=180)
    plt.close(fig)


PARENTS = ("constant-50", "mixed-60-90-clumped")
TITLES = {
    "constant-50": (
        "50/50 expert",
        "The full bank has 500 left and 500 right demonstrations at every start.",
    ),
    "mixed-60-90-clumped": (
        "Clustered 60/40 and 90/10 expert",
        "In the full bank, half the starts are 60% right and half are 90% right.",
    ),
}


def demo_order(cell):
    """Uniform permutation of the original 1,000 left IDs followed by 1,000 right IDs."""
    return np.random.default_rng([SEED, cell]).permutation(2 * MAX_COUNT)


def parent_order(order, nleft, nright):
    """Retain the parent's permitted replicates in random order, using within-start IDs."""
    right = order >= MAX_COUNT
    permitted = (order < nleft) | (right & (order < MAX_COUNT + nright))
    return order[permitted]


def build_banks(mask_path=DESIGN / "count-masks/count-masks.npz"):
    with np.load(ROOT / "studies/coverage_suite/suite-counts.npz") as full:
        x, y = full["purple"], full["plunger"]
        rows = [full["names"].tolist().index(name) for name in PARENTS]
        left, right = full["left"][rows], full["right"][rows]
    with np.load(mask_path) as masks:
        np.testing.assert_array_equal(x, masks["purple"])
        np.testing.assert_array_equal(y, masks["plunger"])
        keys = ["full", *masks["ids"].tolist()]
        titles = ["Full reference", *masks["titles"].tolist()]
        budgets = np.concatenate(
            (np.full((1, len(x), len(y)), MAX_COUNT, dtype=np.int16), masks["counts"])
        )
    assert len(set(keys)) == len(keys) and np.all(left + right == MAX_COUNT)
    if np.any((budgets < 0) | (budgets > MAX_COUNT)):
        raise ValueError("Mask exceeds the available demonstrations")
    right_counts = np.empty((len(PARENTS), *budgets.shape), np.int16)
    for cell, (i, j) in enumerate(np.ndindex(len(x), len(y))):
        order = demo_order(cell)
        for p in range(len(PARENTS)):
            eligible = parent_order(order, left[p, i, j], right[p, i, j])
            cumulative = np.empty(MAX_COUNT + 1, np.int16)
            cumulative[0] = 0
            np.cumsum(eligible >= MAX_COUNT, dtype=np.int16, out=cumulative[1:])
            right_counts[p, :, i, j] = cumulative[budgets[:, i, j]]
    left_counts = budgets[None, ...] - right_counts
    np.testing.assert_array_equal(right_counts[:, 0], right)
    np.testing.assert_array_equal(left_counts[:, 0], left)
    shape = (len(PARENTS) * len(keys), len(x), len(y))
    return dict(
        names=[f"{parent}-{key}" for parent in PARENTS for key in keys],
        parent=np.repeat(PARENTS, len(keys)),
        mask=np.tile(keys, len(PARENTS)),
        mask_title=np.tile(titles, len(PARENTS)),
        left=left_counts.reshape(shape),
        right=right_counts.reshape(shape),
        purple=x,
        plunger=y,
        axis_order=["distribution", "purple", "plunger"],
        sampling_seed=SEED,
        selection="Per-start permutation of archived within-cell IDs, filtered to parent; take first n.",
        numpy_version=np.__version__,
    )


def draw_map(ax, left, right, x, y):
    total = left + right
    share = np.divide(right, total, where=total > 0, out=np.zeros_like(total, dtype=float))
    pixels = colors(share, total)
    dx, dy = (x[1] - x[0]) / 2, (y[1] - y[0]) / 2
    ax.set_facecolor(GAP)
    for band in (x < 0, x > 0):
        coords = x[band]
        extent = (coords[0] - dx, coords[-1] + dx, y[0] - dy, y[-1] + dy)
        ax.imshow(
            pixels[band].swapaxes(0, 1),
            extent=extent,
            origin="lower",
            interpolation="nearest",
            aspect="auto",
        )
    ax.set_xlim(x[0] - dx, x[-1] + dx)
    ax.set_ylim(y[0] - dy, y[-1] + dy)
    ax.set_xticks([x[0], 0, x[-1]], ["−0.95", "0", "0.95"])
    ax.set_yticks([y[0], 0, y[-1]], ["−0.93", "0", "0.93"])
    ax.tick_params(labelsize=8, colors=MUTED, length=2, pad=3)
    for spine in ax.spines.values():
        spine.set_color("#9ca5ac")
        spine.set_linewidth(0.55)


def render_maps(banks, parent, dest):
    title, description = TITLES[parent]
    fig = plt.figure(figsize=(14.0, 12.8), facecolor="white")
    fig.text(0.067, 0.955, title, fontsize=24, weight="bold", color=INK)
    fig.text(0.068, 0.923, description, fontsize=11.5, color=MUTED)
    fig.text(
        0.068,
        0.889,
        "Each cell shows the observed left/right split and the number of retained demonstrations.",
        fontsize=10.5,
        color=MUTED,
    )
    for y0, label, col in [(0.946, "No demonstrations", "black"), (0.916, "Infeasible start", GAP)]:
        fig.add_artist(
            Rectangle((0.658, y0), 0.016, 0.018, transform=fig.transFigure, facecolor=col)
        )
        fig.text(0.681, y0 + 0.009, label, fontsize=9.5, color=INK, va="center")
    key = fig.add_axes([0.829, 0.910, 0.128, 0.062])
    key.imshow(
        colors(np.linspace(0, 1, 201)[None, :], np.geomspace(1, MAX_COUNT, 201)[:, None]),
        origin="lower",
        extent=(0, 1, 0, 3),
        aspect="auto",
        interpolation="nearest",
    )
    key.set_xticks([0, 0.5, 1], ["Left", "50/50", "Right"])
    key.set_yticks([0, 3], ["1", "1,000"])
    key.tick_params(length=2, labelsize=8, pad=2, colors=MUTED)
    for spine in key.spines.values():
        spine.set_visible(False)
    x, y = banks["purple"], banks["plunger"]
    width = 0.263
    height = (
        width * fig.get_figwidth() / fig.get_figheight() * len(y) / (np.ptp(x) / (x[1] - x[0]) + 1)
    )
    for idx, row in enumerate(np.flatnonzero(banks["parent"] == parent)):
        col = 0.067 + 0.32 * (idx % 3)
        bottom = 0.614 - 0.27 * (idx // 3)
        left, right = banks["left"][row], banks["right"][row]
        total = left + right
        label = banks["mask_title"][row]
        mask = banks["mask"][row]
        if mask != "full":
            label = f"{mask}   {label}"
        fig.text(col, bottom + height + 0.032, label, fontsize=13, weight="bold", color=INK)
        pct = 100 * right.sum() / total.sum()
        empty = (total == 0).sum()
        one_sided = ((total > 0) & ((left == 0) | (right == 0))).sum()
        fig.text(
            col,
            bottom + height + 0.012,
            f"{pct:.1f}% right overall  ·  {empty:,} empty  ·  {one_sided:,} one-sided",
            fontsize=8.8,
            color=MUTED,
        )
        ax = fig.add_axes([col, bottom, width, height])
        draw_map(ax, left, right, x, y)
        ax.tick_params(labelleft=idx % 3 == 0, labelbottom=idx // 3 == 2)
    fig.supylabel("Initial plunger position", x=0.012, fontsize=11, color=MUTED)
    fig.supxlabel("Initial purple-box position", y=0.024, fontsize=11, color=MUTED)
    fig.savefig(dest / f"{parent}.png", dpi=160)
    plt.close(fig)


def render_pairs(banks, masks, dest):
    fig = plt.figure(figsize=(10.2, 15.6), facecolor="white")
    fig.text(0.084, 0.964, f"Masks {', '.join(masks[:-1])} and {masks[-1]}",
             fontsize=21, color=INK, weight="bold")
    fig.text(0.085, 0.944, "Retained expert demonstrations per starting state",
             fontsize=11.5, color=MUTED)
    for y, label, color in [(0.969, "No samples", "black"), (0.952, "Infeasible", GAP)]:
        fig.add_artist(Rectangle((0.60, y - 0.006), 0.014, 0.009, transform=fig.transFigure,
                                 facecolor=color, edgecolor="none"))
        fig.text(0.621, y - 0.002, label, fontsize=8.5, color=INK, va="center")
    key = fig.add_axes([0.805, 0.946, 0.132, 0.035])
    key.imshow(colors(np.linspace(0, 1, 201)[None, :], np.geomspace(1, MAX_COUNT, 151)[:, None]),
               origin="lower", extent=(0, 1, 0, 3), aspect="auto")
    key.set_xticks([0, 0.5, 1], ["Left", "50/50", "Right"])
    key.set_yticks([0, 3], ["1", "1,000"])
    key.tick_params(length=0, labelsize=8, pad=2, colors=MUTED)
    for spine in key.spines.values():
        spine.set_visible(False)
    x, y = banks["purple"], banks["plunger"]
    for j, parent in enumerate(PARENTS):
        x0 = 0.085 + j * 0.45
        fig.text(x0, 0.910, TITLES[parent][0], fontsize=14, weight="bold", color=INK)
        for i, mask in enumerate(masks):
            row = banks["names"].tolist().index(f"{parent}-{mask}")
            y0 = 0.685 - 0.216 * i
            if j == 0:
                fig.text(x0, y0 + 0.195, f"{mask}   {banks['mask_title'][row]}", fontsize=12,
                         color=INK, weight="bold")
            ax = fig.add_axes([x0, y0, 0.405, 0.189])
            draw_map(ax, banks["left"][row], banks["right"][row], x, y)
            ax.tick_params(labelleft=j == 0, labelbottom=i == len(masks) - 1)
    fig.supylabel("Initial plunger position", x=0.010, color=MUTED, fontsize=11)
    fig.supxlabel("Initial purple-box position", y=0.009, color=MUTED, fontsize=11)
    fig.savefig(dest / f"paired-{masks.lower()}-B4.png", dpi=165)
    plt.close(fig)


def main(overnight=False):
    dest = DEST if overnight else DEST / "active"
    dest.mkdir(parents=True, exist_ok=True)
    banks = build_banks(DESIGN / "count-masks/overnight-count-masks.npz") if overnight else build_banks()
    np.savez_compressed(dest / "expert-counts.npz", **banks)
    render_key(dest)
    for parent in PARENTS:
        render_maps(banks, parent, dest)
    if overnight:
        for masks in ("BCDE", "FHKL"):
            render_pairs(banks, masks, dest)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overnight", action="store_true", help="Rebuild the original 16-bank study.")
    main(overnight=parser.parse_args().overnight)
