"""Estimate direction among clears and clearance among all attempts in each valid band."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from plunger_bc.files import atomic
from plunger_bc.plots.colors import DIRECTION, GAP, SUCCESS
from studies.atlas_bc import experts as atlas

NX, NY = 128, 256
# Widths in physical starting coordinates span fine speckles through broad hills.
BANDWIDTHS = (0.006, 0.01, 0.016, 0.025, 0.04, 0.064, 0.1, 0.16, 0.256, 0.41, None)


def fit_band(xy, y, validation, limits):
    """Pick Gaussian kernel width by validation Brier loss, then refit on the full sample."""
    low, high = limits
    x = (xy[:, 0] - low) / (high - low) * NX
    v = (xy[:, 1] + 0.93) / 1.86 * NY
    ix, iy = x.astype(int).clip(0, NX - 1), v.astype(int).clip(0, NY - 1)
    bins = iy * NX + ix
    if not len(y):
        return np.full((NY, NX), np.nan), dict(method="no eligible trials", trials=0)

    def counts(mask):
        def hist(weight):
            return np.bincount(bins[mask], weights=weight, minlength=NX * NY).reshape(NY, NX)

        return hist(y[mask]), hist(None)

    def estimate(hit, total, width):
        mean = hit.sum() / total.sum()
        if width is None:
            return np.full(hit.shape, mean)
        dx = np.subtract.outer(np.arange(NX), np.arange(NX)) * ((high - low) / NX)
        dy = np.subtract.outer(np.arange(NY), np.arange(NY)) * (1.86 / NY)
        kx, ky = np.exp(-0.5 * (dx / width) ** 2), np.exp(-0.5 * (dy / width) ** 2)
        # A half observation at the band mean stabilizes almost empty neighborhoods.
        return ((ky @ hit @ kx + 0.5 * mean) / (ky @ total @ kx + 0.5)).clip(0, 1)

    # Bilinear interpolation on the fitted cell centers for held-out coordinates.
    col = (x[validation] - 0.5).clip(0, NX - 1)
    row = (v[validation] - 0.5).clip(0, NY - 1)
    j, i = row.astype(int), col.astype(int)
    j1, i1 = np.minimum(j + 1, NY - 1), np.minimum(i + 1, NX - 1)
    wy, wx = row - j, col - i
    width, loss = None, None
    if validation.any() and (~validation).any():
        hit, total = counts(~validation)
        for candidate in reversed(BANDWIDTHS):
            grid = estimate(hit, total, candidate)
            pred = (1 - wy) * ((1 - wx) * grid[j, i] + wx * grid[j, i1]) + wy * (
                (1 - wx) * grid[j1, i] + wx * grid[j1, i1]
            )
            score = float(np.mean((pred - y[validation]) ** 2))
            if loss is None or score < loss - 1e-12:
                width, loss = candidate, score
    return estimate(*counts(np.ones(len(y), bool)), width), dict(
        method="constant" if width is None else "Gaussian kernel",
        bandwidth=width,
        validation_brier=loss,
        validation_trials=int(validation.sum()),
        trials=len(y),
    )


def plot(dest, expert, width, step, xy, o, *, variant=None):
    if xy.ndim != 2 or xy.shape[1] != 2 or o.shape != (len(xy),) or not len(o):
        raise ValueError("Supply one continuous (blue, claw) start for each rollout outcome")
    if not np.isin(o, [-1, 0, 1]).all():
        raise ValueError("Outcomes must be -1 (failure), 0 (left), or 1 (right)")
    if not np.all((abs(xy[:, 0]) >= 0.32) & (abs(xy[:, 0]) <= 0.95) & (abs(xy[:, 1]) <= 0.93)):
        raise ValueError("One or more starting coordinates lie outside the feasible bands")
    o = o.astype(np.int8, copy=False)
    blue = np.stack([lo + (np.arange(NX) + 0.5) * (hi - lo) / NX for lo, hi in atlas.BANDS])
    claw = -0.93 + (np.arange(NY) + 0.5) * 1.86 / NY
    fields = {}
    if expert is not None:
        fields["expert"] = np.stack(
            [atlas.right_probability(expert, x, claw[:, None]) for x in blue]
        )
    selected = np.zeros(len(xy), bool)
    selected[np.random.default_rng(871335).permutation(len(xy))[: len(xy) // 5]] = True
    details = {}
    for key, eligible, y in (
        ("direction", o >= 0, o == 1),
        ("clearance", np.ones(len(o), bool), o >= 0),
    ):
        grids, details[key] = [], []
        for limits in atlas.BANDS:
            lo, hi = limits
            take = eligible & (xy[:, 0] >= lo) & (xy[:, 0] <= hi)
            grid, info = fit_band(xy[take], y[take], selected[take], limits)
            grids.append(grid)
            details[key].append(info)
        fields[key] = np.stack(grids)
    atomic(
        dest / "surfaces.npz",
        lambda f: np.savez_compressed(f, blue=blue, claw=claw, validation=selected, **fields),
    )
    panels = 1 + len(fields)
    fig, axes = plt.subplots(1, panels, figsize=(3.7 * panels, 4.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.058, right=0.988, top=0.80, bottom=0.27, wspace=0.14)
    title = "Skill A rollouts" if expert is None else f"{expert:02d}  {atlas.DESIGNS[expert][0]}"
    if width is not None:
        title += f"    ·    width {width:,}"
    if step is not None:
        title += f"    ·    {step:,} updates"
    if variant:
        title += f"    ·    {variant.upper()}    ·    50/50 target"
    fig.suptitle(
        title,
        x=0.055,
        ha="left",
        y=0.97,
        fontsize=16,
    )
    colors = np.array(["#263039", "#285b97", "#b33c39"])
    axes[0].scatter(*xy.T, c=colors[o + 1], s=0.33, alpha=0.66, linewidths=0, rasterized=True)
    axes[0].legend(
        handles=[
            Line2D([], [], color=color, marker="o", markersize=4, lw=0, label=label)
            for color, label in zip(colors, ("Failed", "Left", "Right"), strict=True)
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
        frameon=False,
        fontsize=8,
        columnspacing=0.75,
        handletextpad=0.15,
    )
    for ax, key in zip(axes[1:], fields, strict=True):
        for (lo, hi), grid in zip(atlas.BANDS, fields[key], strict=True):
            im = ax.imshow(
                grid,
                extent=(lo, hi, -0.93, 0.93),
                origin="lower",
                aspect="auto",
                vmin=0,
                vmax=1,
                cmap=SUCCESS if key == "clearance" else DIRECTION,
            )
        pos = ax.get_position()
        bar = fig.colorbar(
            im,
            cax=fig.add_axes([pos.x0, 0.13, pos.width, 0.023]),
            orientation="horizontal",
            ticks=(0, 0.5, 1),
        )
        bar.ax.xaxis.set_major_formatter(PercentFormatter(1))
    labels = {
        "expert": "Expert right probability",
        "direction": "Fitted right given clear",
        "clearance": "Fitted clearance",
    }
    titles = [f"{len(o):,} rollout outcomes", *(labels[key] for key in fields)]
    for ax, title in zip(axes, titles, strict=True):
        ax.set(
            title=title,
            xlim=(-0.95, 0.95),
            ylim=(-0.93, 0.93),
            xticks=(-0.95, -0.32, 0.32, 0.95),
            yticks=(-0.93, 0, 0.93),
        )
        ax.axvspan(-0.32, 0.32, color=GAP, zorder=-1)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Initial claw position")
    fig.text(0.53, 0.018, "Initial blue-block position", ha="center")
    atomic(dest / "rollouts-and-surfaces.png", lambda f: fig.savefig(f, format="png", dpi=195))
    plt.close(fig)
    return details
