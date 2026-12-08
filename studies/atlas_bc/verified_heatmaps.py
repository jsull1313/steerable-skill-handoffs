"""Plot the source law and the two measured policy surfaces for each trial arm."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import FuncNorm, Normalize
from matplotlib.patches import Patch

from plunger_bc.files import read, record
from plunger_bc.plots.colors import DIRECTION, GAP, INK, MUTED, SUCCESS
from studies.atlas_bc.experts import BANDS, DESIGNS, right_probability
from studies.atlas_bc.surfaces import NX, NY
from studies.atlas_bc.verified_report import CASES, METHODS

COLUMNS = (
    "Starting expert",
    "State-based\nupsampling",
    "Adaptive weights\nonly",
    "Verified splices\n+ upsampling",
    "Verified splices\n+ adaptive weights",
)
PROB = np.array([0, 0.5, 0.80, 0.95, 0.99, 1.0])
SHADES = np.array([0, 0.17, 0.33, 0.52, 0.77, 1.0])
CLEARANCE_NORM = FuncNorm(
    (lambda p: np.interp(p, PROB, SHADES), lambda c: np.interp(c, SHADES, PROB)), 0, 1
)


def measured(xy, outcomes, blue, claw):
    assert outcomes.shape == (len(xy), 256) and np.isin(outcomes, [-1, 0, 1]).all()
    right = (outcomes == 1).sum(axis=1)
    clear = (outcomes >= 0).sum(axis=1)
    directions, clearances = [], []
    # A common spatial resolution makes differences across arms directly comparable.
    for x, (lo, hi) in zip(blue, BANDS, strict=True):
        take = (xy[:, 0] >= lo) & (xy[:, 0] <= hi)
        dx = (x[:, None] - xy[take, 0]) / (0.06 * (hi - lo))
        dy = (claw[:, None] - xy[take, 1]) / (0.06 * 1.86)
        kx, ky = np.exp(-0.5 * dx**2), np.exp(-0.5 * dy**2)
        clears = (ky * clear[take]) @ kx.T
        attempts = outcomes.shape[1] * (ky @ kx.T)
        directions.append(((ky * right[take]) @ kx.T / clears).clip(0, 1))
        clearances.append((clears / attempts).clip(0, 1))
    return dict(direction=np.stack(directions), clearance=np.stack(clearances))


def draw(root, expert, count):
    folder = root / f"e{expert:02d}"
    source = read(folder / "acquisition.json")
    blue = np.array([lo + (np.arange(NX) + 0.5) * (hi - lo) / NX for lo, hi in BANDS])
    claw = -0.93 + (np.arange(NY) + 0.5) * 1.86 / NY
    q = np.stack([right_probability(expert, x, claw[:, None]) for x in blue])
    source_j4 = np.mean(1 - 0.5 * (q**4 + (1 - q) ** 4))
    maps = {"source": dict(direction=q, clearance=np.ones_like(q))}
    metrics = {"source": dict(J4=source_j4, clearance=1)}
    outcomes = {}
    for key, _ in METHODS[1:]:
        result = read(folder / key / "result.json")
        with np.load(folder / key / "heldout.npz") as trials:
            if not outcomes:
                xy = trials["starts"]
                outcomes["control"] = trials["control"]
                metrics["control"] = result["baseline"]
            np.testing.assert_array_equal(xy, trials["starts"])
            np.testing.assert_array_equal(outcomes["control"], trials["control"])
            outcomes[key] = trials["outcomes"]
            metrics[key] = result["trained"]
    for key, arr in outcomes.items():
        maps[key] = measured(xy, arr, blue, claw)
        assert np.isclose(metrics[key]["clearance"], np.mean(arr >= 0))

    fig = plt.figure(figsize=(13.4, 6.55), facecolor="white")
    fig.text(
        0.016, 0.93, f"{DESIGNS[expert][0]}  ·  expert {expert:02d}", fontsize=21, weight="bold"
    )
    fig.text(
        0.016,
        0.879,
        f"{count:,} demonstrations ({source['left']:,} left, {count - source['left']:,} right)"
        "     ·     Uniform starting layouts     ·     200,000 updates per learned policy",
        fontsize=11,
        color=MUTED,
    )
    panels = fig.add_gridspec(
        2, 5, left=0.13, right=0.986, top=0.744, bottom=0.26, wspace=0.15, hspace=0.41
    )
    for col, ((key, fields), label) in enumerate(zip(maps.items(), COLUMNS, strict=True)):
        for row, (field, palette, norm) in enumerate(
            (("direction", DIRECTION, Normalize(0, 1)), ("clearance", SUCCESS, CLEARANCE_NORM))
        ):
            ax = fig.add_subplot(panels[row, col], facecolor=GAP)
            for (lo, hi), grid in zip(BANDS, fields[field], strict=True):
                ax.imshow(
                    grid,
                    extent=(lo, hi, -0.93, 0.93),
                    cmap=palette,
                    norm=norm,
                    origin="lower",
                    interpolation="nearest",
                    aspect="auto",
                )
            ax.set(
                xlim=(-0.95, 0.95),
                ylim=(-0.93, 0.93),
                xticks=[-0.95, 0.95] if row == 1 else [],
                yticks=[-0.93, 0, 0.93] if col == 0 else [],
            )
            ax.tick_params(labelsize=8, colors=MUTED, length=2, pad=2)
            ax.spines[:].set(color="#86919a", linewidth=0.55)
            if row == 0:
                ax.set_title(label, fontsize=11.5, weight="bold", pad=8)
                caption = f"$J_4$  {metrics[key]['J4']:.2%}"
            else:
                ax.get_xticklabels()[0].set_ha("left")
                ax.get_xticklabels()[-1].set_ha("right")
                caption = f"Mean clearance  {metrics[key]['clearance']:.2%}"
            ax.text(
                0.5,
                -0.058 if row == 0 else -0.19,
                caption,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=9,
                color=INK,
            )
            if col == 0:
                fig.text(
                    0.015,
                    (ax.get_position().y0 + ax.get_position().y1) / 2,
                    "Direction\namong clears" if row == 0 else "Clearance\nall attempts",
                    fontsize=10.5,
                    weight="bold",
                    va="center",
                    linespacing=1.35,
                )
    for rect, palette, norm, ticks, labels in (
        (
            [0.13, 0.142, 0.265, 0.015],
            DIRECTION,
            Normalize(0, 1),
            [0, 0.5, 1],
            ["Left only", "50/50", "Right only"],
        ),
        (
            [0.54, 0.142, 0.30, 0.015],
            SUCCESS,
            CLEARANCE_NORM,
            PROB,
            ["0%", "50%", "80%", "95%", "99%", "100%"],
        ),
    ):
        bar = fig.colorbar(
            ScalarMappable(norm=norm, cmap=palette),
            cax=fig.add_axes(rect),
            orientation="horizontal",
            ticks=ticks,
        )
        bar.ax.set_xticklabels(labels)
        bar.ax.tick_params(labelsize=8, length=2)
        bar.outline.set_linewidth(0.6)
    fig.text(0.13, 0.166, "Rightward share among successful clears", fontsize=9, weight="bold")
    fig.text(
        0.54, 0.166, "Probability of clearance  ·  expanded near 100%", fontsize=9, weight="bold"
    )
    fig.legend(
        handles=[Patch(facecolor=GAP, label="Excluded starts")],
        loc="center right",
        bbox_to_anchor=(0.989, 0.15),
        frameon=False,
        fontsize=9,
        handlelength=1,
    )
    fig.text(
        0.016,
        0.073,
        "Initial blue-block position increases to the right. Initial claw position increases upward.",
        fontsize=9.5,
    )
    fig.text(
        0.016,
        0.031,
        "The expert map is exact. Learned maps smooth 256 rollouts at each of 512 held-out starts within each band. All columns use the same color scales.",
        fontsize=9,
        color=MUTED,
    )
    fig.savefig(folder / "policy-heatmaps.png", dpi=175)
    plt.close(fig)
    np.savez_compressed(
        folder / "policy-heatmaps.npz",
        blue=blue,
        claw=claw,
        starts=xy,
        **{
            f"{key}_{field}": grid for key, fields in maps.items() for field, grid in fields.items()
        },
    )
    record(
        folder / "heatmap-fits.json",
        dict(
            estimator="Gaussian-weighted outcome counts within band",
            sigma_fraction_of_band_axis=0.06,
            layouts=len(xy),
            repeats=256,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    plt.rcParams.update({"text.color": INK, "axes.titlecolor": INK})
    for expert_id, size in CASES:
        draw(args.root, expert_id, size)
