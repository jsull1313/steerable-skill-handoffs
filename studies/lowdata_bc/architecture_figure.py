"""Compare the source, the observed 100-demo bank and six vanilla clones at the same update."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from plunger_bc.files import digest, read, record
from plunger_bc.plots.colors import DIRECTION, GAP, INK, MUTED
from studies.atlas_bc.experts import BANDS, right_probability
from studies.atlas_bc.surfaces import fit_band
from studies.lowdata_bc.design import ARCHITECTURES, SIZES, SURFACE_STARTS, WIDTHS

EXPERTS = {
    1: ("50/50 everywhere", "50% right at every start"),
    2: ("90% right everywhere", "90% right at every start"),
    3: ("90% B-compatible", "90% right if blue starts left, 10% otherwise"),
    5: ("Claw-position ramp", "10% to 90% right across claw positions"),
    4: ("100% B-compatible", "Always clears away from the blue block"),
}
LABELS = {"mlp": "MLP", "ddpm-act": "DDPM-ACT", "temporal-unet": "Temporal U-Net"}
STEP = 25000
REP = 0


def load_comparison(bank, expert):
    sampling = bank / "sampling.npz"
    signature = digest(sampling)
    assert signature == read(bank / "design.json")["sampling_sha256"]
    xy = np.load(bank / "original/scene.npy")
    side = np.load(bank / "original/side.npy")
    ids = np.load(bank / "original/source_ids.npy")
    assert xy.shape == (100, 2) and side.shape == (100,) and side.dtype == bool
    with np.load(sampling) as sample:
        np.testing.assert_array_equal(sample["right"], side)
        np.testing.assert_array_equal(sample["ids"], ids)
        np.testing.assert_allclose(sample["plain"], 0.01)
        layouts = sample["layouts"]
    assert len(np.unique(layouts)) == 100
    selected = np.zeros(100, bool)
    selected[np.random.default_rng(871335).permutation(100)[:20]] = True
    empirical, fit_info = [], []
    for limits in BANDS:
        keep = (xy[:, 0] >= limits[0]) & (xy[:, 0] <= limits[1])
        grid, info = fit_band(xy[keep], side[keep], selected[keep], limits)
        empirical.append(grid)
        fit_info.append(info)

    policies = {}
    source = None
    for architecture in ARCHITECTURES:
        for i, size in enumerate(SIZES):
            folder = bank / "fits/plain" / f"{architecture}-{size}" / f"u{STEP}"
            metrics = read(folder / "metrics.json")
            assert (
                metrics["expert"],
                metrics["method"],
                metrics["originals"],
                metrics["replicate"],
                metrics["updates"],
                metrics["architecture"],
                metrics["width"],
            ) == (expert, "plain", 100, REP, STEP, architecture, WIDTHS[architecture][i])
            assert (
                metrics["surface_trials"] == SURFACE_STARTS
                and metrics["sampling_sha256"] == signature
            )
            with np.load(folder / "surfaces.npz") as z:
                reference = np.stack(
                    [right_probability(expert, x, z["claw"][:, None]) for x in z["blue"]]
                )
                np.testing.assert_allclose(reference, z["expert"])
                grid = z["direction"]
            if source is None:
                source = reference
            else:
                np.testing.assert_array_equal(source, reference)
            assert grid.shape == source.shape and np.all(np.isfinite(grid))
            policies[architecture, size] = grid, metrics["surface_scores"]["success"]
    return xy, side, layouts, source, np.stack(empirical), fit_info, policies


def draw_field(ax, field):
    for band, (lo, hi) in enumerate(BANDS):
        ax.imshow(
            field[band],
            extent=(lo, hi, -0.93, 0.93),
            origin="lower",
            aspect="auto",
            cmap=DIRECTION,
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )


def map_error(field, source):
    return float(100 * np.sqrt(np.mean((field - source) ** 2)))


def render(out, expert, xy, side, source, empirical, policies):
    name, rule = EXPERTS[expert]
    fig, axes = plt.subplots(3, 3, figsize=(10.6, 7.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.169, right=0.975, top=0.811, bottom=0.222, hspace=0.78, wspace=0.17)
    fig.text(0.043, 0.947, name, fontsize=23, weight="bold", ha="left", color=INK)
    fig.text(
        0.043,
        0.898,
        "100 expert demonstrations  ·  First dataset  ·  Vanilla behavior cloning at 25,000 updates",
        fontsize=11.4,
        color=MUTED,
    )
    for row in range(3):
        for col in range(3):
            ax = axes[row, col]
            ax.set(xlim=(-0.95, 0.95), ylim=(-0.93, 0.93), facecolor="#f3f4f4")
            ax.axvspan(-0.32, 0.32, color=GAP, lw=0)
            ax.set_xticks([-0.95, -0.32, 0.32, 0.95], ["−.95", "−.32", ".32", ".95"])
            ax.set_yticks([-0.93, 0, 0.93], ["−.93", "0", ".93"])
            ax.tick_params(labelsize=8.4, colors=MUTED, length=2.2, pad=2.2)
            ax.spines[:].set_color("#b8c2c6")
            ax.spines[:].set_linewidth(0.55)
    for row, title in enumerate(["Expert\nand data", "Small\npolicies", "Standard\npolicies"]):
        pos = axes[row, 0].get_position()
        fig.text(
            0.047,
            (pos.y0 + pos.y1) / 2,
            title,
            fontsize=13.5,
            weight="bold",
            color=INK,
            va="center",
        )

    def panel(ax, title, caption):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color=INK, pad=6)
        pos = ax.get_position()
        gap = 0.038 if ax in axes[2] else 0.023
        fig.text(pos.x0, pos.y0 - gap, caption, fontsize=9.4, color=MUTED, va="top")

    draw_field(axes[0, 0], source)
    panel(axes[0, 0], "Generating distribution", rule)
    for right, marker in [(False, "o"), (True, "D")]:
        points = xy[side == right]
        axes[0, 1].scatter(
            *points.T,
            s=17,
            c=[DIRECTION(1.0 if right else 0.0)],
            marker=marker,
            edgecolors="white",
            linewidths=0.42,
            clip_on=False,
        )
    panel(
        axes[0, 1],
        "100 observed demonstrations",
        f"{(~side).sum()} left (circles)  ·  {side.sum()} right (diamonds)",
    )
    err = map_error(empirical, source)
    draw_field(axes[0, 2], empirical)
    panel(axes[0, 2], "Fit to these demonstrations", f"Map error {err:.1f} pp")
    for row, size in enumerate(SIZES, 1):
        for col, architecture in enumerate(ARCHITECTURES):
            grid, clear = policies[architecture, size]
            ax = axes[row, col]
            draw_field(ax, grid)
            panel(
                ax,
                LABELS[architecture],
                f"Map error {map_error(grid, source):.1f} pp  ·  Cleared {100 * clear:.1f}%",
            )
    cax = fig.add_axes([0.32, 0.113, 0.44, 0.015])
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=DIRECTION), cax=cax, orientation="horizontal"
    )
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1], labels=["0% right", "25%", "50/50", "75%", "100% right"])
    cb.ax.tick_params(labelsize=9, length=2, colors=MUTED)
    cb.outline.set_visible(False)
    fig.text(
        0.043,
        0.046,
        "Horizontal axis = initial blue-block position. Vertical axis = initial claw position. Gray = infeasible starts.",
        fontsize=9.5,
        color=MUTED,
    )
    fig.text(
        0.043,
        0.019,
        "Color shows rightward probability among clears. Map error is RMS distance from the generating distribution.",
        fontsize=9.5,
        color=MUTED,
    )
    fig.savefig(out / f"expert-{expert:02d}.png", dpi=165, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main(run, out):
    out.mkdir(parents=True, exist_ok=True)
    scores = []
    points = []
    fit_info = {}
    for expert, (name, _) in EXPERTS.items():
        bank = run / f"e{expert:02d}/banks/n100/b{REP}"
        xy, side, layouts, source, empirical, details, policies = load_comparison(bank, expert)
        render(out, expert, xy, side, source, empirical, policies)
        scores.append((expert, name, "Demo surface", "", map_error(empirical, source), 1.0))
        fit_info[expert] = details
        for (arch, size), (grid, clear) in policies.items():
            scores.append((expert, name, LABELS[arch], size, map_error(grid, source), clear))
        points.extend(
            (expert, int(layout), *coords, "right" if label else "left")
            for layout, coords, label in zip(layouts, xy, side, strict=True)
        )
    for filename, header, rows in [
        (
            "map-scores.csv",
            ["expert_id", "expert", "estimator", "capacity", "map_rms_error_pp", "clearance_rate"],
            scores,
        ),
        (
            "sampled-starts.csv",
            ["expert_id", "layout_id", "blue", "claw", "observed_clear"],
            points,
        ),
    ]:
        with (out / filename).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
    record(out / "demo-fits.json", fit_info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.run, args.output)
