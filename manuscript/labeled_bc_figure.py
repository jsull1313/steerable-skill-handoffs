"""Build the paper's policy comparison, or select another budget with --demos."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

from plunger_bc.rollout_evaluation import availability
from studies.atlas_bc.experts import BANDS, right_probability
from studies.lowdata_bc.design import BUDGETS, METHODS, REPEAT_STARTS, REPEATS

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "experiments/lowdata-bc/checkins/2026-12-08-noon"
PAPER_DEMOS = 50
ROWS = {
    1: "50/50 everywhere",
    2: "90% right",
    3: "90% B-compatible",
    4: "100% B-compatible",
    5: "Claw ramp",
}
COLUMNS = ["Source expert", "Vanilla BC", "Global", "Starting-state", "Donor-diverse"]
INK = "#19303A"
MUTED = "#52646C"
CMAP = LinearSegmentedColormap.from_list(
    "right_share", ["#285597", "#a8cadb", "#f4f3ef", "#e7b698", "#a83f31"]
)


def collect_with_clearance(demos=PAPER_DEMOS):
    with (ARCHIVE / "checkpoint-scores.csv").open(newline="") as stream:
        records = {
            (int(row["expert"]), row["method"], int(row["replicate"])): row
            for row in csv.DictReader(stream)
            if (row["architecture"], row["size"], row["demos"], row["updates"])
            == ("mlp", "standard", str(demos), "25000")
        }
    assert len(records) == len(ROWS) * len(METHODS) * 3
    with np.load(ARCHIVE / "rollouts-and-maps.npz") as archive:
        index = {path: i for i, path in enumerate(archive["paths"])}
        blue, claw, starts = archive["blue"], archive["claw"], archive["repeated_starts"]
        direction, outcomes = archive["direction"], archive["repeated_outcomes"]
    assert starts.shape == (REPEAT_STARTS, 2)
    maps, scores, clearance = {}, {}, {}
    for expert in ROWS:
        maps[expert, "source"] = np.stack(
            [right_probability(expert, b, claw[:, None]) for b in blue]
        )
        # Conditional Monte Carlo over the same random starts, integrating out
        # request and candidate draws under the known, success-only expert law.
        q = right_probability(expert, *starts.T)
        scores[expert, "source"] = [float(np.mean(1 - (q**4 + (1 - q) ** 4) / 2))]
        clearance[expert, "source"] = [1.0]
        for method in METHODS:
            grids, estimates, clear_rates = [], [], []
            for replicate in range(3):
                record = records[expert, method, replicate]
                i = index[record["oscar_evaluation_path"]]
                obs = outcomes[i]
                assert obs.shape == (REPEAT_STARTS, REPEATS) and np.isin(obs, [-1, 0, 1]).all()
                # B and C require opposite sides. A failed rollout misses both.
                left = availability((obs == 0).sum(axis=1), REPEATS, 4)
                right = availability((obs == 1).sum(axis=1), REPEATS, 4)
                j4 = float(np.mean((left + right) / 2))
                np.testing.assert_allclose(j4, float(record["J4"]), rtol=0, atol=1e-12)
                rate = float(np.mean(obs >= 0))
                np.testing.assert_allclose(
                    rate, float(record["panel_clearance"]), rtol=0, atol=1e-12
                )
                estimates.append(j4)
                clear_rates.append(rate)
                grids.append(direction[i].astype(np.float32))
            maps[expert, method] = np.mean(grids, axis=0)
            scores[expert, method] = estimates
            clearance[expert, method] = clear_rates
    return maps, scores, clearance


def collect(demos=PAPER_DEMOS):
    maps, scores, _ = collect_with_clearance(demos)
    return maps, scores


def draw(maps, scores, output, demos=PAPER_DEMOS, *, clearance=None):
    plt.rcParams.update({"pdf.fonttype": 42, "text.color": INK, "axes.titlecolor": INK})
    has_clearance = clearance is not None
    fig, axes = plt.subplots(
        5, 5, figsize=(8.5, 7.55 if has_clearance else 6.2), sharex=True, sharey=True
    )
    fig.subplots_adjust(
        left=0.198,
        right=0.988,
        top=0.82 if has_clearance else 0.836,
        bottom=0.163,
        wspace=0.16,
        hspace=0.87 if has_clearance else 0.53,
    )
    fig.text(
        0.016,
        0.954,
        f"How each policy clears the claw at {demos} demonstrations",
        fontsize=15.5,
        weight="bold",
    )
    fig.text(
        0.016,
        0.913,
        "Width-128 MLP  ·  25,000 updates  ·  Mean of three fits per method",
        fontsize=9.3,
        color=MUTED,
    )
    if has_clearance:
        fig.text(
            0.016,
            0.879,
            "Success = red cleared in one rollout     "
            "$J_4$ = requested route available in four rollouts",
            fontsize=8.8,
            color=INK,
        )
    for ax, title in zip(axes[0], COLUMNS, strict=True):
        ax.set_title(title, fontsize=9.0, weight="bold", pad=5)
    for row, (expert, label) in enumerate(ROWS.items()):
        for col, method in enumerate(("source", *METHODS)):
            ax = axes[row, col]
            ax.set(
                xlim=(-0.95, 0.95), ylim=(-0.93, 0.93), xticks=[], yticks=[], facecolor="#e3e8e9"
            )
            ax.spines[:].set_visible(False)
            for grid, (lo, hi) in zip(maps[expert, method], BANDS, strict=True):
                ax.imshow(
                    grid,
                    extent=(lo, hi, -0.93, 0.93),
                    origin="lower",
                    cmap=CMAP,
                    vmin=0,
                    vmax=1,
                    aspect="auto",
                    interpolation="nearest",
                )
            if col == 0:
                ax.text(
                    -0.09,
                    0.5,
                    label,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=9.0,
                    weight="bold",
                )
            metric_label = f"$J_4$  {np.mean(scores[expert, method]):.1%}"
            if has_clearance:
                metric_label += f"\nSuccess  {np.mean(clearance[expert, method]):.1%}"
            ax.text(
                0.5,
                -0.073,
                metric_label,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8.8,
            )
    fig.text(
        0.5,
        0.097,
        "Horizontal axis: initial blue-block position     "
        "Vertical axis: initial claw position     Gray: infeasible starts",
        ha="center",
        color=MUTED,
        fontsize=8.1,
    )
    bar = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=CMAP),
        cax=fig.add_axes([0.275, 0.054, 0.45, 0.014]),
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    )
    bar.ax.set_xticklabels(["0% right", "50/50 among clears", "100% right"])
    bar.ax.tick_params(colors=MUTED, length=2, labelsize=8.0, pad=2)
    bar.outline.set_visible(False)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.06)
    fig.savefig(output.with_suffix(".png"), dpi=210, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demos", type=int, choices=BUDGETS, default=PAPER_DEMOS)
    parser.add_argument(
        "--with-success", action="store_true", help="Also label the single-rollout clearance rate."
    )
    args = parser.parse_args()
    demos = args.demos
    maps, scores, clearance = collect_with_clearance(demos)
    name = f"bc-steerability-{demos}"
    if args.with_success:
        name += "-with-success"
    draw(
        maps,
        scores,
        HERE / "figures" / name,
        demos,
        clearance=clearance if args.with_success else None,
    )
    with (HERE / "data" / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        header = ["expert", "policy", "J4", "fit_0", "fit_1", "fit_2"]
        if args.with_success:
            header += ["clearance", "clearance_fit_0", "clearance_fit_1", "clearance_fit_2"]
        writer.writerow(header)
        for (expert, method), values in scores.items():
            row = [
                ROWS[expert],
                method,
                np.mean(values),
                *(values if method != "source" else ["", "", ""]),
            ]
            if args.with_success:
                rates = clearance[expert, method]
                row += [np.mean(rates), *(rates if method != "source" else ["", "", ""])]
            writer.writerow(row)
