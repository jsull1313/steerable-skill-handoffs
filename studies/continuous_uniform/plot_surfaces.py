"""Package the fitted probabilities and render continuous-checkpoint comparisons."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from plunger_bc.plots.patterns import DIRECTION, GAP, INK, MUTED

RATES = (50, 90)
BUDGETS = (480, 4800, 48000, 480000)
WIDTHS = (32, 128, 384)
STEPS = (1000, 5000, 10000, 20000, 50000, 100000, 150000, 200000)
PURPLE = np.array([np.linspace(-0.95, -0.32, 61), np.linspace(0.32, 0.95, 61)])
PLUNGER = np.linspace(-0.93, 0.93, 121)


def package(work, out):
    with (work / "checkpoints.csv").open() as stream:
        checkpoints = list(csv.DictReader(stream))
    source = np.fromfile(work / "surfaces.f32", dtype="<f4").reshape(len(checkpoints), 2, 121, 61)
    if not np.isfinite(source).all() or np.min(source) < 0 or np.max(source) > 1:
        raise ValueError("Invalid fitted probabilities")
    fields = ["right_percent", "demonstrations", "width", "updates"]
    keys = [tuple(int(row[field]) for field in fields) for row in checkpoints]
    expected = {(r, n, w, s) for r in RATES for n in BUDGETS for w in WIDTHS for s in STEPS}
    if len(keys) != 192 or set(keys) != expected:
        raise ValueError("Unexpected checkpoint index")
    with (out / "fit-scores.csv").open() as stream:
        metrics = {(row["id"], row["band"]): row for row in csv.DictReader(stream)}
    for checkpoint, pair in zip(checkpoints, source, strict=True):
        for band, values in zip(("negative", "positive"), pair, strict=True):
            row = metrics[checkpoint["id"], band]
            np.testing.assert_allclose(
                [values.min(), values.max()],
                [float(row["p_min"]), float(row["p_max"])],
                rtol=0,
                atol=3e-8,
            )
    np.savez_compressed(
        out / "checkpoint-surfaces.npz",
        p_right_given_success=source,
        purple=PURPLE,
        plunger=PLUNGER,
        **{field: np.array([key[j] for key in keys]) for j, field in enumerate(fields)},
    )
    return dict(zip(keys, source, strict=True))


def heatmap(fig, box, values, ticks=False):
    ax = fig.add_axes(box, facecolor=GAP)
    for x, z in zip(PURPLE, values, strict=True):
        ax.imshow(
            z,
            origin="lower",
            extent=[x[0], x[-1], PLUNGER[0], PLUNGER[-1]],
            aspect="auto",
            interpolation="bilinear",
            cmap=DIRECTION,
            vmin=0,
            vmax=1,
        )
    ax.set_xlim(-0.95, 0.95)
    ax.set_ylim(-0.93, 0.93)
    if ticks:
        ax.set_xticks([-0.95, 0.95], ["−.95", "+.95"])
        ax.set_yticks([-0.93, 0.93], ["−.93", "+.93"])
        ax.tick_params(length=2, width=0.5, labelsize=7, pad=2, colors=MUTED)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set(color="#a7afb2", linewidth=0.45)


def heading(fig, title, rate, left):
    fig.text(left, 0.967, title, va="top", fontsize=21, weight="bold", color=INK)
    fig.text(
        left,
        0.915,
        "Fitted probability of placing right among successful rollouts",
        va="top",
        fontsize=11,
        color=MUTED,
    )
    fig.add_artist(
        Rectangle(
            (0.785, 0.912),
            0.035,
            0.047,
            transform=fig.transFigure,
            facecolor=DIRECTION(rate / 100),
            edgecolor="#a7afb2",
            linewidth=0.6,
        )
    )
    fig.text(0.83, 0.936, f"{rate}% right target", va="center", fontsize=11, color=INK)


def footer(fig, left):
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=DIRECTION),
        cax=fig.add_axes([left, 0.048, 0.224, 0.016]),
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    )
    bar.ax.set_xticklabels(["All left", "50/50", "All right"])
    bar.ax.tick_params(length=0, labelsize=8, pad=3, colors=MUTED)
    bar.outline.set_edgecolor("#a7afb2")
    bar.outline.set_linewidth(0.5)
    fig.text(left + 0.26, 0.054, "Gray = excluded starts", va="center", fontsize=9, color=MUTED)
    fig.text(
        0.975,
        0.054,
        "Purple position (horizontal)  ·  Plunger position (vertical)",
        va="center",
        ha="right",
        fontsize=9,
        color=MUTED,
    )


def overview(surfaces, rate, out):
    fig = plt.figure(figsize=(14.0, 9.9), facecolor="white")
    heading(fig, f"Checkpoint surfaces for the {rate}% right target", rate, 0.027)
    left, right = 0.097, 0.975
    group_gap, col_gap = 0.021, 0.005
    w = (right - left - 3 * group_gap - 8 * col_gap) / 12
    h = 0.080
    top, row_gap = 0.799, 0.010
    fig.text(
        0.078,
        top + 0.032,
        "Updates",
        va="center",
        ha="right",
        fontsize=9.5,
        weight="bold",
        color=INK,
    )
    for j, n in enumerate(BUDGETS):
        x0 = left + j * (3 * w + 2 * col_gap + group_gap)
        fig.text(
            x0 + 1.5 * w + col_gap,
            top + 0.071,
            f"{n:,} demonstrations",
            va="center",
            ha="center",
            fontsize=12.5,
            weight="bold",
            color=INK,
        )
        for k, width in enumerate(WIDTHS):
            x = x0 + k * (w + col_gap)
            fig.text(
                x + w / 2,
                top + 0.032,
                f"width {width}",
                va="center",
                ha="center",
                fontsize=8.5,
                color=MUTED,
            )
            for i, step in enumerate(STEPS):
                y = top - h - i * (h + row_gap)
                if j == 0 and k == 0:
                    fig.text(
                        0.078,
                        y + h / 2,
                        f"{step:,}",
                        va="center",
                        ha="right",
                        fontsize=10.5,
                        color=INK,
                    )
                heatmap(fig, [x, y, w, h], surfaces[rate, n, width, step])
    footer(fig, left)
    fig.savefig(out / f"checkpoint-surfaces-right{rate}.png", dpi=170, facecolor="white")
    plt.close(fig)


def detail(pdf, surfaces, rate, width):
    fig = plt.figure(figsize=(14.0, 8.4), facecolor="white")
    heading(fig, f"{rate}% right target  /  width {width}", rate, 0.034)
    left, right, gap = 0.132, 0.975, 0.012
    w = (right - left - 7 * gap) / 8
    h, top, vgap = 0.143, 0.796, 0.034
    fig.text(left, 0.862, "Training updates", color=MUTED, fontsize=11)
    for j, step in enumerate(STEPS):
        x = left + j * (w + gap)
        fig.text(
            x + w / 2, top + 0.025, f"{step:,}", ha="center", fontsize=11, weight="bold", color=INK
        )
        for i, n in enumerate(BUDGETS):
            y = top - h - i * (h + vgap)
            if j == 0:
                fig.text(
                    0.096,
                    y + h / 2 + 0.011,
                    f"{n:,}",
                    ha="right",
                    va="center",
                    fontsize=14,
                    weight="bold",
                    color=INK,
                )
                fig.text(
                    0.096,
                    y + h / 2 - 0.015,
                    "demos",
                    ha="right",
                    va="center",
                    fontsize=10,
                    color=MUTED,
                )
            heatmap(fig, [x, y, w, h], surfaces[rate, n, width, step], ticks=(i == 3 and j == 0))
    footer(fig, left)
    pdf.savefig(fig, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    surfaces = package(args.work, args.output)
    with PdfPages(
        args.output / "checkpoint-surface-atlas.pdf",
        metadata={"Title": "Placement direction across 192 training checkpoints"},
    ) as pdf:
        for rate in RATES:
            overview(surfaces, rate, args.output)
            for width in WIDTHS:
                detail(pdf, surfaces, rate, width)
