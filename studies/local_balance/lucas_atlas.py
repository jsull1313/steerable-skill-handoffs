"""Plot the matched 60k-BC source and Lucas rarity-PPO rollouts for all 42 policies."""

import argparse
import csv
import json
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze import REPORT
from core import OUT, metrics, sha
from matched_slice import model_path
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from figures import surface
from plunger_bc.datasets import PATTERNS
from plunger_bc.plots.patterns import DIRECTION, GAP, INK, MUTED, WIDTHS

VARIANCE_COLORS = LinearSegmentedColormap.from_list(
    "useful_variance",
    [
        "#fafbf7",
        "#e2efe8",
        "#c1e1d7",
        "#96d2c6",
        "#6ab7ad",
        "#3f9690",
        "#23726d",
        "#0f5654",
        "#004042",
    ],
)


def load_map(name, method, *, useful_variance=False):
    folder = OUT / "matched_slice" / "s997701-n64" / method / name
    receipt = json.loads((folder / "receipt.json").read_text())
    with np.load(folder / "outcomes.npz") as archive:
        outcomes = archive["outcomes"]
    if (
        outcomes.shape != (960, 64)
        or not np.isin(outcomes, [-1, 0, 1]).all()
        or receipt["name"] != name
        or receipt["method"] != method
        or receipt["seed"] != 997701
        or receipt["sha256"] != sha(model_path(method, name))
    ):
        raise ValueError(f"Unexpected rollout set for {name} {method}")
    m = metrics(outcomes)
    if m != receipt["metrics"]:
        raise ValueError(f"Raw outcomes disagree with the stored summary for {name} {method}")
    successes = (outcomes >= 0).sum(axis=1)
    q = np.divide(
        (outcomes == 1).sum(axis=1),
        successes,
        out=np.full(len(successes), np.nan),
        where=successes > 0,
    )
    if useful_variance:
        if not np.isfinite(q).all():
            raise ValueError(f"Cannot estimate a 960-start mean for {name} {method}")
        return q * (1 - q), m
    return q, m


def page(patterns, number, maps, *, useful_variance=False):
    colors = VARIANCE_COLORS if useful_variance else DIRECTION
    maximum = 0.25 if useful_variance else 1.0
    fig = plt.figure(figsize=(15.6, 13), facecolor="white")
    fig.text(
        0.026,
        0.966,
        "Useful variance before and after Lucas fine-tuning"
        if useful_variance
        else "Starting-state distributions before and after Lucas fine-tuning",
        color=INK,
        size=24,
        weight="bold",
        va="top",
    )
    fig.text(0.977, 0.959, f"{number} / 2", ha="right", va="top", size=12, color=MUTED)
    fig.text(
        0.027,
        0.922,
        "Darker teal means both placements occurred more evenly from that start. Gray marks the gap between starting positions."
        if useful_variance
        else "Each cell shows how often the red box went right among successful placements from that start.",
        size=13,
        color=INK,
    )
    fig.text(
        0.027, 0.893, "Before   60,000 behavior-cloning updates", size=11, color=INK, weight="bold"
    )
    fig.text(
        0.027,
        0.870,
        "After     512 same-start rarity PPO updates",
        size=11,
        color=INK,
        weight="bold",
    )
    cb_ax = fig.add_axes([0.478, 0.89, 0.316, 0.013])
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(0, maximum), cmap=colors),
        cax=cb_ax,
        orientation="horizontal",
        ticks=[0, maximum / 2, maximum],
    )
    cb.outline.set_visible(False)
    cb.ax.set_xticklabels(
        ["0 · one-sided", "0.125", "0.25 · 50/50"]
        if useful_variance
        else ["All left", "50/50", "All right"]
    )
    cb.ax.tick_params(length=2, labelsize=10, colors=INK)
    fig.legend(
        handles=[Patch(facecolor=GAP, label="No starts here")],
        loc="center left",
        bbox_to_anchor=(0.839, 0.895),
        frameon=False,
        fontsize=10,
        handlelength=1.2,
    )
    left, width, within, between = 0.151, 0.127, 0.009, 0.026
    row_top, stride, height = 0.795, 0.1035, 0.079
    for j, w in enumerate(WIDTHS):
        gx = left + j * (2 * width + within + between)
        fig.text(
            gx + width + within / 2,
            0.839,
            f"Width {w}",
            ha="center",
            fontsize=15,
            color=INK,
            weight="bold",
        )
        fig.add_artist(
            Line2D(
                [gx, gx + 2 * width + within],
                [0.829, 0.829],
                lw=0.7,
                color="#b8c0c8",
                transform=fig.transFigure,
            )
        )
        for k, (method, stage) in enumerate([("source", "Before"), ("rarity", "After Lucas")]):
            x = gx + k * (width + within)
            fig.text(x + width / 2, 0.807, stage, ha="center", fontsize=11, color=INK)
            for i, pattern in enumerate(patterns):
                bottom = row_top - stride * i - height
                ax = fig.add_axes([x, bottom, width, height])
                values, m = maps[pattern, w, method]
                surface(values, ax, colors, vmax=maximum)
                ax.set_xticks([])
                ax.set_yticks([])
                if useful_variance:
                    caption = f"Mean {values.mean():.3f}"
                else:
                    r = 100 * m["right"]
                    caption = f"{100 - r:.1f}/{r:.1f}   ·   {100 * m['rmse']:.1f}"
                fig.text(
                    x + width / 2,
                    bottom - 0.005,
                    caption,
                    ha="center",
                    va="top",
                    fontsize=10 if useful_variance else 9,
                    color=INK,
                )
                if j == 0 and k == 0:
                    label = fill(
                        pattern.replace("-", " ").capitalize(), width=15, break_long_words=False
                    )
                    fig.text(
                        0.027,
                        bottom + height / 2,
                        label,
                        va="center",
                        fontsize=12,
                        color=INK,
                        weight="bold",
                    )
    fig.text(0.027, 0.807, "Expert used for BC", fontsize=10, color=MUTED)
    fig.text(
        0.027,
        0.051,
        "For each start, p is the observed fraction of successful placements going right. Its score is p(1 − p). Each mean weights all 960 starts equally."
        if useful_variance
        else "Map labels show overall left/right (%)   ·   per-start RMS error from 50/50 (percentage points, corrected for sampling noise).",
        fontsize=11,
        color=INK,
    )
    fig.text(
        0.027,
        0.027,
        "Purple-box position runs left to right (−0.95 to +0.95). Plunger position increases upward (−0.93 to +0.93). Each map uses 64 rollouts at each of 960 starts.",
        fontsize=10,
        color=MUTED,
    )
    return fig


def run(useful_variance=False):
    maps = {
        (pattern, width, method): load_map(
            f"{pattern}-w{width}-u60000", method, useful_variance=useful_variance
        )
        for pattern in PATTERNS
        for width in WIDTHS
        for method in ("source", "rarity")
    }
    stem = "lucas-useful-variance-42" if useful_variance else "lucas-before-after-42"
    title = "Useful variance" if useful_variance else "Starting-state distributions"
    with PdfPages(
        REPORT / f"{stem}.pdf",
        metadata={"Title": f"{title} before and after Lucas fine-tuning"},
    ) as pdf:
        for i, group in enumerate((PATTERNS[:7], PATTERNS[7:]), 1):
            fig = page(group, i, maps, useful_variance=useful_variance)
            pdf.savefig(fig, dpi=180)
            fig.savefig(REPORT / f"{stem}-page-{i}.png", dpi=180)
            plt.close(fig)
    if useful_variance:
        with (REPORT / f"{stem}-means.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["expert", "width", "before_mean", "after_mean", "change"])
            for pattern in PATTERNS:
                for width in WIDTHS:
                    before, after = (
                        maps[pattern, width, m][0].mean() for m in ("source", "rarity")
                    )
                    writer.writerow([pattern, width, before, after, after - before])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--useful-variance", action="store_true", help="Plot p(1-p) at each start.")
    run(parser.parse_args().useful_variance)
