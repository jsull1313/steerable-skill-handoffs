"""Render the final grid comparisons from the OSCAR per-start counts."""

import argparse
import csv
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from overview import LABELS
from suite import GLOBAL, LOCAL, MIXED, NATIVE, RECIPES, matrix

from plunger_bc.plots.patterns import DIRECTION, GAP, INK, MUTED, panel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "outputs/coverage-suite18-splice-seed0-v2/results"
DEST = ROOT / "figures/steerability/coverage-suite18"
METHODS = (
    "No upsampling",
    "Global upsampling",
    "Per-start upsampling",
    "Per-start +\ndecision-focused BC",
    "Per-start +\ndecision-focused BC",
    "Verified splicing +\nper-start +\ndecision-focused BC",
)
TITLES = {
    **LABELS,
    MIXED: "Clustered 60/40 and 90/10 splits",
    "strong": "Extreme variation with both sides represented",
    "moderate": "Moderate variation with both sides represented",
    "single-side": "Isolated one-sided starts",
    "square-three": "One-sided 3 × 3 patches",
}


def per_start(counts):
    supported = counts > 0
    return supported[..., 1] / supported.sum(axis=-1)


def sampling_maps(expert, extra):
    native = expert[..., 1] / expert.sum(axis=-1)
    # A global draw picks a side first, then a retained episode of that side.
    masses = expert / expert.sum(axis=(0, 1))
    globally = masses[..., 1] / masses.sum(axis=-1)
    locally = per_start(expert)
    return native, globally, locally, locally, locally, per_start(expert + extra)


def all_grid_rows(path):
    with path.open() as f:
        return [r for r in csv.DictReader(f) if r["panel"] == "grid" and r["group"] == "all"]


def reports(results, bank, rollout):
    raw = {r["recipe"]: r for r in all_grid_rows(results / "final.csv") if r["bank"] == bank}
    (paired,) = [r for r in all_grid_rows(results / "splice-final.csv") if r["bank"] == bank]
    entries = [(raw[recipe], "") for recipe in RECIPES] + [
        (paired, "control_"),
        (paired, "splice_"),
    ]
    stats = []
    for outcomes, (summary, prefix) in zip(rollout, entries, strict=True):
        success = outcomes.sum(axis=-1)
        assert np.all((success >= 2) & (success <= 256))
        p = outcomes[..., 1] / success
        rms = 100 * np.sqrt(max(0, ((p - 0.5) ** 2 - p * (1 - p) / (success - 1)).mean()))
        success_pct = 100 * success.mean() / 256
        for k, value in (
            ("success_pct", success_pct),
            ("rms_pp", rms),
            ("left_pct", 100 * outcomes[..., 0].mean() / 256),
            ("right_pct", 100 * outcomes[..., 1].mean() / 256),
        ):
            np.testing.assert_allclose(value, float(summary[prefix + k]), rtol=0, atol=1e-9)
        stats.append((p, rms, success_pct))
    return stats


def figure(bank, page, pages, x, y, expert, extra, rollout, rows, results):
    samples = sampling_maps(expert, extra)
    final = reports(results, bank, rollout)
    augmented = np.count_nonzero(extra.sum(axis=-1))
    fig = plt.figure(figsize=(10, 13))
    fig.text(0.034, 0.958, TITLES[bank], fontsize=21, weight="bold", color=INK)
    fig.text(0.965, 0.965, f"{page} / {pages}", ha="right", fontsize=10, color=MUTED)
    budget = int(expert[0, 0].sum())
    fig.text(
        0.035,
        0.933,
        f"3,840 starting states   ·   {budget:,} expert demonstrations per start   ·   "
        f"{samples[0].mean():.1%} right overall",
        fontsize=10,
        color=MUTED,
    )
    key = fig.add_axes([0.035, 0.900, 0.39, 0.009])
    cb = fig.colorbar(
        ScalarMappable(norm=plt.Normalize(0, 1), cmap=DIRECTION),
        cax=key,
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    )
    cb.ax.set_xticklabels(["100% left", "50/50", "100% right"])
    for tick, align in zip(cb.ax.get_xticklabels(), ["left", "center", "right"], strict=True):
        tick.set_ha(align)
    cb.ax.tick_params(length=0, labelsize=8, pad=3)
    cb.outline.set_visible(False)
    fig.add_artist(Rectangle((0.48, 0.899), 0.015, 0.011, transform=fig.transFigure, color=GAP))
    fig.text(0.502, 0.899, "Infeasible start", fontsize=9, color=MUTED)
    for left, title in zip(
        (0.035, 0.257, 0.505, 0.753),
        ("Method", "Original expert", "Sampled for training", "Final policy"),
        strict=True,
    ):
        fig.text(left, 0.849, title, fontsize=12, weight="bold", color=INK)
    notes = {
        NATIVE: "Shares native fit",
        GLOBAL: "Shares global fit",
        LOCAL: "Shares per-start fit",
    }
    for j in range(6):
        top = 0.835 - j * 0.122
        bottom = top - 0.103
        fig.add_artist(
            Line2D(
                [0.035, 0.965],
                [top + 0.006] * 2,
                transform=fig.transFigure,
                linewidth=0.5,
                color="#cdd3d8",
            )
        )
        weights = "Raw" if j < 4 else "EMA"
        alias = ""
        if j < 4 and rows[j]["fit_recipe"] != rows[j]["recipe"]:
            alias = notes[rows[j]["fit_recipe"]]
        if j == 5 and not augmented:
            alias = "Same policy as row above"
        text = METHODS[j]
        fig.text(
            0.035,
            top - 0.006,
            text,
            ha="left",
            va="top",
            fontsize=10.6,
            weight="bold",
            linespacing=1.1,
            color=INK,
        )
        k = top - 0.009 - 0.0168 * (1 + text.count("\n"))
        subtitle = weights + " weights"
        if j == 5 and augmented:
            subtitle += f" · {augmented:,} starts spliced"
        fig.text(0.035, k, subtitle, fontsize=7.7, color=MUTED, va="top")
        if alias:
            fig.text(0.035, k - 0.014, alias, fontsize=7.7, color=MUTED, va="top")
        share, rms, success = final[j]
        fig.text(0.035, bottom + 0.009, f"Balance RMS   {rms:.2f} pp", fontsize=8.2, color=INK)
        fig.text(
            0.035, bottom - 0.003, f"Success            {success:.2f}%", fontsize=8.2, color=INK
        )
        for col, (left, field) in enumerate(
            zip((0.257, 0.505, 0.753), (samples[0], samples[j], share), strict=True)
        ):
            panel(
                fig,
                [left, bottom, 0.211, 0.101],
                field,
                x,
                y,
                DIRECTION,
                xticks=j == 5,
                yticks=col == 0,
            )
    fig.text(
        0.612,
        0.081,
        "Horizontal axis · initial purple-box position     ·     Vertical axis · initial plunger position",
        fontsize=9,
        ha="center",
        color=MUTED,
    )
    fig.text(
        0.035,
        0.054,
        "The middle column gives the expected right share of training draws within each start. "
        "The last column gives the right share among successful placements.",
        fontsize=8.05,
        color=MUTED,
    )
    fig.text(
        0.035,
        0.037,
        "Final checkpoint at 250,000 updates · Seed 0 · 256 rollouts per start · "
        "Balance RMS measures noise-corrected deviation from 50/50 in percentage points.",
        fontsize=8.05,
        color=MUTED,
    )
    return fig


def render(results, dest, draw_page=figure):
    dest.mkdir(parents=True, exist_ok=True)
    files = []
    rows = matrix(HERE)
    with (
        np.load(results / "grid-heatmaps.npz") as d,
        PdfPages(dest / "starting-state-heatmaps.pdf") as pdf,
    ):
        names = d["banks"].tolist()
        x, y = d["x"], d["y"]
        expert, extra, rollout = d["expert"], d["extra"], d["rollout"]
        # Put the clustered mixture next to the four constant controls.
        order = names[:4] + [MIXED] + [n for n in names[4:] if n != MIXED]
        for page, bank in enumerate(order, start=1):
            i = names.index(bank)
            local = [r for r in rows if r["bank"] == bank]
            assert tuple(r["recipe"] for r in local) == RECIPES
            fig = draw_page(
                bank, page, len(order), x, y, expert[i], extra[i], rollout[i], local, results
            )
            pdf.savefig(fig, dpi=180)
            path = dest / f"{page:02}-{bank}.png"
            fig.savefig(path, dpi=170, facecolor="white")
            files.append(path)
            plt.close(fig)
    with ZipFile(dest / "individual-heatmaps.zip", "w", compression=ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=BASE)
    parser.add_argument("--dest", type=Path, default=DEST)
    args = parser.parse_args()
    render(args.results, args.dest)
