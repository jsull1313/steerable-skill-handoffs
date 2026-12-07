"""Render the four-map edition with final success and adjacent-method comparisons."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from heatmaps import BASE, DEST, GAP, INK, MUTED, TITLES, render, reports, sampling_maps
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from suite import LOCAL, NATIVE

from plunger_bc.plots.patterns import DIRECTION, SUCCESS, panel

METHOD = (
    "No upsampling",
    "Global upsampling",
    "Per-start\nupsampling",
    "Per-start +\ndecision-focused BC",
    "Per-start +\ndecision-focused BC",
    "Verified splicing +\nper-start +\ndecision-focused BC",
    "Specialist teachers\n→ diffusion student",
)
COLUMNS = (0.181, 0.337, 0.493, 0.649)
COMPARISONS = ("", "", "", "Decision focus", "EMA", "Splicing")


def delta_text(value):
    if abs(value) < 1e-10:
        return "0.00"
    if abs(value) < 0.005:
        return "+<0.01" if value > 0 else "−<0.01"
    return f"{value:+.2f}".replace("-", "−")


def legends(fig):
    for left, title, cmap, ticks, labels in (
        (
            0.025,
            "Placement direction",
            DIRECTION,
            [0, 0.5, 1],
            ["100% left", "50/50", "100% right"],
        ),
        (
            0.35,
            "Successful rollouts per start",
            SUCCESS,
            [0, 0.5, 0.75, 1],
            ["0%", "50%", "75%", "100%"],
        ),
    ):
        fig.text(left, 0.891, title, fontsize=9.5, weight="bold", color=INK)
        cb = fig.colorbar(
            ScalarMappable(norm=plt.Normalize(0, 1), cmap=cmap),
            cax=fig.add_axes([left, 0.867, 0.286, 0.010]),
            orientation="horizontal",
            ticks=ticks,
        )
        cb.ax.set_xticklabels(labels)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=8, pad=3)
        tick_labels = cb.ax.get_xticklabels()
        tick_labels[0].set_ha("left")
        tick_labels[-1].set_ha("right")
    fig.add_artist(
        Rectangle((0.812, 0.866), 0.012, 0.012, transform=fig.transFigure, facecolor=GAP)
    )
    fig.text(0.828, 0.866, "Infeasible start", fontsize=8.4, color=MUTED)


def figure(bank, page, pages, x, y, expert, extra, rollout, rows, results, *, specialists=None):
    draws = sampling_maps(expert, extra)
    final = reports(results, bank, rollout)
    if specialists is not None:
        student, sizes = specialists[bank]
        n = student.sum(-1)
        share = np.divide(student[..., 1], n, out=np.full(n.shape, np.nan), where=n > 0)
        valid = n >= 2
        p = share[valid]
        mse = ((p - 0.5) ** 2 - p * (1 - p) / (n[valid] - 1)).mean()
        rms = 100 * np.sqrt(max(0, mse)) if valid.any() else np.nan
        final.append((share, rms, 100 * n.mean() / 256))
        support = (sizes > 0).sum(-1)
        student_draw = np.divide(
            sizes[..., 1] > 0, support, out=np.full(n.shape, np.nan), where=support > 0
        )
        draws = (*draws, student_draw)
        rollout = np.concatenate((rollout, student[None]))
    seven = specialists is not None
    augmented = int((extra.sum(-1) > 0).sum())
    fig = plt.figure(figsize=(15.2, 14.3 if seven else 12.4))

    def label(xpos, ypos, text, size=10, **style):
        fig.text(xpos, ypos, text, fontsize=size, color=style.pop("color", INK), **style)

    label(0.025, 0.952, TITLES[bank], 23, weight="bold")
    label(0.976, 0.958, f"{page} / {pages}", 11, ha="right", color=MUTED)
    label(
        0.026,
        0.922,
        f"3,840 starting states   ·   {int(expert[0, 0].sum()):,} expert demonstrations per start   ·   "
        f"{draws[0].mean():.1%} right overall   ·   256 evaluation rollouts per start",
        10.8,
        color=MUTED,
    )
    legends(fig)
    if seven:
        from plunger_bc.plots.patterns import UNDEFINED

        fig.add_artist(
            Rectangle((0.812, 0.844), 0.012, 0.012, transform=fig.transFigure, facecolor=UNDEFINED)
        )
        label(0.828, 0.844, "Undefined split", 8.4, color=MUTED)
    for pos, title in zip(
        (0.025, *COLUMNS, 0.804),
        (
            "Method",
            "Original expert",
            "Training draws",
            "Final right share",
            "Final success",
            "Final metrics",
        ),
        strict=True,
    ):
        label(pos, 0.812, title, 12, weight="bold")

    previous = ema_control = None
    for j, (share, rms, success_pct) in enumerate(final):
        top = 0.791 - (0.096 if seven else 0.111) * j
        height = 0.077 if seven else 0.087
        bottom = top - height
        fig.add_artist(
            Line2D(
                [0.025, 0.977],
                [top + 0.011] * 2,
                transform=fig.transFigure,
                linewidth=0.55,
                color="#c9cfd5",
            )
        )
        label(0.026, top - 0.001, f"{j + 1}", 9.5, weight="bold", color=MUTED, va="top")
        label(0.044, top - 0.001, METHOD[j], 10.8, weight="bold", va="top", linespacing=1.13)
        meta = ["Raw weights" if j < 4 else "EMA weights"]
        if j < 4 and rows[j]["recipe"] != rows[j]["fit_recipe"]:
            meta.append(
                {NATIVE: "Shares native fit", LOCAL: "Shares per-start fit"}[rows[j]["fit_recipe"]]
            )
        if j == 5:
            meta.append(f"{augmented:,} starts spliced" if augmented else "Same policy as row 5")
        if j == 6:
            meta.append("Teacher rollouts only")
        text_y = top - 0.005 - (METHOD[j].count("\n") + 1) * 0.017
        label(0.044, text_y, "\n".join(meta), 8.5, va="top", color=MUTED, linespacing=1.22)

        success = rollout[j].sum(axis=-1) / 256
        for c, field in enumerate((draws[0], draws[j], share, success)):
            panel(
                fig,
                [COLUMNS[c], bottom, 0.135, height],
                field,
                x,
                y,
                SUCCESS if c == 3 else DIRECTION,
                xticks=j == len(final) - 1,
                yticks=c == 0,
            )

        values = np.array(
            [
                rms,
                100 * np.nanmean(np.abs(share - 0.5)),
                100 * abs(np.nanmean(share) - 0.5),
                success_pct,
            ]
        )
        if j >= 3:
            label(
                0.804,
                top - 0.002,
                "Student vs row 5" if j == 6 else f"{COMPARISONS[j]} vs row {j}",
                8.7,
                weight="bold",
                color="#354e68",
            )
            label(0.976, top - 0.002, "Gain (pp)", 8, weight="bold", ha="right", color="#354e68")
        for k, (name, v) in enumerate(
            zip(("RMS error", "Mean abs. error", "Overall bias", "Success"), values, strict=True)
        ):
            yp = top - (0.022 if seven else 0.025) - k * (0.0155 if seven else 0.018)
            label(0.804, yp, name, 8.7, color=MUTED)
            label(0.927, yp, f"{v:.2f}" + ("%" if k == 3 else ""), 9.0, ha="right")
            if j >= 3:
                reference = ema_control if j == 6 else previous
                gain = (v - reference[k]) if k == 3 else (reference[k] - v)
                color = "#086653" if gain > 1e-10 else "#9a4932" if gain < -1e-10 else MUTED
                label(0.976, yp, delta_text(gain), 9, ha="right", color=color, weight="bold")
        if j == 4:
            ema_control = values
        previous = values

    label(
        0.477,
        0.116,
        "Horizontal axis · initial purple-box position     |     Vertical axis · initial plunger position",
        9.5,
        ha="center",
        color=MUTED,
    )
    label(0.026, 0.087, "Reading the maps", 9.3, weight="bold")
    label(
        0.026,
        0.069,
        "Training draws show the expected right share at each start. Final right share is taken among successes. "
        "Final success counts all 256 attempts at that start.",
        9,
        color=MUTED,
    )
    label(0.026, 0.046, "Reading the metrics", 9.3, weight="bold")
    label(
        0.026,
        0.030,
        "Each start has equal weight. RMS error is corrected for rollout noise. Mean absolute error uses the observed split. "
        "Overall bias is the absolute distance of the mean right share from 50%.",
        8.6,
        color=MUTED,
    )
    label(
        0.026,
        0.014,
        "Errors and gains are in percentage points. Positive gain means lower error or higher success. "
        "All comparisons use seed 0 at 250,000 updates.",
        8.6,
        color=MUTED,
    )
    return fig


if __name__ == "__main__":
    render(BASE, DEST.with_name("coverage-suite18-success"), draw_page=figure)
