"""Plot direct steering and shared goal conditioning from the paired OSCAR executions."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from studies.handoff_steering.atlas_five import BUDGETS, POLICIES
from studies.successor_conditioning.compare import DEST, LAYOUTS, cell_path
from studies.successor_conditioning.report import NAMES, REPORT

METHODS = ("direct", "conditional")
COLORS = ("#11736c", "#484b9c")
MARKERS = ("o", "^")
LABELS = ("Mean delivery", "Blue requested", "Yellow requested", "Both requests\nsucceeded")


def measured_rates(hits):
    assert hits.dtype == bool and hits.shape == (LAYOUTS, 2)
    return 100 * np.array([hits.mean(), *hits.mean(axis=0), hits.all(axis=1).mean()])


def plot():
    fig, axes = plt.subplots(4, 5, figsize=(12.0, 7.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.165, right=0.99, top=0.86, bottom=0.18, wspace=0.11, hspace=0.18)
    handles = [
        Line2D([], [], color=color, marker=marker, label=NAMES[method])
        for method, color, marker in zip(METHODS, COLORS, MARKERS, strict=True)
    ]
    handles.append(Line2D([], [], color="0.45", ls=":", label="Frozen A, unsteered"))
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.985), ncol=3, frameon=False
    )
    for col, (idx, name) in enumerate(POLICIES.items()):
        with np.load(DEST / f"actor-{idx:02d}" / "native.npz") as native:
            starts = native["starts"]
            baseline = measured_rates(native["delivered"])
        axes[0, col].set_title(name, fontsize=11, pad=10)
        for row, ax in enumerate(axes[:, col]):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="0.90", lw=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("0.75")
            ax.axhline(baseline[row], lw=1.3, ls=":", color="0.45")
        for method, color, marker in zip(METHODS, COLORS, MARKERS, strict=True):
            points = []
            for n in BUDGETS:
                fits = []
                for repeat in range(5 if n == 1024 else 1):
                    with np.load(cell_path(idx, n, method, repeat) / "trials.npz") as trial:
                        np.testing.assert_array_equal(starts, trial["starts"])
                        fits.append(measured_rates(trial["delivered"]))
                points.append(np.mean(fits, axis=0))
                if n == 1024:
                    for row, spread in enumerate(np.std(fits, axis=0, ddof=1)):
                        axes[row, col].errorbar(
                            n,
                            points[-1][row],
                            yerr=spread,
                            fmt="none",
                            color=color,
                            capsize=3,
                            lw=1.2,
                        )
            for row, ax in enumerate(axes[:, col]):
                ax.plot(
                    BUDGETS,
                    np.array(points)[:, row],
                    color=color,
                    marker=marker,
                    lw=1.8,
                    ms=4.5,
                    markerfacecolor="white",
                    markeredgewidth=1.3,
                )
    for label, ax in zip(LABELS, axes[:, 0], strict=True):
        ax.set_ylabel(label + " (%)", rotation=0, ha="right", va="center", fontsize=10)
        ax.yaxis.set_label_coords(-0.19, 0.5)
    axes[0, 0].set(ylim=(-5, 105), yticks=[0, 50, 100], xscale="log")
    axes[0, 0].set_xticks(BUDGETS, [str(n) for n in BUDGETS])
    for ax in axes.flat:
        ax.minorticks_off()
        ax.tick_params(labelsize=9)
    fig.supxlabel("Labeled A rollouts", y=0.10, fontsize=11)
    fig.text(
        0.14,
        0.045,
        "Same 1,024 test layouts at every budget. One fit at 16–256 rollouts. "
        "Mean and ±1 SD over five fits at 1,024.",
        fontsize=9,
        color="0.25",
    )
    fig.text(
        0.14,
        0.018,
        "Bottom row pairs two executions from the same reset with matched "
        "diffusion noise, one for each requested cube.",
        fontsize=9,
        color="0.25",
    )
    for ext in ("png", "pdf"):
        fig.savefig(
            REPORT / f"direct-vs-goal-conditioned.{ext}",
            dpi=200,
            bbox_inches="tight",
            pad_inches=0.12,
        )
    plt.close(fig)


if __name__ == "__main__":
    plot()
