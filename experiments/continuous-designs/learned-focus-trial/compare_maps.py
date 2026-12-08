"""Plot the actual source and same-panel baseline, previous and revised full policies."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from plunger_bc.files import read
from plunger_bc.plots.colors import DIRECTION, GAP, INK, MUTED, SUCCESS
from studies.atlas_bc.experts import BANDS, DESIGNS
from studies.atlas_bc.verified_heatmaps import CLEARANCE_NORM, PROB
from studies.atlas_bc.verified_report import CASES


def draw(current, previous):
    data = read(current / "version-comparison.json")
    fig, axes = plt.subplots(6, 4, figsize=(11.2, 9.2))
    fig.subplots_adjust(left=0.19, right=0.982, top=0.89, bottom=0.15, hspace=0.23, wspace=0.10)
    fig.text(
        0.025,
        0.964,
        "Does learned decision focus improve handoff coverage?",
        fontsize=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.025,
        0.934,
        "Matched evaluation at 512 starting layouts, 256 rollouts per layout and one training seed.",
        fontsize=10,
        color=MUTED,
    )
    for col, name in enumerate(
        ("Starting expert", "State-based upsampling", "Previous full policy", "Revised full policy")
    ):
        axes[0, col].set_title(name, fontsize=10, pad=7, weight="bold")
    for i, (e, n) in enumerate(CASES):
        folder = f"e{e:02d}"
        item = data[str(e)]
        full = item["arms"]["splice-adaptive"]
        with (
            np.load(previous / folder / "policy-heatmaps.npz") as old,
            np.load(current / folder / "policy-heatmaps.npz") as new,
        ):
            np.testing.assert_array_equal(old["blue"], new["blue"])
            np.testing.assert_array_equal(old["claw"], new["claw"])
            for j, (field, palette, norm) in enumerate(
                (("direction", DIRECTION, Normalize(0, 1)), ("clearance", SUCCESS, CLEARANCE_NORM))
            ):
                row = 2 * i + j
                np.testing.assert_allclose(old["control_" + field], new["control_" + field])
                for col, (provider, key) in enumerate(
                    (
                        (new, "source"),
                        (new, "control"),
                        (old, "splice-adaptive"),
                        (new, "splice-adaptive"),
                    )
                ):
                    ax = axes[row, col]
                    ax.set_facecolor(GAP)
                    for (lo, hi), z in zip(BANDS, provider[key + "_" + field], strict=True):
                        ax.imshow(
                            z,
                            extent=(lo, hi, -0.93, 0.93),
                            cmap=palette,
                            norm=norm,
                            aspect="auto",
                            origin="lower",
                            interpolation="nearest",
                        )
                    ax.set(xlim=(-0.95, 0.95), ylim=(-0.93, 0.93), xticks=[], yticks=[])
                    ax.spines[:].set(color="#a5a9ac", linewidth=0.5)
                    if col > 0:
                        v = (item["upsampling"], full["previous"], full["revised"])[col - 1]
                        caption = (
                            f"J₄  {v['J4_pct']:.2f}%"
                            if j == 0
                            else f"Clear  {v['clearance_pct']:.2f}%"
                        )
                        ax.text(
                            0.5,
                            0.5,
                            caption.replace("  ", "\n"),
                            transform=ax.transAxes,
                            ha="center",
                            va="center",
                            fontsize=8,
                            color=INK,
                            linespacing=1.3,
                        )
                pos = axes[row, 0].get_position()
                if j == 0:
                    fig.text(
                        0.018,
                        pos.y1 - 0.006,
                        DESIGNS[e][0],
                        va="top",
                        fontsize=10.6,
                        weight="bold",
                        color=INK,
                    )
                    fig.text(
                        0.018, pos.y1 - 0.028, f"{n:,} demos", va="top", fontsize=9.2, color=MUTED
                    )
                    fig.text(0.16, pos.y0 + 0.012, "Direction", ha="right", fontsize=9)
                else:
                    fig.text(0.16, pos.y0 + 0.012, "Clearance", ha="right", fontsize=9)
    for x, w, pal, norm, ticks, labels, title in (
        (
            0.19,
            0.29,
            DIRECTION,
            Normalize(0, 1),
            [0, 0.5, 1],
            ["Left only", "50/50", "Right only"],
            "Direction among successful clears",
        ),
        (
            0.56,
            0.36,
            SUCCESS,
            CLEARANCE_NORM,
            PROB,
            ["0%", "50%", "80%", "95%", "99%", "100%"],
            "Probability of clearance",
        ),
    ):
        bar = fig.colorbar(
            ScalarMappable(norm=norm, cmap=pal),
            cax=fig.add_axes([x, 0.084, w, 0.013]),
            orientation="horizontal",
            ticks=ticks,
        )
        bar.set_ticklabels(labels)
        bar.ax.tick_params(labelsize=8, length=2)
        bar.outline.set_linewidth(0.5)
        fig.text(x, 0.105, title, fontsize=9.5, weight="bold")
    fig.text(
        0.018,
        0.021,
        "Blue-block position increases rightward and claw position upward. Gray marks excluded starts. J₄ uses the raw rollout counts.",
        fontsize=9,
        color=MUTED,
    )
    fig.savefig(current / "version-heatmaps.png", dpi=175, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("current", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    draw(args.current, args.previous)
