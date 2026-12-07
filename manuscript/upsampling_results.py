"""Render the labeled-BC budget sweep from the paper's archived measurements."""

import csv
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from plunger_bc.plots.colors import DIRECTION, GAP, INK, MUTED
from studies.atlas_bc.experts import BANDS, right_probability

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "upsampling"
FIGURES = HERE / "figures"
TABLES = HERE / "tables"
BUDGETS = (1_000, 10_000, 100_000, 1_000_000)


def write_tables(rows):
    aggregate = []
    for n in BUDGETS:
        supported = [
            r for r in rows if int(r["demonstrations"]) == n and r["supported_groups"] == "4"
        ]
        values = {
            v: [float(r["rms_pp"]) for r in supported if r["weights"] == v] for v in ("raw", "ema")
        }
        assert all(len(scores) == 14 for scores in values.values())
        aggregate.append(
            f"{n:,} & {median(values['raw']):.2f} & {median(values['ema']):.2f} & "
            f"{sum(x <= 2 for x in values['ema'])}/14"
        )
    scores = {
        (int(r["expert"]), int(r["demonstrations"])): float(r["rms_pp"])
        for r in rows
        if r["weights"] == "ema"
    }
    roster = {int(r["expert"]): r["name"] for r in rows}
    detail = []
    for expert in [e for e in roster if e != 4] + [4]:
        name = roster[expert].replace("%", r"\%")
        if expert == 4:
            detail.append(r"\midrule")
        detail.append(
            name + " & " + " & ".join(f"{scores[expert, n]:.2f}" for n in BUDGETS) + r" \\"
        )
    separator = r" \\" + "\n"
    (TABLES / "bc-budgets.tex").write_text(separator.join(aggregate) + "\n")
    detail[-1] = detail[-1].removesuffix(r" \\")
    (TABLES / "bc-expert-errors.tex").write_text("\n".join(detail) + "\n")
    return scores


def layout_map(ax, values, *, coordinates=False, claw=False):
    ax.set_facecolor(GAP)
    for (lo, hi), band in zip(BANDS, values, strict=True):
        ax.imshow(
            band,
            extent=(lo, hi, -0.93, 0.93),
            origin="lower",
            aspect="auto",
            cmap=DIRECTION,
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
    ax.set(
        xlim=(-0.95, 0.95),
        ylim=(-0.93, 0.93),
        xticks=[-0.95, 0.95] if coordinates else [],
        yticks=[-0.93, 0.93] if claw else [],
    )
    ax.tick_params(length=2, pad=1.5, labelsize=6.9, colors=MUTED)
    if coordinates:
        ax.get_xticklabels()[0].set_ha("left")
        ax.get_xticklabels()[-1].set_ha("right")
    ax.spines[:].set(color=MUTED, linewidth=0.5)


def probability_key(fig, position):
    bar = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=DIRECTION),
        cax=fig.add_axes(position),
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    )
    bar.ax.set_xticklabels(["0% right", "50%", "100% right"])
    bar.ax.tick_params(labelsize=7.7, length=2, pad=2, colors=MUTED)
    bar.outline.set(linewidth=0.5, edgecolor=MUTED)


def clone_maps(grids, scores):
    fig = plt.figure(figsize=(7.2, 3.18))
    panels = fig.add_gridspec(
        2, 4, left=0.177, right=0.990, bottom=0.235, top=0.90, hspace=0.43, wspace=0.12
    )
    for row, (expert, label) in enumerate([(17, "99% right"), (18, "Fine\nspeckles A")]):
        for col, n in enumerate(BUDGETS):
            ax = fig.add_subplot(panels[row, col])
            layout_map(
                ax,
                grids[f"clone_{expert}_{n}"],
                coordinates=(row == 1 and col == 0),
                claw=(col == 0),
            )
            if row == 0:
                ax.set_title(f"{n:,}", fontsize=10, pad=4.5)
            if col == 0:
                pos = ax.get_position()
                fig.text(
                    0.012, (pos.y0 + pos.y1) / 2, label, va="center", fontsize=9.4, weight="bold"
                )
            if row == col == 0:
                ax.scatter(
                    *grids["rare_left_1k"].T,
                    s=11,
                    facecolors="none",
                    edgecolors="black",
                    linewidths=0.8,
                )
            ax.text(
                0.5,
                -0.10,
                f"{scores[expert, n]:.2f} pp",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8.3,
                color=INK,
            )
    fig.text(0.584, 0.995, "Demonstrations per expert", ha="center", va="top", fontsize=9)
    probability_key(fig, [0.372, 0.091, 0.37, 0.032])
    fig.savefig(FIGURES / "bc-upsampling-maps.pdf", dpi=300)
    plt.close(fig)


def expert_fit(grids, source):
    fig = plt.figure(figsize=(7.2, 3.82))
    panels = fig.add_gridspec(1, 5, left=0.073, right=0.988, bottom=0.63, top=0.945, wspace=0.16)
    for col, (title, values) in enumerate(
        [("Known expert", grids["truth"])]
        + [(f"{n:,} demos", grids[f"source_{n}"]) for n in BUDGETS]
    ):
        ax = fig.add_subplot(panels[0, col])
        layout_map(ax, values, claw=col == 0)
        ax.set_title(title, pad=5, fontsize=9.8)
        if col == 0:
            ax.set_ylabel("Claw", fontsize=8, labelpad=0)
            ax.plot(BANDS[1], [0, 0], color=INK, dashes=[2, 2], lw=0.9)
        else:
            rms = source["fits"][col - 1]["rms_pp"]
            ax.text(
                0.5,
                -0.065,
                f"{rms:.2f} pp",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8.3,
            )
    probability_key(fig, [0.387, 0.517, 0.29, 0.023])
    cuts = fig.add_gridspec(1, 2, left=0.105, right=0.98, bottom=0.154, top=0.378, wspace=0.25)
    blue, claw = grids["blue"][1], grids["claw"]
    j = np.searchsorted(claw, 0)
    truth = right_probability(source["source_expert"], blue, np.zeros_like(blue))
    for col, n in enumerate((BUDGETS[0], BUDGETS[-1])):
        ax = fig.add_subplot(cuts[0, col])
        grid = grids[f"source_{n}"][1]
        profile = (grid[j - 1] + grid[j]) / 2
        ax.plot(blue, truth, color=INK, lw=1.15, label="Known expert")
        ax.plot(blue, profile, color="#b45424", lw=1.5, label="Fit to demonstrations", ls="--")
        ax.set(xlim=BANDS[1], ylim=(0, 1), xticks=[0.32, 0.63, 0.95], yticks=[0, 0.5, 1])
        ax.set_yticklabels(["0%", "50%", "100%"] if col == 0 else [])
        ax.tick_params(length=2, pad=2, colors=MUTED, labelsize=7.5)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set(color=MUTED, linewidth=0.6)
        ax.set_title(f"{n:,} demos at claw position zero", fontsize=8.7, pad=4)
        if col == 0:
            ax.set_ylabel("Right share", fontsize=8)
    fig.text(0.54, 0.084, "Initial blue position", fontsize=8.4, ha="center")
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.54, -0.001),
        frameon=False,
        ncol=2,
        fontsize=8.3,
    )
    fig.savefig(FIGURES / "bc-expert-bank-fits.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update(
        {"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42}
    )
    with (DATA / "budget-results.csv").open() as f:
        scores = write_tables(list(csv.DictReader(f)))
    source = json.loads((DATA / "source-fits.json").read_text())
    with np.load(DATA / "direction-maps.npz") as grids:
        clone_maps(grids, scores)
        expert_fit(grids, source)
