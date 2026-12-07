"""Generate paired, physically indexed figures from native rollout records."""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze import BEST, CONT, PPO, REPORT, WAY, source_array
from core import OUT, metrics
from hindsight import transition_metrics
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from plunger_bc.datasets import PATTERNS
from plunger_bc.environment import PLUNGER, PURPLE
from plunger_bc.plots.patterns import DIRECTION, SUCCESS

plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 155}
)
NAMES = [
    "purple-side-split-w128-u240000",
    "wavy-boundary-w384-u240000",
    "plunger-ramp-w128-u60000",
    "right90-n50-u60000",
]
LABELS = [
    "Purple-side split\nw128 · 240k BC",
    "Wavy boundary\nw384 · 240k BC",
    "Plunger ramp\nw128 · 60k BC",
    "90% right demos\nw128 · 60k BC",
]


def surface(x, ax, cmap, vmin=0, vmax=1):
    grid = x.reshape(30, 32)
    ax.set_facecolor("#cbd0d6")
    dx = 0.045 / 2
    dy = 0.06 / 2
    for ix in [np.arange(15), np.arange(15, 30)]:
        ax.imshow(
            grid[ix, :].T,
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
            extent=(PURPLE[ix[0]] - dx, PURPLE[ix[-1]] + dx, PLUNGER[0] - dy, PLUNGER[-1] + dy),
        )
    ax.set_xlim(PURPLE[0] - dx, PURPLE[-1] + dx)
    ax.set_ylim(PLUNGER[0] - dy, PLUNGER[-1] + dy)
    ax.set_xticks([-0.95, 0, 0.95], ["−.95", "0", ".95"])
    ax.set_yticks([-0.93, 0, 0.93], ["−.93", "0", ".93"])
    ax.tick_params(labelsize=7, length=2, pad=2)
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)


def stochastic_data(name, key):
    f = OUT / "confirmation" / "s937601-n128" / key / name / "outcomes.npz"
    if f.exists():
        return np.load(f)["outcomes"]
    if key == "source":
        return source_array(name)
    mode, step = key.split("@")
    return np.load(OUT / "online" / (mode + "-" + PPO) / name / f"grid-{step}.npz")["outcomes"]


def panel_maps(variant=CONT + "-logistic"):
    titles = [
        "Imitation policy",
        "Lucas rarity PPO",
        "Conditional entropy PPO",
        "Readout-adapted motor",
    ]
    for field, cmap, filename in [
        ("right", DIRECTION, "paired-direction.png"),
        ("success", SUCCESS, "paired-success.png"),
    ]:
        fig, axes = plt.subplots(4, 4, figsize=(12.2, 9))
        fig.subplots_adjust(left=0.14, right=0.985, bottom=0.12, top=0.87, hspace=0.47, wspace=0.15)
        fig.suptitle(
            "Placement direction within each start"
            if field == "right"
            else "Native success within each start",
            x=0.036,
            ha="left",
            y=0.986,
            fontsize=21,
            fontweight="bold",
        )
        fig.text(
            0.036,
            0.933,
            "Initial purple position runs horizontally and plunger position vertically. Gray marks the gap. Both PPO methods use 1,536 outer updates.",
            color="#48505a",
            fontsize=10,
        )
        for i, (name, label) in enumerate(zip(NAMES, LABELS, strict=True)):
            for j, title in enumerate(titles):
                if j == 3:
                    ck = OUT / "waypoint" / variant / name / "best-branches.npz"
                    if not ck.exists():
                        ck = OUT / "waypoint" / WAY / name / "best-branches.npz"
                    o = np.load(ck)["outcomes"]
                    m = transition_metrics(o)
                else:
                    o = stochastic_data(
                        name, ["source", "rarity@1536", "conditional-entropy@1536"][j]
                    )
                    m = metrics(o)
                good = (o >= 0).sum(1)
                right = (o == 1).sum(1)
                values = (
                    np.divide(right, good, out=np.full(960, np.nan), where=good > 0)
                    if field == "right"
                    else good / o.shape[1]
                )
                ax = axes[i, j]
                surface(values, ax, cmap)
                if i == 0:
                    ax.set_title(title, pad=9, fontsize=11, fontweight="bold")
                if j == 0:
                    ax.set_ylabel(label, fontsize=9, fontweight="bold")
                if i != 3:
                    ax.tick_params(labelbottom=False)
                if j != 0:
                    ax.tick_params(labelleft=False)
                ax.set_xlabel(
                    f"R {100 * m['right']:.1f}%   ·   RMS {m['rmse']:.3f}   ·   success {100 * m['success']:.1f}%",
                    fontsize=8,
                )
        ax = fig.add_axes([0.29, 0.044, 0.46, 0.014])
        cb = fig.colorbar(
            ScalarMappable(norm=Normalize(0, 1), cmap=cmap),
            cax=ax,
            orientation="horizontal",
            ticks=[0, 0.5, 1],
        )
        cb.ax.set_xticklabels(
            ["All left", "50/50", "All right"] if field == "right" else ["0%", "50%", "100%"]
        )
        fig.savefig(REPORT / filename, bbox_inches="tight")
        plt.close(fig)


def factorial_map(rows):
    fig, axes = plt.subplots(1, 4, figsize=(17.2, 7.4), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.21, top=0.84, wspace=0.085)
    fields = ["bc_rmse", "lucas128_rmse", "entropy128_rmse", "lucas512_rmse"]
    fig.suptitle(
        "Starting-state imbalance across the 210 checkpoints",
        x=0.026,
        y=0.974,
        ha="left",
        fontweight="bold",
        fontsize=21,
    )
    fig.text(
        0.026,
        0.906,
        "Each tile is the finite-rollout-corrected RMS deviation from 50/50 across 960 starts. Parentheses identify the adaptation budget.",
        color="#48505a",
    )
    for ax, field, title in zip(
        axes,
        fields,
        [
            "Before fine-tuning",
            "Lucas rarity (128 updates)",
            "Conditional entropy (128 updates)",
            "Lucas rarity (512 updates)",
        ],
        strict=True,
    ):
        v = np.array([float(r[field]) if r.get(field) else np.nan for r in rows]).reshape(14, 15)
        ax.imshow(v, cmap="magma", vmin=0, vmax=0.5, aspect="auto", interpolation="nearest")
        ax.set_xticks(np.arange(15), ["2.4", "12", "60", "120", "240"] * 3, rotation=65, fontsize=7)
        ax.set_yticks(range(14), [p.replace("-", " ").title() for p in PATTERNS], fontsize=8)
        for x in [4.5, 9.5]:
            ax.axvline(x, color="white", lw=1.2)
        for x, txt in [(2, "w32"), (7, "w128"), (12, "w384")]:
            ax.text(
                x, -0.11, txt, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.tick_params(length=0)
    cax = fig.add_axes([0.35, 0.051, 0.35, 0.017])
    fig.colorbar(
        ScalarMappable(norm=Normalize(0, 0.5), cmap="magma"),
        cax=cax,
        orientation="horizontal",
        ticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5],
    )
    fig.text(0.875, 0.066, "BC budgets in thousands", ha="right", fontsize=8)
    fig.savefig(REPORT / "factorial-imbalance.png", bbox_inches="tight")
    plt.close(fig)


def speed(rows):
    fig, ax = plt.subplots(figsize=(8.9, 4.9))
    fields = [
        ("direct_first_exact", "Verified transfer, four-action decoder", "#8275a7"),
        ("sym_first_exact", "32 native episodes and reflection", "#388f9a"),
        ("way4_first_exact", "Calibrated teacher, four-action decoder", "#cc8648"),
        ("way1_first_exact", "Calibrated teacher, single-action decoder", "#7897b3"),
        ("final1_first_exact", "Final controller, mixed loss and continuous starts", "#153e5d"),
    ]
    ticks = [0, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    for key, label, color in fields:
        v = np.array(
            [int(r[key]) if r.get(key) is not None and r[key] != "" else np.inf for r in rows]
        )
        ax.step(
            range(len(ticks)),
            [np.sum(v <= u) for u in ticks],
            where="post",
            label=label,
            c=color,
            lw=2.3,
        )
    ax.set_xticks(range(len(ticks)), [str(t) for t in ticks], fontsize=8)
    ax.set_yticks([0, 50, 100, 150, 210])
    ax.set_ylim(-4, 217)
    ax.set_xlabel("Fine-tuning gradient updates")
    ax.set_ylabel("Source checkpoints passing all 960 starts")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("First measured exact grid balance", loc="left", fontsize=16, fontweight="bold")
    fig.tight_layout()
    fig.savefig(REPORT / "convergence.png")
    plt.close(fig)


def simulator_cost():
    def records(filename):
        with (REPORT / filename).open() as stream:
            return list(csv.DictReader(stream))

    adam = records("final-costs.csv")
    readout = records("readout-costs-and-validation.csv")
    own = records("self-only.csv")
    shared = records("shared-readout-three-seeds.csv")
    robust = {r["source"]: int(r["additional_episodes"]) for r in records("self-robust.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.9), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.78, bottom=0.25, wspace=0.12)
    fig.suptitle(
        "Simulator cost to reach an exact grid policy",
        x=0.04,
        y=0.967,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.872,
        "One donor calibration is shared across 210 students per seed. The right panel includes all selection queries.",
        color="#48505a",
    )

    def curve(ax, counts, label, color, style="-"):
        v = np.sort(counts)
        ax.step(
            v,
            100 * (np.arange(len(v)) + 1) / len(v),
            where="post",
            color=color,
            lw=2,
            ls=style,
            label=label,
        )

    for label, color, rows in [
        ("Adam, calibrated teacher", "#ac6257", adam),
        ("Readout fit, calibrated teacher", "#285c84", readout),
    ]:
        train = np.array([int(x["training_episodes"]) for x in rows])
        sel = np.array([int(x["selection_episodes"]) for x in rows])
        curve(axes[0], train, label, color)
        curve(axes[1], train + sel, label, color)
    shared_cost = np.array(
        [int(x["training_episodes"]) + int(x["donor_calibration"]) / 210 for x in shared]
    )
    shared_selected = np.array([int(x["selection_episodes"]) for x in shared])
    curve(axes[0], shared_cost, "Readout, shared teacher", "#cc850e", "-.")
    curve(axes[1], shared_cost + shared_selected, "Readout, shared teacher", "#cc850e", "-.")
    own_total = np.array([int(x["total_episodes_including_selection"]) for x in own])
    curve(axes[1], own_total, "Self-only, grid selection", "#55966e", "--")
    curve(
        axes[1],
        own_total + [robust[x["source"]] for x in own],
        "Self-only, continuous selection",
        "#716297",
        ":",
    )
    for ax, title in zip(
        axes,
        ["Training episodes and short probes", "Training plus selection and certification"],
        strict=True,
    ):
        ax.set_xscale("log")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Native simulator interactions")
        ax.grid(axis="both", alpha=0.15)
        ax.set_yticks([0, 25, 50, 75, 100])
    from matplotlib.ticker import NullFormatter

    axes[0].set_xticks([1, 4, 12, 32, 100, 300, 600], ["1", "4", "12", "32", "100", "300", "600"])
    axes[1].set_xticks([2000, 4000, 10000, 30000, 70000], ["2k", "4k", "10k", "30k", "70k"])
    for ax in axes:
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("Fitted policies within budget (%)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False, fontsize=8.5)
    fig.savefig(REPORT / "simulator-cost.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


def targets():
    d = OUT / "targets" / "s998321" / "grid"
    names = ["plunger-ramp", "balanced-shuffle", "constant-0.9", "asymmetric-wave"]
    fig, axes = plt.subplots(3, 4, figsize=(11, 6.3))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.855, bottom=0.12, wspace=0.18, hspace=0.23)
    fig.suptitle(
        "Prescribing a different placement distribution at each start",
        x=0.03,
        y=0.982,
        ha="left",
        fontweight="bold",
        fontsize=17,
    )
    for j, n in enumerate(names):
        with np.load(d / (n + ".npz")) as f:
            target = f["target"]
            o = f["outcomes"]
            b = f["branches"]
        exact = (1 - target) * (b[:, 0] == 1) + target * (b[:, 1] == 1)
        for i, (s, k) in enumerate(
            [
                (target, "Requested"),
                (exact, "Exact motor\nprobability"),
                ((o == 1).mean(1), f"{o.shape[1]} sampled\nepisodes/start"),
            ]
        ):
            surface(s, axes[i, j], DIRECTION)
            if i == 0:
                axes[i, j].set_title(n.replace("-", " ").title(), fontsize=10)
            if j == 0:
                axes[i, j].set_ylabel(k, fontsize=9, fontweight="bold")
            if j:
                axes[i, j].tick_params(labelleft=False)
            if i != 2:
                axes[i, j].tick_params(labelbottom=False)
    cax = fig.add_axes([0.32, 0.044, 0.38, 0.017])
    c = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=DIRECTION),
        cax=cax,
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    )
    c.ax.set_xticklabels(["All left", "50/50", "All right"])
    fig.savefig(REPORT / "arbitrary-targets.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default=BEST + "-irls")
    a = p.parse_args()
    with (REPORT / "factorial.csv").open() as f:
        rows = list(csv.DictReader(f))
    panel_maps(a.variant)
    factorial_map(rows)
    speed(rows)
    simulator_cost()
    targets()
