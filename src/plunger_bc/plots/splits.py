"""Aggregate and scene-level figures for the balanced and 90%-right study."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from ..datasets import SIZES
from ..environment import PURPLE

NAMES = ("even", "right90")
STEPS = (2400, 12000, 60000)


def label(split, n, u):
    return f"{split}-n{n}-u{u}"


def plot_results(records, title, path, *, differences=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2, 2, figsize=(8.6, 6.3), layout="constrained", sharex=True, sharey=True
    )
    cells = {(r["split"], int(r["trajectories_per_layout"]), int(r["updates"])): r for r in records}
    metrics = ("success", "right_given_success")
    max_difference = max(abs(float(r[m])) for r in records for m in metrics) if differences else 0
    limit = max(0.01, np.ceil(100 * max_difference) / 100) if differences else 1
    for i, split in enumerate(NAMES):
        for ax, metric in zip(axes[i], metrics, strict=True):
            data = np.array([[float(cells[split, n, u][metric]) for u in STEPS] for n in SIZES])
            ax.imshow(
                data,
                vmin=-limit if differences else 0,
                vmax=limit,
                cmap="RdBu" if differences else "Blues",
                aspect="auto",
            )
            for (y, x), v in np.ndenumerate(data):
                value = f"{100 * v:+.2f}" if differences else f"{v:.1%}"
                ax.text(
                    x,
                    y,
                    value,
                    ha="center",
                    va="center",
                    color="white" if abs(v) > 0.58 * limit else "#162c40",
                )
            ax.set_xticks(range(3), ["2,400", "12,000", "60,000"])
            ax.set_yticks(range(3), SIZES)
            if i == 1:
                ax.set_xlabel("Optimizer updates")
        axes[i, 0].set_ylabel(
            ("50/50 demos" if i == 0 else "90% right demos") + "\nTrajectories per layout"
        )
    axes[0, 0].set_title("Successful placement")
    axes[0, 1].set_title("Right among successes")
    fig.suptitle(title)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def scene_plot(run, dest, split):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        3, 3, figsize=(10, 7.2), sharex=True, sharey=True, layout="constrained"
    )
    for i, n in enumerate(SIZES):
        for j, u in enumerate(STEPS):
            ax = axes[i, j]
            with np.load(run / "outcomes/grid" / f"{label(split, n, u)}.npz") as data:
                o = data["outcomes"]
            good = (o >= 0).sum(2)
            pct = np.divide((o == 1).sum(2), good, out=np.full(good.shape, np.nan), where=good > 0)
            ax.set_facecolor("#e7e7e7")
            for indices in np.split(np.arange(len(PURPLE)), 2):
                im = ax.imshow(
                    pct[indices].T,
                    origin="lower",
                    aspect="auto",
                    vmin=0,
                    vmax=1,
                    cmap="coolwarm",
                    interpolation="nearest",
                    extent=(PURPLE[indices[0]] - 0.0225, PURPLE[indices[-1]] + 0.0225, -0.96, 0.96),
                )
            ax.set_xlim(-1, 1)
            ax.set_ylim(-0.96, 0.96)
            if i == 0:
                ax.set_title(f"{u:,} updates")
            if j == 0:
                ax.set_ylabel(f"{n} demos / scene\nPlunger center")
            if i == 2:
                ax.set_xlabel("Purple center")
            ax.set_xticks([-0.95, 0, 0.95])
            ax.set_yticks([-0.93, 0, 0.93])
    fig.suptitle(
        ("50/50 demonstrations" if split == "even" else "90%-right demonstrations")
        + " · 32 policy rollouts per starting scene"
    )
    fig.colorbar(
        im,
        ax=axes,
        label="Right placements among successes",
        ticks=[0, 0.25, 0.5, 0.75, 1],
        shrink=0.8,
    )
    fig.savefig(
        dest / ("balanced-by-scene.png" if split == "even" else "right90-by-scene.png"), dpi=150
    )
    plt.close(fig)


def trends(run, dest):
    with (run / "held-out.csv").open() as f:
        rows = list(csv.DictReader(f))
    colors = {10: "#126883", 20: "#af4c26", 50: "#795091"}
    splits = [("even", 0.5, "50/50 demos"), ("right90", 0.9, "90%-right demos")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), layout="constrained")
    output = []
    for row, (split, target, title) in enumerate(splits):
        for size, color in colors.items():
            subset = sorted(
                (
                    r
                    for r in rows
                    if r["split"] == split and int(r["trajectories_per_layout"]) == size
                ),
                key=lambda r: int(r["updates"]),
            )
            success, share, scene_rms = [], [], []
            for r in subset:
                with np.load(run / "outcomes/held-out" / f"{r['name']}.npz") as data:
                    o = data["outcomes"]
                good = (o >= 0).sum(1)
                assert good.min() > 1
                p = (o == 1).sum(1) / good
                # Conditional on good, Var(p_hat) has unbiased estimator p_hat*(1-p_hat)/(good-1).
                mse = np.mean((p - target) ** 2 - p * (1 - p) / (good - 1))
                success.append(float(r["success"]))
                share.append(float(r["right_given_success"]))
                scene_rms.append(np.sqrt(max(0.0, mse)))
                output.append(
                    dict(
                        name=r["name"],
                        updates=r["updates"],
                        demos=size,
                        split=split,
                        success=success[-1],
                        right_given_success=share[-1],
                        absolute_ratio_error=abs(share[-1] - target),
                        scene_rms_error=scene_rms[-1],
                        both_seen=r["fraction_scenes_both_seen"],
                    )
                )
            for ax, values in zip(axes[row], (success, share, scene_rms), strict=True):
                ax.plot(
                    range(3),
                    100 * np.array(values),
                    marker="o",
                    ms=5,
                    lw=2,
                    c=color,
                    label=f"{size} demos / scene",
                )
        for ax in axes[row]:
            ax.set_xticks(range(3), ["2,400", "12,000", "60,000"])
            ax.set_xlim(-0.12, 2.12)
            ax.yaxis.grid(True, lw=0.7, color="#ddd")
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(length=0)
            if row == 1:
                ax.set_xlabel("Optimizer updates")
        axes[row, 0].set_ylabel(title, fontsize=11, weight="bold")
        axes[row, 0].set_ylim(95, 100.4)
        axes[row, 0].yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        axes[row, 1].set_ylim((30, 65) if split == "even" else (88, 101))
        axes[row, 1].axhline(100 * target, ls="--", c="#464646", lw=1)
        axes[row, 1].yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        axes[row, 2].set_ylim(0, 19)
    for ax, title in zip(
        axes[0],
        ("Successful placement", "Right among successes", "Within-scene split error (RMS, pp)"),
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=12)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False
    )
    fig.savefig(dest / "training-trends.png", dpi=155)
    plt.close(fig)
    with (dest / "training-trends.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)


def generate(run, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with (run / "held-out.csv").open() as f:
        held = list(csv.DictReader(f))
    with (run / "grid.csv").open() as f:
        grid = {r["model"]: r for r in csv.DictReader(f)}
    on, changes = [], []
    for row in held:
        settings = {k: row[k] for k in ("split", "trajectories_per_layout", "updates")}
        r = grid[row["name"]]
        if r["sha256"] != row["checkpoint_sha256"]:
            raise ValueError("Checkpoint mismatch")
        on.append(
            dict(settings, success=r["success"], right_given_success=r["right_given_success"])
        )
        changes.append(
            dict(
                settings,
                **{k: float(row[k]) - float(r[k]) for k in ("success", "right_given_success")},
            )
        )
    plot_results(
        held, "Plunger diffusion policies on 256 continuous held-out layouts", dest / "held-out.png"
    )
    plot_results(
        on, "Plunger diffusion policies on 960 training-grid layouts", dest / "on-grid.png"
    )
    plot_results(
        changes,
        "Off-grid minus on-grid rates (percentage points)",
        dest / "held-out-minus-grid.png",
        differences=True,
    )
    for split in NAMES:
        scene_plot(run, dest, split)
    trends(run, dest)
