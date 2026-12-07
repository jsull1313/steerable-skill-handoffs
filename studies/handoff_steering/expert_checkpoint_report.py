"""Verify every expected evaluation, collect the metrics and plot both learning axes."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from studies.handoff_steering.expert_checkpoints import BUDGETS, REPEATS, STEPS, write_rows
from studies.handoff_steering.expert_roster import TITLES
from studies.handoff_steering.expert_suite import ARMS

COLORS = ("#245d86", "#b75c2d")


def collect(root):
    grouped = {"classifier": [], "steerer": []}
    for policy, method in ARMS:
        expected = {("steerer", "on_policy")}
        if method == "proposal":
            expected.update({("classifier", panel) for panel in ("balanced", "on_policy")})
        for rep in range(REPEATS):
            for n in BUDGETS:
                file = root / "results" / policy / method / f"repeat-{rep}" / f"n{n:04}.csv"
                assert file.with_suffix(".pt").stat().st_size > 0
                with file.open() as handle:
                    rows = list(csv.DictReader(handle))
                expected_steps = {(s, p, t) for s, p in expected for t in STEPS}
                assert len(rows) == len(expected_steps)
                assert {(r["stage"], r["panel"], int(r["updates"])) for r in rows} == expected_steps
                for r in rows:
                    assert (r["policy"], r["method"], int(r["repeat"]), int(r["labeled_A"])) == (
                        policy,
                        method,
                        rep,
                        n,
                    )
                    assert int(r["successor_runs"]) == 2 * n
                    cols = (
                        ("B_delivery", "C_delivery", "delivery")
                        if r["stage"] == "steerer"
                        else ("B_accuracy", "C_accuracy", "accuracy", "B_brier", "C_brier", "brier")
                    )
                    assert all(0 <= float(r[k]) <= 1 for k in cols)
                    if r["stage"] == "steerer":
                        assert float(r["delivery"]) <= float(r["oracle"])
                    grouped[r["stage"]].append({k: v for k, v in r.items() if v != ""})
    return grouped


def plot(rows, out, stage, axis):
    # Every point uses the same eight training repeats and the same held-out candidates.
    by_data = axis == "labeled_A"
    ticks = BUDGETS if by_data else STEPS
    shown = (4, 16, 64, 256, 1024) if by_data else (0, 2, 8, 32, 128, 650)
    other, fixed = ("updates", 650) if by_data else ("labeled_A", 32)
    groups = {}
    oracles = {}
    clf = stage == "classifier"
    for r in rows:
        if int(r[other]) != fixed:
            continue
        series = r["panel"] if clf else r["method"]
        key = (r["policy"], series, int(r[axis]))
        groups.setdefault(key, []).append(float(r["accuracy" if clf else "delivery"]))
        if not clf:
            oracles[r["policy"]] = float(r["oracle"])
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.072, right=0.982, top=0.76, bottom=0.135, hspace=0.34, wspace=0.15)
    series = ("on_policy", "balanced") if clf else ("direct", "proposal")
    names = (
        ("Policy endpoints", "Balanced endpoints") if clf else ("Full rollout", "Classifier first")
    )
    for ax, (policy, title) in zip(axes.flat, TITLES.items(), strict=True):
        ax.set_title(title, fontsize=11, loc="left", weight="bold")
        if by_data:
            ax.set_xscale("log", base=2)
        else:
            ax.set_xscale("symlog", base=2, linthresh=1)
        ax.set_xticks(shown, [str(t) for t in shown])
        ax.set_ylim(-0.03, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="y", color="#e3e7e9", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#b0b9c0")
        ax.tick_params(length=2, labelsize=8)
        if not clf:
            ax.axhline(oracles[policy], linestyle=":", color="#343c43", linewidth=1.2)
        for key, color, ls in zip(series, COLORS, ("-", "--"), strict=True):
            points = [groups[policy, key, t] for t in ticks]
            assert all(len(a) == REPEATS for a in points)
            q1, q3 = np.quantile(points, [0.25, 0.75], axis=1)
            ax.fill_between(ticks, q1, q3, color=color, alpha=0.12, linewidth=0)
            ax.plot(ticks, np.mean(points, axis=1), color=color, ls=ls, lw=1.8)
    handles = [
        Line2D([], [], color=color, ls=style, label=name)
        for color, style, name in zip(COLORS, ("-", "--"), names, strict=True)
    ]
    if not clf:
        handles.append(Line2D([], [], color="#343c43", ls=":", label="Best available delivery"))
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.064, 0.868),
        frameon=False,
        ncol=len(handles),
        fontsize=9,
    )
    title = "Handoff classifier accuracy" if clf else "Steered delivery with four candidates"
    detail = (
        "After 650 updates at each labeled rollout budget"
        if by_data
        else "Optimizer checkpoints with 32 labeled rollouts"
    )
    fig.text(0.071, 0.934, title, fontsize=19, weight="bold")
    fig.text(
        0.072, 0.885, detail + "   ·   Mean and interquartile range across eight fits", fontsize=10
    )
    fig.text(
        0.53,
        0.048,
        "Labeled Skill A rollouts" if by_data else "Optimizer updates within stage",
        ha="center",
    )
    fig.text(
        0.017, 0.45, "Mean B/C accuracy" if clf else "Mean B/C delivery", rotation=90, va="center"
    )
    fig.savefig(out / f"{stage}-by-{axis}.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    out = root / "report"
    out.mkdir(exist_ok=True)
    for stage, rows in collect(root).items():
        write_rows(out / f"{stage}-checkpoints.csv", rows)
        for axis in ("labeled_A", "updates"):
            plot(rows, out, stage, axis)
        print(stage, len(rows), "evaluation rows", flush=True)


if __name__ == "__main__":
    main()
