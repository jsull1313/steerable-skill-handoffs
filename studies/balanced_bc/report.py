"""Recompute paired learning curves, independently evaluated final results, and threshold times."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STEPS = (
    2500,
    5000,
    10000,
    20000,
    35000,
    50000,
    75000,
    100000,
    125000,
    150000,
    175000,
    200000,
    225000,
    250000,
)
NAMES = ("Ordinary", "Ordinary + EMA", "Decision-focused", "Decision-focused + EMA")
COLORS = ("#405f83", "#405f83", "#ae5935", "#ae5935")
LINES = ("--", "-", "--", "-")


def metrics(right, left, trials):
    n = right + left
    valid = n > 1
    mse = np.mean(0.25 - right[valid] * left[valid] / (n[valid] * (n[valid] - 1)))
    return dict(
        success_pct=100 * n.sum() / trials,
        right_pct=100 * right.sum() / n.sum(),
        rms_pp=100 * np.sqrt(max(0.0, mse)),
        signed_mse=mse,
        eligible_starts=int(valid.sum()),
        starts=len(right),
        trials=trials,
    )


def csv_out(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_panel(root, name, step, seed):
    parts = 8 if name != "screen" else 1
    rows, ids = [], []
    for i in range(parts):
        file = root / "eval" / f"{name}-{step}-{seed}-{i}.npz"
        if not file.exists():
            return None
        with np.load(file) as payload:
            assert payload["seed"] == seed and payload["step"] == step
            rows.append(payload["outcomes"])
            ids.extend(payload["ids"].tolist())
    expected = dict(grid=3840, heldout=512, screen=480)[name]
    assert len(ids) == len(set(ids)) == expected
    a = np.concatenate(rows, axis=1)
    assert (
        a.shape == (4, expected, 128 if name == "screen" else 256) and np.isin(a, [-1, 0, 1]).all()
    )
    return a


def render(rows, dest):
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(9, 6.7),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [1.45, 1]},
    )
    fig.suptitle("Learning a 50/50 placement at each start", fontsize=18, weight="bold")
    axes[0].set_title(
        "480 grid starts × 128 rollouts; bold lines show three-seed means, faint lines show seeds",
        fontsize=10,
    )
    for vi, variant in enumerate(NAMES):
        for ax, metric in zip(axes, ["rms_pp", "success_pct"], strict=True):
            for seed in range(3):
                part = [r for r in rows if r["variant"] == variant and r["seed"] == seed]
                ax.plot(
                    [r["updates"] / 1000 for r in part],
                    [r[metric] for r in part],
                    color=COLORS[vi],
                    ls=LINES[vi],
                    lw=0.7,
                    alpha=0.2,
                )
            x, y = [], []
            for step in STEPS:
                a = [r[metric] for r in rows if r["variant"] == variant and r["updates"] == step]
                if len(a) == 3:
                    x.append(step / 1000)
                    y.append(np.mean(a))
            ax.plot(x, y, color=COLORS[vi], ls=LINES[vi], lw=2, marker=".", label=variant)
    axes[0].set_ylabel("Corrected per-start RMS (pp)")
    axes[1].set_ylabel("Successful placements (%)")
    for ax, level in zip(axes, [2, 99.9], strict=True):
        ax.axhline(level, color="#5f6867", ls=":", lw=1)
        ax.grid(alpha=0.16)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=9, ncol=2, frameon=False)
    axes[1].set_xscale("log")
    ticks = [2.5, 5, 10, 20, 35, 50, 75, 100, 150, 250]
    axes[1].set_xticks(ticks, labels=[str(i) for i in ticks])
    axes[1].set_xlabel("Optimizer updates (thousands, log scale)")
    fig.savefig(dest / "learning-curves.png", dpi=180)
    plt.close(fig)


def main(root):
    screens = []
    final = []
    intermediate = []
    jk = {}
    for panel in ("screen", "grid", "heldout"):
        checkpoints = (
            STEPS
            if panel == "screen"
            else ([50000, 100000, STEPS[-1]] if panel == "heldout" else [STEPS[-1]])
        )
        for step in checkpoints:
            for seed in range(3):
                a = load_panel(root, panel, step, seed)
                if a is None:
                    continue
                for vi, y in enumerate(a):
                    rb = (y.reshape(len(y), 16, -1) == 1).sum(-1)
                    lb = (y.reshape(len(y), 16, -1) == 0).sum(-1)
                    r, left = rb.sum(1), lb.sum(1)
                    fit = "ordinary" if vi < 2 else "focus"
                    timing = root / "fits" / f"{fit}-{seed}" / f"time-{step}.json"
                    seconds = json.loads(timing.read_text())["seconds"] if timing.exists() else None
                    row = dict(
                        panel=panel,
                        variant=NAMES[vi],
                        seed=seed,
                        updates=step,
                        fit_seconds=seconds,
                        **metrics(r, left, y.size),
                    )
                    if panel == "screen":
                        screens.append(row)
                    elif step != STEPS[-1]:
                        intermediate.append(row)
                    else:
                        jk[panel, seed, vi] = np.array(
                            [
                                metrics(r - rb[:, b], left - lb[:, b], y.size * 15 // 16)["rms_pp"]
                                for b in range(16)
                            ]
                        )
                        final.append(row)
    if screens:
        csv_out(root / "screen.csv", screens)
        render(screens, root)
    if final:
        csv_out(root / "final.csv", final)
    if intermediate:
        csv_out(root / "intermediate-heldout.csv", intermediate)
    if len(screens) != 168 or len(final) != 24 or len(intermediate) != 24:
        print(
            "Available rows (screen / final / intermediate)",
            len(screens),
            len(final),
            len(intermediate),
        )
        return
    means = []
    for panel, step in [
        ("heldout", 50000),
        ("heldout", 100000),
        ("grid", 250000),
        ("heldout", 250000),
    ]:
        for name in NAMES:
            group = [
                r
                for r in intermediate + final
                if r["panel"] == panel and r["updates"] == step and r["variant"] == name
            ]
            assert len(group) == 3 and all(r["eligible_starts"] == r["starts"] for r in group)
            means.append(
                dict(
                    panel=panel,
                    updates=step,
                    variant=name,
                    mean_rms_pp=np.mean([r["rms_pp"] for r in group]),
                    mean_success_pct=np.mean([r["success_pct"] for r in group]),
                    mean_right_pct=np.mean([r["right_pct"] for r in group]),
                    seed0_rms_pp=group[0]["rms_pp"],
                    seed1_rms_pp=group[1]["rms_pp"],
                    seed2_rms_pp=group[2]["rms_pp"],
                )
            )
    csv_out(root / "comparison.csv", means)
    reach = []
    for name in NAMES:
        for seed in range(3):
            rows = [r for r in screens if r["variant"] == name and r["seed"] == seed]
            eligible = [r["rms_pp"] <= 2 and r["success_pct"] >= 99.9 for r in rows]
            hits = [r for i, r in enumerate(rows[:-1]) if eligible[i] and eligible[i + 1]]
            reach.append(
                dict(
                    variant=name,
                    seed=seed,
                    first_pair_updates=hits[0]["updates"] if hits else None,
                    first_pair_fit_seconds=hits[0]["fit_seconds"] if hits else None,
                    num_passing_checkpoints=sum(eligible),
                )
            )
    csv_out(root / "time-to-threshold.csv", reach)
    contrasts = []
    for panel in ("grid", "heldout"):
        for a, b in [(1, 0), (2, 0), (3, 0), (3, 1), (3, 2)]:
            d = []
            blocks = []
            for seed in range(3):
                z = {r["variant"]: r for r in final if r["panel"] == panel and r["seed"] == seed}
                d.append(z[NAMES[a]]["rms_pp"] - z[NAMES[b]]["rms_pp"])
                blocks.append(jk[panel, seed, a] - jk[panel, seed, b])
            boot = np.mean(blocks, axis=0)
            se = np.sqrt(15 * boot.var())
            contrasts.append(
                dict(
                    panel=panel,
                    variant=NAMES[a],
                    reference=NAMES[b],
                    delta_rms_pp=np.mean(d),
                    seed0=d[0],
                    seed1=d[1],
                    seed2=d[2],
                    paired_mc_se=se,
                )
            )
    csv_out(root / "paired-contrasts.csv", contrasts)
    print(
        "All 168 screen, 24 independent final, and 24 intermediate continuous-panel rows verified."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
