"""Retrospective labeled-rollout learning curves on the frozen eight-expert OSCAR banks."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from studies.handoff_steering.expert_full_rollouts import proposal_indices, proposals
from studies.handoff_steering.expert_roster import EIGHT_DEST, TITLES
from studies.handoff_steering.learned_comparison import fit, load_data

BUDGETS = (4, 8, 16, 32, 64, 128, 256)
REPEATS = 8
K = 4


def evaluate(scorer, x, outcomes):
    with torch.inference_mode():
        scores = scorer(x).numpy().reshape(outcomes.shape)
    picks = scores.argmax(axis=1)
    chosen = outcomes[np.arange(len(picks))[:, None], picks, np.arange(2)]
    base = outcomes[:, 0].mean()
    oracle = outcomes.any(axis=1).mean()
    assert base == 0.5
    gain = (chosen.mean() - base) / (oracle - base) if oracle > base else None
    return dict(
        delivery=chosen.mean(),
        B=chosen[:, 0].mean(),
        C=chosen[:, 1].mean(),
        baseline=base,
        oracle=oracle,
        fraction_of_gain=gain,
    )


def run_policy(job):
    root, policy = job
    torch.set_num_threads(1)
    train, extra, test = (load_data(root / f"{split}.npz") for split in ("train", "extra", "test"))
    x, labels, _, _ = proposals(train, policy)
    y = labels[:, 0]
    train_idx, _ = proposal_indices(train, policy)
    endpoints = train["endpoint"][train_idx][:, 0]
    extra_x, extra_labels, _, _ = proposals(extra, policy)
    extra_idx, _ = proposal_indices(extra, policy)
    extra_endpoints = torch.from_numpy(extra["endpoint"][extra_idx][:, 0])
    assert extra_labels is None and len(extra_x) == 2048
    # Use the first four proposals of each archived eight-candidate test pool.
    for key in ("uniforms", "chunks", "delivered", "ending"):
        test[key] = test[key][:, :K]
    test_x, outcomes, _, _ = proposals(test, policy)
    assert outcomes.shape == (384, 4, 2)
    # In a deterministic policy every candidate has the same outcome for each request.
    # Delivery and scoring have no dependence on training budget in these two controls.
    if policy in ("checker32", "yellow"):
        assert (outcomes == outcomes[:, :1]).all()
        return []
    results = []
    for repeat in range(REPEATS):
        ids = np.random.default_rng(710100 + repeat).permutation(len(y))
        for n in BUDGETS:
            subset = ids[:n]
            scorer = fit(x[subset], y[subset], 731 + 2 * repeat)
            direct = evaluate(scorer, test_x, outcomes)
            classifier = fit(endpoints[subset], y[subset], 732 + 2 * repeat)
            with torch.inference_mode():
                soft = classifier(extra_endpoints).sigmoid().numpy()
            scorer = fit(extra_x, soft, 731 + 2 * repeat)
            proposal = evaluate(scorer, test_x, outcomes)
            for method, row in (("direct", direct), ("proposal", proposal)):
                results.append(
                    dict(
                        policy=policy,
                        method=method,
                        repeat=repeat,
                        labeled_A=n,
                        successor_runs=2 * n,
                        A_only=2048 if method == "proposal" else 0,
                        **row,
                    )
                )
    return results


def plot_curves(rows):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    colors = {"direct": "#185C87", "proposal": "#B34B28"}
    methods = {"direct": "Full rollout", "proposal": "Classifier first"}
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 5.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, bottom=0.135, right=0.98, top=0.737, wspace=0.14, hspace=0.38)
    policies = list(dict.fromkeys(row["policy"] for row in rows))
    lower_bounds = [0.0]
    for ax, policy in zip(axes.ravel(), policies, strict=True):
        ax.axhline(0.95, color="#778089", lw=0.85, ls=(0, (3, 3)), zorder=1)
        for method, color in colors.items():
            fits = [
                [
                    float(r["fraction_of_gain"])
                    for r in rows
                    if r["policy"] == policy and r["method"] == method and int(r["labeled_A"]) == n
                ]
                for n in BUDGETS
            ]
            lower, upper = np.quantile(fits, [0.25, 0.75], axis=1)
            lower_bounds.append(min(lower))
            ax.fill_between(BUDGETS, lower, upper, color=color, alpha=0.12, linewidth=0)
            ax.plot(
                BUDGETS,
                np.mean(fits, axis=1),
                color=color,
                label=methods[method],
                marker="o" if method == "direct" else "s",
                ms=3,
                lw=1.6,
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(BUDGETS, [str(n) for n in BUDGETS])
        ax.set_xlim(3.6, 282)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#a9b2b7")
        ax.tick_params(labelsize=8, length=2, color="#a9b2b7")
        ax.set_title(TITLES[policy], size=11, loc="left", weight="bold")
    axes[0, 0].set_ylim(np.floor(min(lower_bounds) * 10) / 10 - 0.025, 1.04)
    fig.text(
        0.075,
        0.925,
        "How quickly does the steerer recover the available gain?",
        size=17,
        weight="bold",
        color="#202e37",
    )
    fig.text(
        0.075,
        0.865,
        "Four candidates per request. Shading shows the interquartile range across eight fits. Dashes mark 95%.",
        size=9,
        color="#435664",
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower right",
        bbox_to_anchor=(0.989, 0.795),
        frameon=False,
        ncol=2,
        fontsize=9,
    )
    fig.text(0.525, 0.055, "Labeled Skill A rollouts", ha="center", size=10)
    fig.text(0.015, 0.47, "Fraction of available delivery gain", va="center", rotation=90, size=10)
    fig.savefig(EIGHT_DEST / "rollout-learning-curves.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        groups = pool.map(run_policy, [(args.bank, policy) for policy in TITLES])
        rows = [row for group in groups for row in group]
    assert len(rows) == 6 * 2 * len(BUDGETS) * REPEATS
    with (EIGHT_DEST / "rollout-learning-curves.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    plot_curves(rows)


if __name__ == "__main__":
    main()
