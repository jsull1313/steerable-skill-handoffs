"""Verify the dense sweep and plot observed delivery at each individual training budget."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plunger_bc.files import digest, read, record
from studies.atlas_bc.experts import BANDS, right_probability
from studies.handoff_steering.atlas_five import POLICIES, ROOT
from studies.handoff_steering.expert_roster import uniform_four_rollout_scores
from studies.handoff_steering.learned_comparison import load_data
from studies.successor_conditioning.compare import LAYOUT_SEED, LAYOUTS, NOISE_SEED
from studies.successor_conditioning.dense_budgets import METHODS, cell_directory

OUT = Path("experiments/handoff-steering/successor-conditioning/dense-budgets")


def collect(reference):
    rows = []
    differences = []
    source = read(reference / "experiments/handoff-steering/successor-conditioning/launch.json")
    for idx, name in POLICIES.items():
        training_path = ROOT / f"actor-{idx:02d}" / "labeled.npz"
        train = load_data(training_path)
        bank_hash = digest(training_path)
        previous = reference / "outputs/successor-conditioning" / f"actor-{idx:02d}"
        native = load_data(previous / "native.npz")
        starts = native["starts"]
        assert starts.shape == (LAYOUTS, 2)
        assert set(map(tuple, starts)).isdisjoint(map(tuple, train["starts"]))
        assert bank_hash == source["actors"][str(idx)]["bank_sha256"]
        for n in range(1, 257):
            for method in METHODS:
                directory = cell_directory(idx, n, method)
                detail = read(directory / "result.json")
                assert (
                    detail["actor"],
                    detail["method"],
                    detail["n"],
                    detail["repeat"],
                    detail["seed"],
                ) == (idx, method, n, 0, 731)
                assert detail["bank_sha256"] == bank_hash
                assert detail["actor_sha256"] == source["actors"][str(idx)]["actor_sha256"]
                cost = detail["cost"]
                assert cost["A"] == cost["A_labeled"] == n and cost["A_only"] == 0
                for task, col in (("B", 0), ("C", 1)):
                    assert cost[task] == (train["successor_steps"][:n, col] > 0).sum()
                    assert cost[task + "_steps"] == train["successor_steps"][:n, col].sum()
                assert cost["A_steps"] == train["a_steps"][:n].sum()
                with np.load(directory / "trials.npz") as trial:
                    np.testing.assert_array_equal(trial["starts"], starts)
                    hits = trial["delivered"]
                    assert hits.dtype == bool and hits.shape == (LAYOUTS, 2)
                    clear = trial["ending"] >= 0
                    assert not hits[~clear].any()
                    np.testing.assert_array_equal(trial["successor_steps"] > 0, clear)
                    draws = 4 if method == "direct" else 1
                    np.testing.assert_array_equal(
                        trial["motor_draws"], draws * ((trial["a_steps"] + 3) // 4)
                    )
                assert detail["delivery"] == hits.mean()
                np.testing.assert_array_equal([detail["B"], detail["C"]], hits.mean(axis=0))
                if n in (16, 64, 256):
                    with np.load(previous / f"n{n}-{method}-r0" / "trials.npz") as old:
                        differences.append(
                            dict(
                                actor=idx,
                                n=n,
                                method=method,
                                changed_requests=int(np.count_nonzero(old["delivered"] != hits)),
                                delta_pp=100 * (hits.mean() - old["delivered"].mean()),
                            )
                        )
                rows.append(
                    dict(
                        actor=idx,
                        policy=name,
                        labeled_A=n,
                        method=method,
                        train_B=cost["B"],
                        train_C=cost["C"],
                        train_A_steps=cost["A_steps"],
                        train_B_steps=cost["B_steps"],
                        train_C_steps=cost["C_steps"],
                        requested_B=LAYOUTS,
                        requested_C=LAYOUTS,
                        delivered_B=int(hits[:, 0].sum()),
                        delivered_C=int(hits[:, 1].sum()),
                        mean_delivery_pct=100 * hits.mean(),
                        unsteered_delivery_pct=100 * native["delivered"].mean(),
                    )
                )
    assert len(rows) == 2560 and len(differences) == 30
    return rows, differences


def plot(rows):
    fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(12, 6.4))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.83, bottom=0.16, wspace=0.13, hspace=0.33)
    expert_scores = uniform_four_rollout_scores(POLICIES, right_probability, BANDS)
    expert_mean = np.mean(list(expert_scores.values()))
    budgets = np.arange(1, 257)
    for ax, (idx, title) in zip(
        axes.flat, [(None, "Mean across five policies"), *POLICIES.items()], strict=True
    ):
        subset = [r for r in rows if idx is None or r["actor"] == idx]
        baseline = np.mean([r["unsteered_delivery_pct"] for r in subset])
        for method, label, color in zip(
            METHODS, ("Direct steerer", "Goal-conditioned A"), ("#096f67", "#5147a0"), strict=True
        ):
            values = [
                np.mean(
                    [
                        r["mean_delivery_pct"]
                        for r in subset
                        if r["labeled_A"] == n and r["method"] == method
                    ]
                )
                for n in budgets
            ]
            ax.plot(budgets, values, color=color, lw=1.15, label=label)
        ax.axhline(baseline, color="#727272", ls=":", lw=1.3, label="Unsteered A", zorder=0)
        expert_pct = 100 * (expert_mean if idx is None else expert_scores[idx])
        ax.axhline(
            expert_pct,
            color="#a94c13",
            ls="--",
            lw=1.6,
            label="Source expert oracle (4 full rollouts)",
            zorder=1,
        )
        ax.set_title(f"Oracle {expert_pct:.2f}%", loc="right", fontsize=9, color="#94420f")
        ax.set_title(title, fontsize=11, fontweight="bold" if idx is None else "normal", loc="left")
        ax.set_xlim(-2, 259)
        ax.set_ylim(0, 100)
        ax.set_xticks([1, 64, 128, 192, 256])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.90", lw=0.7)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("0.76")
    fig.suptitle("Executed delivery at every labeled rollout budget", fontsize=16, y=0.98)
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=4,
        frameon=False,
    )
    fig.supylabel("Mean delivery (%)", x=0.02, fontsize=11)
    fig.supxlabel("Labeled A rollouts", y=0.072, fontsize=11)
    fig.text(
        0.09,
        0.012,
        "Each fit uses one training seed and tests both requests on 1,024 layouts.\n"
        "The oracle picks a compatible ending from four independent expert trajectories at the same start. "
        "The direct steerer replans every four actions.",
        color="0.25",
        fontsize=9,
    )
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"mean-delivery.{ext}", dpi=180, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def report(reference):
    rows, overlaps = collect(reference)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "mean-delivery.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows)
    record(
        OUT / "run.json",
        dict(
            directory=str(Path.cwd()),
            source_run=str(reference),
            array_job=(Path("job.id").read_text().strip()),
            cells=len(rows),
            evaluation_requests=len(rows) * LAYOUTS * 2,
            training_seed=731,
            layout_seed=LAYOUT_SEED,
            noise_seed=NOISE_SEED,
            source_manifest=digest(Path("dense.sha256")),
            overlap_with_original_fits=overlaps,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    report(parser.parse_args().reference)
