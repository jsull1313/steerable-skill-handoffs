"""Compare executed delivery and native four-rollout availability on paired layouts."""

from pathlib import Path

import matplotlib
import numpy as np
import torch

from plunger_bc.files import digest, read, record
from plunger_bc.rollout_evaluation import availability
from studies.handoff_steering.fair_rollout_critic import (
    NATIVE_REPEATS,
    REFERENCE_NOISE_SEED,
    TEST_LAYOUT_SEED,
    TEST_LAYOUTS,
    TEST_NOISE_SEED,
    K,
)
from studies.handoff_steering.learned_comparison import TASKS, load_data
from studies.handoff_steering.rollouts import sample_scenes

BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 3078106
MARGIN = 0.01


def native_availability(starts, endings):
    """Per-layout four-subset hit rates for a request for blue or yellow."""
    if endings.shape != (len(starts), NATIVE_REPEATS) or not np.isin(endings, [-1, 0, 1]).all():
        raise ValueError("Invalid native rollout panel")
    blue_side = (starts[:, 0] < 0).astype(np.int8)
    return np.column_stack(
        [
            availability((endings == side[:, None]).sum(axis=1), NATIVE_REPEATS, K)
            for side in (blue_side, 1 - blue_side)
        ]
    )


def paired_intervals(columns):
    values = np.column_stack(list(columns.values()))
    n = len(values)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty((BOOTSTRAPS, values.shape[1]))
    for first in range(0, BOOTSTRAPS, 64):
        batch = draws[first : first + 64]
        batch[:] = values[rng.integers(n, size=(len(batch), n))].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    return {
        name: dict(mean=float(m), lower95=float(lo), upper95=float(hi))
        for name, m, lo, hi in zip(columns, values.mean(axis=0), low, high, strict=True)
    }


def plot(out, estimates):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (overall, gap) = plt.subplots(
        1, 2, figsize=(8.2, 2.7), gridspec_kw={"width_ratios": [1.6, 1]}, layout="constrained"
    )
    colors = ["#778086", "#116b63", "#464078"]
    for i, (name, color) in enumerate(zip(("unsteered", "steered", "J4"), colors, strict=True)):
        row = estimates[name]
        value = row["mean"] * 100
        overall.barh(2 - i, value, height=0.54, color=color)
        overall.text(value - 1.9, 2 - i, f"{value:.2f}%", ha="right", va="center", color="white")
    overall.set(
        yticks=[2, 1, 0],
        yticklabels=["Unsteered", "Four chunks per plan", "Native J4"],
        xlim=(0, 100),
        xticks=[0, 25, 50, 75, 100],
        xlabel="Mean over B and C requests",
    )
    overall.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    overall.set_title("Held-out handoff rates", loc="left", fontweight="bold")
    row = estimates["steered_minus_J4"]
    value, low, high = (row[key] * 100 for key in ("mean", "lower95", "upper95"))
    gap.axvline(0, color="#777777", ls="--", lw=1)
    gap.errorbar(
        value, 0.5, xerr=[[value - low], [high - value]], fmt="o", color=colors[1], capsize=5, lw=2
    )
    gap.text(
        0.5,
        0.78,
        f"{value:+.2f} pp  [{low:+.2f}, {high:+.2f}]",
        transform=gap.transAxes,
        ha="center",
        fontsize=10,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
    )
    gap.set(
        ylim=(0, 1),
        yticks=[],
        xlabel="Percentage points (paired 95% CI)",
        xlim=(min(-1.3, low - 0.2), max(1.3, high + 0.2)),
    )
    gap.set_title("Steered delivery minus J4", loc="left", fontweight="bold")
    for ax in (overall, gap):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.savefig(out / "handoff-rates.png", dpi=180)
    plt.close(fig)


def report(out):
    training = read(out / "training.json")
    if digest(out / "critic.pt") != training["critic_sha256"]:
        raise ValueError("Critic differs from its training record")
    starts = sample_scenes(TEST_LAYOUTS, TEST_LAYOUT_SEED)
    if digest(out / "training.npz") != training["bank_sha256"]:
        raise ValueError("Training bank differs from its training record")
    with np.load(out / "training.npz") as train:
        if set(map(tuple, starts)).intersection(map(tuple, train["starts"])):
            raise ValueError("Training and test layouts overlap")

    base = load_data(out / "unsteered.npz")
    steered = [load_data(out / f"steered-{name}.npz") for name in TASKS]
    native = load_data(out / "native.npz")
    for bank in (base, *steered, native):
        np.testing.assert_array_equal(starts, bank["starts"])
        if bank["actor_sha256"].item() != training["actor_B_C_sha256"][0]:
            raise ValueError("Panel uses different actor weights")
    if any(bank["critic_sha256"].item() != training["critic_sha256"] for bank in steered):
        raise ValueError("Steered trajectories were collected with a different critic")
    native_rates = native_availability(starts, native["endings"])
    actual = np.column_stack([b["delivered"][:, i] for i, b in enumerate(steered)])
    baseline = base["delivered"]
    mean_actual, mean_base, mean_native = [a.mean(axis=1) for a in (actual, baseline, native_rates)]
    estimates = paired_intervals(
        dict(
            unsteered=mean_base,
            steered=mean_actual,
            J4=mean_native,
            steered_minus_unsteered=mean_actual - mean_base,
            steered_minus_J4=mean_actual - mean_native,
        )
    )
    details = {}
    for i, name in enumerate(TASKS):
        bank = steered[i]
        side = (starts[:, 0] < 0).astype(int)
        compatible = side if i == 0 else 1 - side
        details[name] = dict(
            attempts=len(starts),
            unsteered_delivered=int(baseline[:, i].sum()),
            steered_delivered=int(actual[:, i].sum()),
            steered_A_cleared=int((bank["ending"] >= 0).sum()),
            steered_requested_side=int((bank["ending"] == compatible).sum()),
            native_J4=float(native_rates[:, i].mean()),
            steered_mean_proposed_chunks=float(bank["motor_draws"].mean()),
        )
    result = dict(
        training=training,
        test_layouts=len(starts),
        test_layout_seed=TEST_LAYOUT_SEED,
        test_noise_seed=TEST_NOISE_SEED,
        reference_noise_seed=REFERENCE_NOISE_SEED,
        native_rollouts=int(native["endings"].size),
        native_repeats=NATIVE_REPEATS,
        native_clearance=float((native["endings"] >= 0).mean()),
        proposals_per_plan=K,
        ideal_J4=1 - 0.5**K,
        per_request=details,
        estimates=estimates,
        noninferiority_margin=MARGIN,
        meets_margin=estimates["steered_minus_J4"]["lower95"] > -MARGIN,
        bootstrap_seed=BOOTSTRAP_SEED,
        bootstrap_resamples=BOOTSTRAPS,
        numpy=np.__version__,
        torch=str(torch.__version__),
        data_sha256={p.name: digest(p) for p in sorted(out.glob("*.npz"))},
        source_sha256={
            p: digest(Path(p))
            for p in (
                "studies/handoff_steering/fair_rollout_critic.py",
                "studies/handoff_steering/fair_rollout_report.py",
                "studies/handoff_steering/learned_comparison.py",
                "studies/handoff_steering/direct.py",
                "studies/handoff_steering/rollouts.py",
                "src/plunger_bc/rollout_evaluation.py",
                "src/plunger_bc/batched.py",
                "src/plunger_bc/environment.py",
                "src/plunger_bc/mirrored.py",
                "src/plunger_bc/policy.py",
                "src/plunger_bc/successors.py",
            )
        },
    )
    record(out / "results.json", result)
    plot(out, estimates)
