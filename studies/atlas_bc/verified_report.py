"""Summarize the paired held-out panels from the verified-handoff trial."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from plunger_bc.files import read, record
from plunger_bc.rollout_evaluation import availability
from studies.atlas_bc.experts import DESIGNS, right_probability

CASES = ((4, 1_000_000), (17, 10_000), (11, 10_000))
METHODS = (
    ("control", "State-based upsampling"),
    ("adaptive", "Adaptive weights"),
    ("splice-nearest", "Splices + nearest"),
    ("splice-adaptive", "Splices + adaptive"),
)


def per_layout(o):
    r = o.shape[1]
    left = (o == 0).sum(1)
    right = (o == 1).sum(1)
    success = left + right
    assert (success > 1).all()
    q = right / success
    mse = (q - 0.5) ** 2 - q * (1 - q) / (success - 1)
    j4 = (availability(left, r, 4) + availability(right, r, 4)) / 2
    return 100 * q, mse, j4, success / r


def compare(current, old, select, seed=72142):
    _, m, j, s = per_layout(current[select])
    _, cm, cj, cs = per_layout(old[select])
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(m), (5000, len(m)))

    def rms(x):
        return 100 * np.sqrt(np.maximum(0, x))

    def pair(a, b, transform):
        sample = transform(a[ix].mean(1)) - transform(b[ix].mean(1))
        ci = np.quantile(sample, [0.025, 0.975])
        return dict(
            value=float(transform(a.mean())),
            control=float(transform(b.mean())),
            delta=float(transform(a.mean()) - transform(b.mean())),
            ci95=ci.tolist(),
        )

    return dict(
        layouts=len(m),
        rms_pp=pair(m, cm, rms),
        J4_pct=pair(j, cj, lambda a: 100 * a),
        clearance_pct=pair(s, cs, lambda a: 100 * a),
    )


def metric_row(expert, n, label, m, delta):
    return f"| {DESIGNS[expert][0]} | {n:,} | {label} | {m['rms_pp']:.2f} | {100 * m['clearance']:.2f} | {100 * m['J4']:.2f} | {delta} |"


def run(root):
    cmap = LinearSegmentedColormap.from_list("clearance-side", ["#235eaa", "#f1f0e8", "#bd3c32"])
    fig, axes = plt.subplots(3, 4, figsize=(12.2, 7), sharex=True, sharey=True)
    data = {}
    rows = []
    for i, (expert, n) in enumerate(CASES):
        folder = root / f"e{expert:02d}"
        collected = read(folder / "acquisition.json")
        with np.load(folder / "joins.npz") as joins:
            last_attempt = {row[0]: row for row in joins["attempts"]}
            accepted = np.asarray([last_attempt[r] for r in joins["recipients"]]).reshape(-1, 6)
            np.testing.assert_array_equal(accepted[:, 1], joins["donors"])
            collected["nonempty_recipient_prefix"] = int((accepted[:, 2] > 0).sum())
            collected["median_recipient_cut"] = (
                float(np.median(accepted[:, 2])) if len(accepted) else None
            )
        values = {}
        outcomes = {}
        for key, _ in METHODS[1:]:
            metrics = read(folder / key / "result.json")
            with np.load(folder / key / "heldout.npz") as z:
                xy, cur, baseline = z["starts"], z["outcomes"], z["control"]
            if key == "adaptive":
                ref = xy
                outcomes["control"] = baseline
            np.testing.assert_array_equal(ref, xy)
            np.testing.assert_array_equal(outcomes["control"], baseline)
            assert cur.shape == baseline.shape == (512, 256)
            outcomes[key] = cur
            area = (right_probability(expert, *xy.T) == 1) if expert == 11 else None
            values[key] = {"overall": compare(cur, baseline, np.ones(len(xy), bool))}
            if expert == 11:
                values[key]["inside_source_pockets"] = compare(cur, baseline, area)
                values[key]["outside_source_pockets"] = compare(cur, baseline, ~area)
            assert np.isclose(
                metrics["trained"]["J4"] * 100, values[key]["overall"]["J4_pct"]["value"]
            )
            rows.append((expert, n, key, metrics))
        added_weight_effect = compare(
            outcomes["splice-adaptive"], outcomes["splice-nearest"], np.ones(len(ref), bool)
        )
        data[str(expert)] = dict(
            acquisition=collected,
            comparison=values,
            adaptive_vs_nearest_on_same_splices=added_weight_effect,
        )
        for col, (key, label) in enumerate(METHODS):
            ax = axes[i, col]
            q, m, j, _ = per_layout(outcomes[key])
            dots = ax.scatter(
                *xy.T, c=q, cmap=cmap, vmin=0, vmax=100, s=8, linewidths=0.15, edgecolors="#82817c"
            )
            ax.axvspan(-0.32, 0.32, color="#ececeb", zorder=-1)
            ax.set_xlim(-1, 1)
            ax.set_ylim(-1, 1)
            ax.set_xticks([-0.9, 0, 0.9])
            ax.set_yticks([-0.9, 0, 0.9])
            ax.set_xlabel(
                f"RMS {100 * np.sqrt(max(0, m.mean())):.2f} pp   ·   J₄ {100 * j.mean():.2f}%"
            )
            if col == 0:
                ax.set_ylabel(f"{DESIGNS[expert][0]}\n{n:,} starts\nClaw position")
            if i == 0:
                ax.set_title(label, fontsize=11)
            for spine in ax.spines.values():
                spine.set_color("#c9cac7")
    fig.subplots_adjust(left=0.14, right=0.99, bottom=0.18, top=0.88, wspace=0.16, hspace=0.45)
    fig.suptitle("Direction coverage at the same 512 held-out starts", y=0.98, fontsize=15)
    bar = fig.colorbar(
        dots,
        cax=fig.add_axes([0.32, 0.075, 0.36, 0.015]),
        orientation="horizontal",
        ticks=[0, 25, 50, 75, 100],
    )
    bar.set_label(
        "Right among successful clearances (%)   ·   horizontal position is blue-block start"
    )
    fig.savefig(root / "heldout-direction.png", dpi=180, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    record(root / "paired-comparisons.json", data)
    lines = [
        "# Verified handoffs on three continuous expert banks",
        "",
        "All policies trained for 200,000 updates at width 128 with seed 0. "
        "Each was evaluated at the same 512 independent layouts with 256 independent attempts per layout. "
        "J4 is four-candidate oracle availability for an equally likely B or C request. "
        "Direction RMS measures deviation from a 50/50 share conditional on clearance. "
        "Intervals below resample paired layouts and describe this training seed.",
        "",
        "Compare the starting expert, state-based upsampling and the three new fits in the "
        "[B specialist](e04/policy-heatmaps.png), [99% right](e17/policy-heatmaps.png) and "
        "[fragmented pockets](e11/policy-heatmaps.png) heatmaps. Each shows rightward share among clears "
        "and clearance among all attempts. The expert column uses the known source law. "
        "The learned maps smooth rollout counts with identical Gaussian weights for every policy, "
        "using a standard deviation of 6% of each axis within each valid band. All tabulated metrics use observed rollout outcomes.",
        "",
        "| Source | Demonstrations | Sampler | Direction RMS (pp) | Clearance (%) | J4 (%) | Δ J4 (pp, paired 95% interval) |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for expert, n in CASES:
        subset = [row for row in rows if row[0] == expert]
        ctrl = subset[0][3]["baseline"]

        lines.append(metric_row(expert, n, "Original upsampling", ctrl, "—"))
        for _, _, key, metrics in subset:
            lo, hi = metrics["ci95_pp"]
            lines.append(
                metric_row(
                    expert,
                    n,
                    dict(METHODS)[key],
                    metrics["trained"],
                    f"{metrics['delta_J4_pp']:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                )
            )
    revised = {v["acquisition"].get("decision_method", "historical") for v in data.values()}
    if len(revised) != 1:
        raise ValueError("Select a common decision method for the three reported cases")
    if revised == {"learned"}:
        lines[0] = "# Current handoff BC with learned decision focus and verified splices"
        time_and_cuts = (
            "The revised arms propose splices from observed histories and next-action differences. "
            "All three focus on complete chunks selected by held-out predictive gain, mixed with "
            "uniform time and importance-corrected. The archived comparator uses its historical time sampler."
        )
    elif revised == {"trajectory"}:
        lines[0] = "# Archived handoff comparison with exact-history decision focus"
        time_and_cuts = (
            "The revised arms propose splices from observed histories and next-action differences. "
            "All three use uniform-time sampling mixed with witnessed branches and importance correction. "
            "The archived upsampling comparator uses its historical time sampler."
        )
    else:
        lines[:1] = [
            "# Archived handoff comparison with the claw-specific focus rule",
            "",
            "For the current method and its paired rerun, see the [learned-focus comparison](../learned-focus-trial/comparison.md).",
        ]
        time_and_cuts = (
            "Both use the historical 192 uniform-time and 64 decision-focused training chunks per batch. "
            "Proposed splice cuts are ranked with out-of-fold outcome predictors on observed dynamic features. "
            "Different cut pairs are attempted until the opposite outcome is physically verified or the search is exhausted."
        )
    lines += [
        "",
        "## Which downstream requests gained coverage?",
        "",
        "Each percentage is the chance that at least one of four skill-A candidates clears the region on the side needed by the requested successor.",
        "",
        "| Source | Original B (%) | Original C (%) | Splices + adaptive B (%) | Splices + adaptive C (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for expert, _, key, metrics in rows:
        if key == "splice-adaptive":
            old, new = metrics["baseline"], metrics["trained"]
            lines.append(
                f"| {DESIGNS[expert][0]} | {100 * old['B4']:.2f} | {100 * old['C4']:.2f} | "
                f"{100 * new['B4']:.2f} | {100 * new['C4']:.2f} |"
            )
    lines += [
        "",
        "## What did adaptive weights add to the same verified splices?",
        "",
        "| Source | Change in J4 vs. splices + nearest (pp) | Paired 95% interval (pp) |",
        "|---|---:|---:|",
    ]
    for expert, _ in CASES:
        j4 = data[str(expert)]["adaptive_vs_nearest_on_same_splices"]["J4_pct"]
        lo, hi = j4["ci95"]
        lines.append(f"| {DESIGNS[expert][0]} | {j4['delta']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    lines += [
        "",
        "## Replay budget",
        "",
        "| Source | Original demos | Attempts | Verified additions | Added left | Added right | Distinct donors |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for expert, n in CASES:
        a = data[str(expert)]["acquisition"]
        lines.append(
            f"| {DESIGNS[expert][0]} | {n:,} | {a['attempts']:,} | {a['accepted']:,} | {a['accepted_left']:,} | {a['accepted_right']:,} | {a['distinct_donors']:,} |"
        )
    lines += [
        "",
        "Training uses the original selected demonstrations and their recorded actions. "
        "The two splice arms share the same added recipient replays. Extra simulation is counted above. "
        + time_and_cuts,
        "",
        "Adaptive sampling minimizes the squared-distance and shared-lineage variance bound over up to 12 nearby candidates. "
        "A ratio grid including nearest-only is chosen on training lineages using a fixed, randomly initialized probe actor's "
        "denoising loss as a proxy. Uniform anchor mass is integrated numerically with scrambled Sobol points. "
        "The splice-nearest control uses exact Voronoi weights. The paper's baseline was reused from the same archived banks.",
        "",
        "The paired-comparisons file also reports clearance and direction-error intervals, and results inside and outside the fragmented expert's right-only pockets. "
        "Each heldout.npz stores starts, baseline outcomes and treatment outcomes. Learner randomness across seeds and actual successor execution are outside this screening run.",
        "",
    ]
    (root / "results.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
