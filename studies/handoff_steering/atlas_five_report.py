"""Summarize held-out actual deliveries and endpoint prediction for the five-actor study."""

import argparse
import csv

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from plunger_bc.rollout_evaluation import availability
from studies.atlas_bc.experts import BANDS, right_probability
from studies.handoff_steering.atlas_five import (
    ATLAS,
    BUDGETS,
    PANELS,
    POLICIES,
    ROOT,
    SPATIAL_POLICIES,
    SPATIAL_ROOT,
    STEPS,
    classifier_metrics,
    classifier_panels,
    load_data,
    restore,
    write_rows,
)
from studies.handoff_steering.expert_roster import uniform_four_rollout_scores

DIRECT, ASSISTED = "#136c77", "#aa4930"
BALANCED, OWN = "#725895", "#416543"
NATIVE = "#626c70"


def delivery_row(idx, method, n, step, panel, data):
    names = POLICIES | SPATIAL_POLICIES
    delivered = data["delivered"]
    assert delivered.shape == (PANELS[panel][0], 2)
    assert not np.any(delivered & (data["ending"].reshape(len(delivered), -1) < 0))
    return dict(
        actor=idx,
        policy=names[idx],
        method=method,
        labels=n,
        panel=panel,
        steerer_updates=step,
        classifier_updates=650 if method == "assisted" else 0,
        held_out_layouts=len(delivered),
        B=delivered[:, 0].mean(),
        C=delivered[:, 1].mean(),
        delivery=delivered.mean(),
        clearance=(data["ending"] >= 0).mean(),
    )


def extract(policies=POLICIES, root=ROOT):
    delivery, classifier, paired = [], [], []
    fair_final = load_data(ROOT / "actor-01" / "final.npz")
    for idx in policies:
        out = root / f"actor-{idx:02d}"
        for n in BUDGETS:
            with (out / f"n{n}-classifier.csv").open() as f:
                for r in csv.DictReader(f):
                    classifier.append(
                        dict(
                            actor=idx,
                            policy=policies[idx],
                            labels=n,
                            split="curve",
                            panel=r["panel"],
                            updates=int(r["updates"]),
                            endpoints=int(r["endpoints"]),
                            **{
                                k: float(r[k])
                                for k in (
                                    "accuracy",
                                    "B_accuracy",
                                    "C_accuracy",
                                    "brier",
                                    "B_brier",
                                    "C_brier",
                                )
                            },
                        )
                    )
        for panel in ("curve", "final"):
            bank = load_data(out / f"{panel}.npz")
            delivery.append(delivery_row(idx, "native", 0, 0, panel, bank))
            joint = {"native": bank["delivered"].mean(axis=1)}
            for n in BUDGETS if panel == "curve" else (1024,):
                for step in STEPS if n == 1024 and panel == "curve" else (650,):
                    for method in ("direct", "assisted"):
                        data = load_data(out / "trials" / f"{panel}-n{n}-{method}-u{step}.npz")
                        np.testing.assert_array_equal(data["starts"], bank["starts"])
                        assert np.all(
                            (data["candidate_draws"] >= 4) & (data["candidate_draws"] % 4 == 0)
                        )
                        delivery.append(delivery_row(idx, method, n, step, panel, data))
                        if panel == "final":
                            joint[method] = data["delivered"].mean(axis=1)
            if panel == "final":
                rng = np.random.default_rng(8139)
                samples = rng.integers(len(bank["starts"]), size=(5000, len(bank["starts"])))
                for first, second in (
                    ("direct", "native"),
                    ("assisted", "native"),
                    ("assisted", "direct"),
                ):
                    diff = joint[first] - joint[second]
                    lo, hi = np.percentile(diff[samples].mean(axis=1), [2.5, 97.5]) * 100
                    paired.append(
                        dict(
                            actor=idx,
                            policy=policies[idx],
                            first=first,
                            second=second,
                            delta_pp=100 * diff.mean(),
                            ci95_lo_pp=lo,
                            ci95_hi_pp=hi,
                        )
                    )
                weights = torch.load(out / "n1024-models.pt", weights_only=True, map_location="cpu")
                model = restore(weights["classifier"][650])
                for name, data in classifier_panels(bank, fair_final).items():
                    stats, _ = classifier_metrics(model, data)
                    classifier.append(
                        dict(
                            actor=idx,
                            policy=policies[idx],
                            labels=1024,
                            split="final",
                            panel=name,
                            updates=650,
                            **stats,
                        )
                    )
    assert len(delivery) == len(policies) * (2 + 2 * (len(STEPS) + 3 + 1))
    assert len(classifier) == len(policies) * 2 * (len(STEPS) + 3 + 1)
    write_rows(root / "delivery.csv", delivery)
    write_rows(root / "classifier.csv", classifier)
    write_rows(root / "paired-differences.csv", paired)
    return delivery, classifier, paired


def plot(delivery, classifier, policies=POLICIES, root=ROOT, *, seed_count=1):
    fig, axes = plt.subplots(2, 5, figsize=(13.2, 6.4), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.075, right=0.984, bottom=0.17, top=0.78, wspace=0.16, hspace=0.36)

    def trace(ax, data, step, metric, color, linestyle="-"):
        updates = [r[step] for r in data]
        rates = np.array([r[metric] for r in data])
        if seed_count > 1:
            sd = np.array([r[f"{metric}_sd"] for r in data])
            ax.fill_between(
                updates,
                np.maximum(0, rates - sd),
                np.minimum(1, rates + sd),
                color=color,
                alpha=0.18,
                linewidth=0,
            )
        ax.plot(updates, rates, color=color, ls=linestyle, marker="o", ms=3, lw=1.8)

    for i, (idx, title) in enumerate(policies.items()):
        a, b = axes[:, i]
        a.set_title(title, loc="left", weight="bold", fontsize=11, pad=8)
        baseline = next(
            r["delivery"]
            for r in delivery
            if r["actor"] == idx and r["method"] == "native" and r["panel"] == "curve"
        )
        a.axhline(baseline, c=NATIVE, ls=":", lw=1.4)
        for name, color in (("direct", DIRECT), ("assisted", ASSISTED)):
            data = [
                r
                for r in delivery
                if r["actor"] == idx
                and r["labels"] == 1024
                and r["panel"] == "curve"
                and r["method"] == name
            ]
            trace(a, data, "steerer_updates", "delivery", color)
        for name, color, ls in (("own", OWN, "-"), ("balanced", BALANCED, "--")):
            data = [
                r
                for r in classifier
                if r["actor"] == idx
                and r["labels"] == 1024
                and r["split"] == "curve"
                and r["panel"] == name
            ]
            trace(b, data, "updates", "accuracy", color, ls)
        for ax in (a, b):
            ax.set_xscale("symlog", linthresh=1, base=2, linscale=0.5)
            ax.set_xticks([0, 4, 32, 128, 650], ["0", "4", "32", "128", "650"])
            ax.minorticks_off()
            ax.tick_params(length=0, pad=3, labelsize=8)
            ax.set_ylim(-0.025, 1.035)
            ax.set_yticks([0, 0.25, 0.50, 0.75, 1.0])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel("Requested delivery", fontsize=10)
    axes[1, 0].set_ylabel("Endpoint accuracy", fontsize=10)
    fig.text(
        0.075, 0.94, "Learning to steer five frozen diffusion policies", fontsize=21, weight="bold"
    )
    fig.text(
        0.075,
        0.885,
        f"Mean across {seed_count} training seeds   ·   Shading shows ±1 SD across fits   ·   384 shared held-out layouts"
        if seed_count > 1
        else "Four action chunks at every replan   ·   1,024 labeled rollouts per policy   ·   384 held-out layouts",
        fontsize=11,
    )
    keys = [
        ("Direct steerer", DIRECT, "-"),
        ("Classifier-assisted steerer", ASSISTED, "-"),
        ("Unsteered", NATIVE, ":"),
        ("Classifier on own endpoints", OWN, "-"),
        ("Classifier on balanced endpoints", BALANCED, "--"),
    ]
    fig.legend(
        [Line2D([], [], c=c, ls=ls, lw=2) for _, c, ls in keys],
        [k for k, _, _ in keys],
        loc="upper left",
        bbox_to_anchor=(0.07, 0.86),
        ncol=5,
        frameon=False,
        fontsize=9,
    )
    fig.text(0.53, 0.081, "Optimizer updates within each training stage", ha="center", fontsize=10)
    fig.text(
        0.075,
        0.028,
        "The assisted steerer begins after 650 classifier updates. Each delivery rate averages the B and C requests equally.",
        fontsize=9,
        color="#49545a",
    )
    fig.savefig(root / "learning-curves.png", dpi=180)
    if seed_count > 1:
        fig.savefig(root / "learning-curves.pdf")
    plt.close(fig)


def four_rollout_oracles(policies=POLICIES):
    ideal_scores = uniform_four_rollout_scores(policies, right_probability, BANDS)
    oracles = {}
    with np.load(ATLAS / "rollout-outcomes.npz") as atlas:
        for idx in policies:
            outcomes = atlas[f"expert-{idx:02d}-w1152_repeated"]
            # Failures count as misses for both sides. B and C need opposite sides.
            left = availability((outcomes == 0).sum(axis=1), outcomes.shape[1], 4)
            right = availability((outcomes == 1).sum(axis=1), outcomes.shape[1], 4)
            native = ((left + right) / 2).mean()
            oracles[idx] = native, ideal_scores[idx]
    return oracles


def report(delivery, classifier, paired, policies=POLICIES, root=ROOT):
    oracles = four_rollout_oracles(policies)
    lines = [
        "# Four-candidate steering on spatially varying diffusion policies"
        if root == SPATIAL_ROOT
        else "# Four-candidate steering on five diffusion policies",
        "",
        "Each frozen Skill A had width 1,152 and was trained for 1,000,000 updates. At every planning step the actor independently sampled four four-action chunks from its current state. A two-head steerer scored each chunk for the requested successor and executed the highest-scoring chunk. After clearance the requested frozen successor ran in the simulator. A timeout or failed delivery scored zero.",
        "",
        "## Final held-out delivery",
        "",
        "The delivery columns use 1,024 new layouts, with both requests tested on every layout. The native control executed one unranked chunk per replan. Values are percentages. The last column is the paired difference in percentage points with its 95% layout-bootstrap interval.",
        "",
        "| Frozen policy | Native mean | Four-rollout oracle, trained policy | Four-rollout oracle, ideal expert | Direct B / C | Direct mean | Assisted B / C | Assisted mean | Assisted − direct |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def pct(x):
        return f"{100 * x:.2f}"

    for idx, name in policies.items():
        ds = {r["method"]: r for r in delivery if r["actor"] == idx and r["panel"] == "final"}
        d, a = ds["direct"], ds["assisted"]
        native_oracle, ideal_oracle = oracles[idx]
        p = next(r for r in paired if r["actor"] == idx and r["second"] == "direct")
        lines.append(
            f"| {name} | {pct(ds['native']['delivery'])} | {pct(native_oracle)} | {pct(ideal_oracle)} | {pct(d['B'])} / {pct(d['C'])} | {pct(d['delivery'])} | {pct(a['B'])} / {pct(a['C'])} | {pct(a['delivery'])} | {p['delta_pp']:+.2f} [{p['ci95_lo_pp']:+.2f}, {p['ci95_hi_pp']:+.2f}] |"
        )
    lines += [
        "",
        "The four-rollout oracle chooses a compatible endpoint whenever one of four independent full Skill A trajectories from the same start opens the requested route. It assumes the successor delivers when its route is open. If one ordinary rollout opens that route with probability $p$, four offer it with probability $1-(1-p)^4$. We average over layouts and weight B and C equally.",
        "",
        "For each trained policy we used 256 recorded full rollouts at each of 512 separate atlas layouts. At each layout we averaged over all four-rollout subsets, counting a failed clearance as a miss for both requests. For the ideal expert we used its exact side probabilities and perfect clearance. The learned steerers instead receive four fresh chunks at every replan, so their delivery rate can exceed the whole-rollout benchmark. [Atlas measurements](../atlas-native-bc-20261207a/final-metrics.csv)",
        "",
        "## Learning speed",
        "",
        "![Learning curves](learning-curves.png)",
        "",
        "The main fits used 1,024 unsteered A trajectories with B and C delivery labels obtained by executing both successors after each clearance. Each visited chunk inherited its episode’s labels. A failures scored zero for both tasks. The classifier learned from the cleared endpoints in this same bank. Its final probabilities supervised a second steerer on 2,048 disjoint A-only trajectories, with failures assigned zero. Each fit used 650 AdamW updates. Chunk sampling gave equal total weight to each episode. There was one training seed per role and one actor checkpoint per policy.",
        "",
        "The curves use 384 held-out layouts, with paired starts and diffusion innovations across methods, updates and requests. At each saved checkpoint we reran the entire steered A and its requested successor. We tested each endpoint classifier against actual B/C delivery labels among unsteered clearances, both on its own actor and on a common fair-actor panel with equal counts in the four blue-side × red-parking-side groups. Accuracy averages both request heads. The classifier table also reports Brier scores. The 1,024-layout final panel uses distinct starts and noise from the curves.",
        "",
        "| Policy | Classifier on own endpoints, final | On balanced endpoints, final | First sustained ≥95% balanced accuracy on curve |",
        "|---|---:|---:|---:|",
    ]
    for idx, name in policies.items():
        ds = {r["panel"]: r for r in classifier if r["actor"] == idx and r["split"] == "final"}
        curve = [
            r
            for r in classifier
            if r["actor"] == idx
            and r["split"] == "curve"
            and r["panel"] == "balanced"
            and r["labels"] == 1024
        ]
        speed = next(
            (
                str(r["updates"])
                for j, r in enumerate(curve)
                if min(v["accuracy"] for v in curve[j:]) >= 0.95
            ),
            "Below threshold",
        )
        lines.append(
            f"| {name} | {pct(ds['own']['accuracy'])}% | {pct(ds['balanced']['accuracy'])}% | {speed} |"
        )
    lines += [
        "",
        "For each steerer, the table gives the first measured update that attained 90% of its final improvement over native delivery and stayed above that mark at all later checkpoints. We report this descriptive milestone only for gains of at least five percentage points on the curve panel. Assisted fits used 650 classifier updates before the first steerer update.",
        "",
        "| Policy | Direct steerer updates | Assisted steerer updates |",
        "|---|---:|---:|",
    ]
    for idx, name in policies.items():
        actor_curves = [r for r in delivery if r["actor"] == idx and r["panel"] == "curve"]
        baseline = next(r["delivery"] for r in actor_curves if r["method"] == "native")
        milestones = []
        for method in ("direct", "assisted"):
            curve = [r for r in actor_curves if r["method"] == method and r["labels"] == 1024]
            gain = curve[-1]["delivery"] - baseline
            threshold = baseline + 0.9 * gain
            if gain < 0.05:
                milestones.append("Gain below 5 pp")
            else:
                milestones.append(
                    str(
                        next(
                            r["steerer_updates"]
                            for j, r in enumerate(curve)
                            if min(v["delivery"] for v in curve[j:]) >= threshold
                        )
                    )
                )
        lines.append("| " + " | ".join([name, *milestones]) + " |")
    lines += [
        "",
        "## Delivery by label budget",
        "",
        "These are the 650-update fits on the 384-layout curve panel. Each entry gives direct / classifier-assisted delivery in percent. The four labeled banks are nested prefixes, and all assisted fits share the same 2,048 A-only trajectories.",
        "",
        "| Policy | 16 labeled | 64 labeled | 256 labeled | 1,024 labeled |",
        "|---|---:|---:|---:|---:|",
    ]
    for idx, name in policies.items():
        cells = []
        for n in BUDGETS:
            ds = {
                r["method"]: r
                for r in delivery
                if r["actor"] == idx
                and r["panel"] == "curve"
                and r["labels"] == n
                and r["steerer_updates"] == 650
            }
            cells.append(f"{pct(ds['direct']['delivery'])} / {pct(ds['assisted']['delivery'])}")
        lines.append("| " + " | ".join([name, *cells]) + " |")
    lines += [
        "",
        "## Labeled training rollouts",
        "",
        "The table shows the full 1,024-episode labeled bank for each frozen actor. The two successor labels on a clearance come from separate copies of the same terminal state.",
        "",
        "| Policy | Left | Right | A failed | B delivered | C delivered |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for idx, name in policies.items():
        bank = load_data(root / f"actor-{idx:02d}" / "labeled.npz")
        counts = [int((bank["ending"] == side).sum()) for side in (0, 1, -1)]
        counts.extend(map(int, bank["delivered"].sum(axis=0)))
        lines.append("| " + " | ".join([name, *map(str, counts)]) + " |")
    lines += [
        "",
        "## Files and reproduction",
        "",
        "[Delivery by request and update](delivery.csv) · [Classifier accuracy and Brier scores](classifier.csv) · [Paired differences and intervals](paired-differences.csv)",
        "",
        "Each actor folder holds the banks, source hashes and seeds, individual evaluation trials, and saved classifier and steerer weights. The full learning-curve bundle is named `n1024-models.pt` and contains state dictionaries by role and optimizer step. Use `restore` from the study driver to load one.",
        "",
        "Download the trained models for "
        + ", ".join(f"[{name}](actor-{idx:02d}/n1024-models.pt)" for idx, name in policies.items())
        + ".",
        "",
        "From the paper checkout with the five actor checkpoints under the native atlas fit directory, run the following locally.",
        "",
        "```sh",
        "# The balanced classifier test also reads the fair actor’s curve and final panels.",
        "for stage in prepare train evaluate; do",
        f"  for actor in {' '.join(map(str, policies))}; do",
        '    .venv/bin/python -m studies.handoff_steering.atlas_five "$stage" "$actor"',
        "  done",
        "done",
        ".venv/bin/python -m studies.handoff_steering.atlas_five_report"
        + (" --spatial" if root == SPATIAL_ROOT else ""),
        "```",
    ]
    (root / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spatial",
        action="store_true",
        help="Summarize the ramp, wave, and three hills/patches actors.",
    )
    args = parser.parse_args()
    policies, root = (SPATIAL_POLICIES, SPATIAL_ROOT) if args.spatial else (POLICIES, ROOT)
    deliveries, classifiers, differences = extract(policies, root)
    plot(deliveries, classifiers, policies, root)
    report(deliveries, classifiers, differences, policies, root)
