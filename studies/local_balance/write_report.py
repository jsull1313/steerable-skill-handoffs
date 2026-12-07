"""Render the research report from audited receipts and full factorial tables."""

import csv
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from analyze import PPO, REPORT, WAY, load
from core import OUT
from extra_tables import accelerator_text, other_ppo, self_text, slice_text, target_text
from followup_tables import archive_text, native_text, operational_text, representation
from package_policy import NAME, ORDINARY

HERE = Path(__file__).resolve().parent
R = "../../outputs/local_balance/report/"
OUTLINK = "../../outputs/local_balance/"
START = datetime(2026, 12, 6, 7, 40, 31, tzinfo=UTC)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def pct(x):
    return f"{100 * float(x):.2f}%"


def num(x):
    return f"{float(x):,.0f}"


def med(a, key):
    return float(np.median([float(x[key]) for x in a]))


def rms(a, key):
    return float(np.sqrt(max(0, np.mean([float(x[key]) for x in a]))))


def table(columns, rr):
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    return "\n".join(lines + ["| " + " | ".join(str(v) for v in row) + " |" for row in rr])


def run():
    audit = load(REPORT / "audit.json")
    if audit["missing"] or audit["mismatch"]:
        raise RuntimeError("Run the strict audit after all required panels finish")
    factorial = rows(REPORT / "factorial.csv")
    groups = rows(REPORT / "factor-summary.csv")
    cost = rows(REPORT / "final-costs.csv")
    held = rows(REPORT / "continuous-confirmation.csv")
    conf = rows(REPORT / "representative-confirmation.csv")
    quick = rows(REPORT / "readout-costs-and-validation.csv")
    overall = next(x for x in groups if x["factor"] == "all")
    now = datetime.now(UTC)
    elapsed = (now - START).total_seconds() / 3600
    floor = sum(int(x["updates"]) == 0 for x in cost)
    finish = now.astimezone(ZoneInfo("America/New_York")).strftime("%H:%M")
    sections = []
    sections.append(f"""# Fine-tuning for 50/50 at every plunger start

Local CPU study on an Apple M2 Max on 6 December 2026. Research began at 02:40 Eastern. This report was regenerated at {finish} Eastern, {elapsed:.2f} hours after the start.

**The direction-conditioned policy achieved exactly 50/50 and 100% native success at all 960 grid starts in all {len(quick)} fits.** It used a median of {med(quick, "readout_fits"):.0f} fit of the original network's last layer and {med(quick, "gradient_updates"):.0f} Adam updates. New uniform and inner-edge positions produced {audit["readout_heldout_mistakes"]} incorrect commands in {len(quick) * 4096:,} actual branch executions. The full study compares 14 expert surfaces, three widths and five BC training budgets. With one historical teacher calibration shared across 210 source networks per seed, the low-data version used a median of 12 teacher-labeled episodes per new clone. It passed every grid in all three seeds. Median additional selection cost was 3,588 episodes. Details and the blind continuous tests appear below.

On the full 210-checkpoint factorial, same-start Lucas rarity PPO reduced RMS bias from {100 * float(overall["bc_pooled_rmse"]):.1f} to {100 * float(overall["lucas512_pooled_rmse"]):.1f} percentage points in 512 outer updates. Conditional entropy and Lucas gave similar pooled error at their matched 128-update budget. The expert demonstration surface accounted for most of the differences in starting bias. Longer behavioral cloning and wider networks made the later motor adaptation faster.

The earlier Adam-trained motor executed left and right successfully at all 960 grid starts in {audit["on_grid_exact"]}/{audit["certificates"]} fits. These are three independent adaptation and collection seeds for each of 210 source checkpoints. The median fit took {num(med(cost, "updates"))} gradient updates, {num(med(cost, "training_episodes"))} training episodes or short simulator probes, and {num(med(cost, "selection_episodes"))} additional episodes for selection and certification. The learned motor samples a direction once at reset and executes its own learned feedback actions. If both commands work at a start, its right probability there equals the reset coin probability. Enumerating both commands in this deterministic simulator therefore measures the cell probability exactly. A geometry-informed training teacher supplies the action labels. Its calibrated feedback law alone solved every grid start for all 210 sources. A separate self-imitation experiment below tests how much can be achieved from the clone’s own rollouts and native rewards.

The weights-only result preserves the benchmark's original side-masked, eight-step stochastic diffusion sampler. After terminal-reward calibration its late-purple checkpoint achieved RMS {load(OUT / "exhaustive_native" / "s2000000011-n16384" / "receipt.json")["metrics"]["rmse"]:.4f} and 100% observed native success in 15,728,640 independent executions. The late purple-side-split clone is the most revealing case for both algorithms. Its pooled behavior already appeared almost perfectly balanced while its individual starts were fully polarized. Changing the reset coin from a constant 0.5 to a prescribed function of the starting position then let the directional motor realize 19 supplied target surfaces. The final section also tests which surfaces can be inferred from sparse demonstration labels.

[Paired direction maps]({R}paired-direction.png) · [Native success maps]({R}paired-success.png) · [Runnable policies and hashes]({OUTLINK}selected/manifest.json) · [All 210 paired results]({R}factorial.csv) · [Costs for all 630 fits]({R}final-costs.csv)""")
    deep = load(
        OUT / "deep" / "s995121-n1024" / "mixture" / ORDINARY / NAME / "selected" / "receipt.json"
    )
    dp = deep["metrics"]
    ci = deep["uncertainty"]["rmse_interval"]
    long = load(OUT / "confirmation" / "s937601-n128" / "rarity@8192" / NAME / "receipt.json")[
        "metrics"
    ]
    longcost = load(OUT / "online" / ("rarity-" + PPO) / NAME / "eval-8192.json")
    fastest = next(x for x in quick if x["seed"] == "1" and x["name"] == NAME)
    b = load(OUT / "verification" / "final-purple" / "receipt.json")["panels"]
    pub = load(OUT / "singleton" / "final-purple" / "receipt.json")["panels"]
    sections.append(f"""## One checkpoint, three outcomes

The source was trained for 240,000 BC updates with width 128 on the purple-side-split expert. After 8,192 Lucas updates, {
        pct(long["right"])
    } of successful placements were right overall. At every one of the 960 starts, all observed successful trials still went to a single side. A return to the same start was the unit of evaluation.

{
        table(
            ["Adaptation", "Training budget", "Grid result"],
            [
                [
                    "Lucas rarity PPO",
                    f"8,192 outer updates, {num(longcost['rollouts'])} episodes",
                    f"RMS {long['rmse']:.3f}, {pct(long['success'])} success, {long['both']}/960 starts with both sides observed at 128 trials each",
                ],
                [
                    "Ordinary diffusion with two teacher continuations",
                    f"{load(OUT / 'mixture' / ORDINARY / NAME / 'result.json')['selected_step']:,} selected gradient updates",
                    f"RMS {dp['rmse']:.4f} (95% interval {ci[0]:.4f}–{ci[1]:.4f}), {num(deep['episodes'])} fresh episodes, {pct(dp['success'])} success",
                ],
                [
                    "Direction-conditioned motor, final-layer fit",
                    f"{fastest['readout_fits']} last-layer fit{'s' if int(fastest['readout_fits']) != 1 else ''}, {fastest['training_episodes']} training episodes/probes, {num(fastest['selection_episodes'])} selection episodes",
                    "RMS 0 and 100% success at every grid start by enumeration of both commands",
                ],
            ],
        )
    }

The earlier Adam-fitted direction-conditioned checkpoint also received a public simulator check. It reproduced both successful directions at {
        b["original_offgrid"]["exact"]["correct_pairs"]
    }/{b["original_offgrid"]["exact"]["cells"]} archived off-grid positions and {
        b["fresh_offgrid"]["exact"]["correct_pairs"]:,}/{
        b["fresh_offgrid"]["exact"][
            "cells"
        ]:,} additional continuous positions in the public simulator. There were also 4,096 ordinary random command draws per panel. The separate single-environment, single-network-row deployment test made {
        num(sum(x["episodes"] for x in pub.values()))
    } calls across the grid and a new continuous panel, with {
        sum(x["command_errors"] for x in pub.values())
    } command errors.

[Scalar branch and coin-draw checks]({
        OUTLINK
    }verification/final-purple/receipt.json) · [Singleton deployment checks]({
        OUTLINK
    }singleton/final-purple/receipt.json) · [Ordinary diffusion uncertainty]({
        OUTLINK
    }deep/s995121-n1024/mixture/{ORDINARY}/{NAME}/selected/receipt.json)""")
    facrows = []
    for key in ["all", 32, 128, 384, 2400, 12000, 60000, 120000, 240000]:
        factor = "all" if key == "all" else ("width" if key in (32, 128, 384) else "bc")
        v = next(x for x in groups if x["factor"] == factor and x["level"] == str(key))
        ident = (
            "All 210" if key == "all" else (f"Width {key}" if factor == "width" else f"BC {key:,}")
        )
        subset = (
            cost
            if key == "all"
            else [
                x
                for x in cost
                if (
                    f"-w{key}-" in x["name"]
                    if factor == "width"
                    else x["name"].endswith(f"-u{key}")
                )
            ]
        )
        facrows.append(
            [
                ident,
                v["n"],
                *[
                    f"{float(v[k + '_pooled_rmse']):.3f}"
                    for k in ("bc", "lucas128", "entropy128", "lucas512")
                ],
                num(med(subset, "updates")),
            ]
        )
    sections.append(f"""## What the original expert, width, and BC budget changed

The primary error is the root mean square distance of each start’s successful right fraction from 0.5, weighted equally over the 960 starts. A value of 0.20 means a 20-percentage-point RMS bias. We report native success separately because a method can appear balanced simply by failing on difficult starts. A cell needs two observed successes for its corrected squared bias to be estimable. At baseline this excluded {sum(960 - int(x["bc_valid"]) for x in factorial)} of {960 * len(factorial):,} checkpoint–start combinations, versus {sum(960 - int(x["entropy128_valid"]) for x in factorial)} after entropy at 128 and zero after either Lucas budget. The joint left/right/failure metric in the data includes those cells.

Each of 14 expert demonstration surfaces supplied one training history at each of three widths. We tested the five saved checkpoints within each of those 42 histories. Each row below averages the same number of starts per checkpoint. RMS is the square root of the mean corrected cell-level squared bias. The last column pools all three adaptation seeds.

{table(["Source group", "Checkpoints", "Initial RMS", "Lucas 128", "Entropy 128", "Lucas 512", "Median Adam motor updates"], facrows)}

Across all checkpoints, native success was {pct(overall["bc_success"])} initially, {pct(overall["lucas128_success"])} after 128 Lucas updates, {pct(overall["entropy128_success"])} after 128 entropy updates and {pct(overall["lucas512_success"])} after 512 Lucas updates. The conventional PPO variants execute 120 training episodes per outer update and take four Adam steps. The 128-update factorial therefore uses 15,360 training episodes and 512 gradient steps per checkpoint. A 512-update run uses 61,440 training episodes and 2,048 gradient steps. Using the protocol’s 99% success and two-percentage-point RMS thresholds as a screen, the count was {sum(float(v["bc_success"]) >= 0.99 and float(v["bc_rmse"]) < 0.02 for v in factorial)}/210 at baseline, {sum(float(v["lucas128_success"]) >= 0.99 and float(v["lucas128_rmse"]) < 0.02 for v in factorial)}/210 after Lucas 128, {sum(float(v["entropy128_success"]) >= 0.99 and float(v["entropy128_rmse"]) < 0.02 for v in factorial)}/210 after entropy 128 and {sum(float(v["lucas512_success"]) >= 0.99 and float(v["lucas512_rmse"]) < 0.02 for v in factorial)}/210 after Lucas 512. A small measured RMS on a 16-draw-per-cell screen requires more trials to resolve. In the nine-source independent 128-draw test, neither same-start Lucas nor entropy at 1,536 updates met both thresholds on any source.

For this fixed factorial, the expert-surface main effect accounted for 84.0% of the between-checkpoint variation in initial corrected squared bias and 82.8% after 128 Lucas updates. Width and BC budget each explained under 1% as a main effect on those two responses. Their interactions and differences across source histories account for the remainder. For the first Adam adaptation seed the BC budget explained 53.4% and width 12.1% of variation in log-transformed updates to certification.

The expert distribution matters through the **learned starting surface**. A deterministic single-cell checkerboard in the demonstrations was largely smoothed out by cloning. The late purple-side-split clone retained its boundary. Both demonstration sets have the same aggregate left/right proportions.

{table(["Expert surface", "Initial RMS", "Lucas 128", "Entropy 128", "Lucas 512"], [[v["level"], *[f"{float(v[k + '_pooled_rmse']):.3f}" for k in ("bc", "lucas128", "entropy128", "lucas512")]] for v in groups if v["factor"] == "pattern" and v["level"] in ("purple-side-split", "wavy-boundary", "single-cell-checkerboard", "balanced-shuffle", "plunger-ramp", "soft-quadrants")])}

[All 14 surfaces and 15 width–budget combinations]({R}factorial-imbalance.png) · [Factor summaries]({R}factor-summary.csv) · [Fixed-design variance decomposition]({R}factor-decomposition.csv)""")
    online_rows = []
    for mode, title in [
        ("source", "Original clone"),
        ("rarity@1536", "Lucas rarity, same-start references"),
        ("pooled-rarity@1536", "Lucas rarity, independent aggregate references"),
        ("conditional-entropy@1536", "Conditional entropy"),
        ("crossfit@1536", "Cross-fit rarity"),
        ("useful-variance@1536", "Conditional variance"),
        ("exact@1536", "Eight-rollout coverage"),
        ("masked", "Balanced replay, ordinary diffusion"),
        ("stochastic", "Balanced replay, persistent code and stochastic diffusion"),
    ]:
        rr = [r for r in conf if r["method"] == mode]
        online_rows.append(
            [
                title,
                len(rr),
                f"{rms(rr, 'corrected_mse'):.3f}",
                pct(np.mean([float(r["success"]) for r in rr])),
            ]
        )
    use = [
        load(f)
        for f in (OUT / "online" / ("useful-variance-" + PPO + "-compact1536")).glob(
            "*/grid-1536.json"
        )
    ]
    sections.append(f"""## What each objective learned from on-policy rollouts

Let \\(p_R(s),p_L(s)\\) be the joint probabilities of a native success on each side, \\(a=p_R+p_L\\), and \\(q=p_R/a\\). A globally 50/50 clone that always goes left on half the grid and right on the rest has zero within-start variance and an RMS bias of 0.5. At each start, conditional variance \\(q(1-q)\\), conditional binary entropy and the balanced log objective all have their optimum at \\(q=1/2\\) when both outcomes are feasible. They give different training signals. Maximizing conditional entropy also requires a separate incentive for native success.

* **Lucas rarity** uses seven independent references at a start, eight scored rollouts, and a smoothed inverse-count bonus for the successful side. The ideal joint objective is \\(\\tfrac12\\log p_R+\\tfrac12\\log p_L\\). For seven references, the actual expected bonus for side \\(j\\) is proportional to \\([1-(1-p_j)^8]/p_j\\). It stays finite for a very rare side. If every scored rollout at a start takes the same successful side, the within-start advantage is zero.
* **Conditional entropy** assigns successful side \\(j\\) credit proportional to \\((-\\log q_j-H(q))/a\\). **Conditional variance** uses \\((1-2q)(1[j=R]-q)/a\\). Both estimate the distribution with independent same-start references. The separate success multiplier targets 0.995.
* **Finite coverage** rewards finding a requested side at least once in eight rolls. Its ideal derivative is proportional to \\(8(1-p_j)^7\\). **Cross-fit rarity** averages valid reference/scored splits and uses all 15 executions for gradient credit.

The pooled-reference control independently draws every reference rollout from the reset distribution. It uses the same 64 scored and 56 reference episodes per outer update as Lucas’s same-start run. Both use a within-start leave-one-out baseline on scored rollouts.

The nine prespecified checkpoints include the historically balanced and 90%-right controls. The following confirmation uses 128 fresh trials at every start. PPO rows use 1,536 outer updates and 184,320 training episodes. Both replay rows use 2,048 supervised updates with verified same-source trajectories.

{table(["Method", "Sources", "Pooled within-start RMS", "Native success"], online_rows)}

For the separate matched useful-variance PPO run, the nine 16-trial full-grid panels gave pooled RMS {rms(use, "corrected_mse"):.3f} and native success {pct(np.mean([v["success"] for v in use]))}. The larger independent panels above support the more precise method comparisons. Additional experiments followed a warm start from direction-masked replay with rarity PPO, historical count estimates, and an objective that increases the weight on highly biased cells.

[PPO learning curves]({R}ppo-learning-curves.png) · [Matched stochastic panels]({R}representative-confirmation.csv) · [Weights-only refinements and ablations]({R}native-ablations.csv) · [Original implemented rewards](rarity.py)""")
    selected = rows(REPORT / "selection-metric.csv")
    shortlist = []
    for criterion, label in (
        ("aggregate_error", "Aggregate right fraction"),
        ("conditional_mse", "Within-start squared bias"),
    ):
        subset = [v for v in selected if v["rule"] == criterion]
        shortlist.append(
            [
                label,
                len(subset),
                f"{rms(subset, 'corrected_mse'):.3f}",
                pct(np.mean([float(v["success"]) for v in subset])),
            ]
        )
    by_history = {}
    for v in selected:
        by_history.setdefault((v["group"], v["width"]), {})[v["rule"]] = v
    swaps = sum(
        v["aggregate_error"]["sha256"] != v["conditional_mse"]["sha256"]
        for v in by_history.values()
    )
    ramp = by_history["plunger-ramp", "128"]
    sections.append(f"""## Does the selection metric change which checkpoint we would keep?

For each of the 42 expert-surface and width combinations, we compared the same 20 candidates formed by five BC lengths crossed with the original clone, Lucas at 128 or 512 updates, and entropy at 128. We selected on 192 reflection-paired starts with 16 rollouts per candidate per start. Both rules used the same 98% success filter whenever any candidate met it. We independently reran the two selected policies and measured the 768 unseen starting positions at 64 trials per start. These are held-out positions for this post hoc model-selection comparison.

{table(["Selection criterion", "Training histories", "Held-start RMS", "Held-start success"], shortlist)}

The criteria selected different checkpoint weights in {swaps} of the {len(by_history)} histories. For the width-128 plunger ramp, the checkpoint selected by pooled bias had held-start RMS {float(ramp["aggregate_error"]["rmse"]):.3f}. Selecting by within-start bias brought that to {float(ramp["conditional_mse"]["rmse"]):.3f}.

[Selected checkpoints and independent outcomes]({R}selection-metric.csv)""")
    sections.append(other_ppo(conf, table))
    sections.append(operational_text(rows, table, R))
    ctrl = [load(f)["panels"]["grid"] for f in (OUT / "controls").glob("s995201/*/receipt.json")]
    grid4 = next(d for d in (OUT / "continuous" / "s963017-n1024" / "waypoint").glob(WAY))
    g4 = [load(f)["panels"] for f in grid4.glob("*/receipt.json") if "-w" in f.parent.name]
    scope = [
        ("Verified self-replay, persistent code", "direct_best_pairs", "direct_first_exact"),
        ("32 native trials, reflection, no geometry teacher", "sym_pairs", "sym_first_exact"),
        ("Calibrated teacher, four learned actions per decision", "way4_pairs", "way4_first_exact"),
        (
            "Calibrated teacher, one action per decision, grid selection",
            "way1_pairs",
            "way1_first_exact",
        ),
        (
            "Continuous training and pure squared action loss",
            "continuous_pairs",
            "continuous_first_exact",
        ),
        (
            "Continuous training and pure logistic action loss",
            "logistic_pairs",
            "logistic_first_exact",
        ),
        ("Final mixed loss and inner-edge validation", "final1_pairs", "final1_first_exact"),
    ]
    srows = []
    for label, a, k in scope:
        values = [r for r in factorial if r.get(a)]
        exact = [r for r in values if int(r[a]) == 960]
        srows.append([label, f"{len(exact)}/{len(values)}", num(med(exact, k))])
    sections.append(f"""## How the controller improved

| Step | What the final algorithm does |
|---|---|
| 1 | Collect two native trajectories at each of 16 grid starts. Use successful endpoints to bracket candidate drop distances. Estimate the horizontal action gain with short native probes. Select a successful placement distance at inner-edge calibration starts. |
| 2 | Train the **original source network weights** on the feedback actions of that calibrated teacher at states the student actually visits. The teacher observes the cup, red center, attachment bit and target. Sample continuous starts alongside grid starts and revisit failed development starts. |
| 3 | Reflect left commands into a common rightward frame. In this task the student suppresses the purple horizontal coordinate, fixed reset descriptor and elapsed time. Recompute the first learned action after each physics step. At deployment all control actions come from the trained neural network. |
| 4 | Check both commands at all 960 grid starts and at a 770-start continuous development panel. Stop at the first measured candidate that passes both. Run the final independent confirmation on new positions. |

A wrong saturated suction output caused a width-32 student to carry red to the correct position and hold it there until timeout. With action \\(a=\\tanh z\\) and teacher target \\(u\\), squared error has gradient \\(2(a-u)(1-a^2)\\). Logistic cross-entropy with target \\((1+u)/2\\) and logit \\(2z\\) has gradient \\(a-u\\). Both target the same conditional mean action. Adding 0.15 times the logistic loss to squared error preserves a learning signal at saturation. Ten pilot checkpoints selected a learning rate of 0.003 and an eight-start base collection group before the three-seed run.

{table(["Intervention in development order", "Sources with all 960 command pairs correct", "Median first grid pass among passing sources"], srows)}

With collection, regularization, learning rate, and one-action decoding held fixed, pure squared loss passed {overall["continuous_exact"]}/210 grids and pure logistic loss passed {overall["logistic_exact"]}/210. The median first passes were {num(overall["continuous_median_first_exact"])} and {num(overall["logistic_median_first_exact"])} updates respectively. The final recipe also changes the learning rate, collection-group size, and validation panel. Its speed reflects the combination.

The early four-action controller passed on-grid for {overall["way4_exact"]}/210 sources. Only {sum(j["uniform"]["metrics"]["correct_pairs"] == 1024 for j in g4)}/{len(g4)} passed every pair on the original 1,024-position uniform holdout. A failed pickup near the center exposed oscillation inside the four-action chunk. Replanning after one action and adding continuous development starts improved transfer.

A supervised teacher action at every student step supplies more information than a terminal PPO reward. The teacher is a substantial task-specific prior. Its stand-alone calibrated feedback law solved all 960 grid pairs on {sum(j["teacher"]["correct_pairs"] == 960 for j in ctrl)}/{len(ctrl)} sources. The source weights with the new decoder and masking, before gradient training, did so on {sum(j["source_with_decoder"]["correct_pairs"] == 960 for j in ctrl)}/{len(ctrl)}. The neural result measures how quickly a cloned motor can acquire this calibrated behavior. The 32-trial self-only row uses neither the waypoint supervisor nor expert actions. It is the comparison to use for a weaker supervision assumption.

[Convergence by update budget]({R}convergence.png) · [Teacher and decoder controls](control_ablation.py) · [Training and selection protocol](PROTOCOL.md)""")
    sections.append(accelerator_text(rows, table, R))
    sections.append(representation(rows, table, R))
    sections.append(self_text(rows, num, R))
    sout = []
    for i in range(1, 4):
        cc = [x for x in cost if int(x["seed"]) == i]
        hh = [x for x in held if int(x["seed"]) == i]
        sout.append(
            [
                i,
                len(cc),
                num(med(cc, "updates")),
                num(med(cc, "training_episodes")),
                num(med(cc, "selection_episodes")),
                sum(int(v["wrong_branches"]) for v in hh if v["panel"] == "uniform"),
                sum(int(v["wrong_branches"]) for v in hh if v["panel"] == "tight"),
            ]
        )
    sections.append(f"""## Independent validation and cost for the earlier Adam motor

{table(["Adaptation seed", "Sources", "Median updates", "Median training episodes/probes", "Median selection episodes", "Wrong uniform branches", "Wrong inner-edge branches"], sout)}

Each held-out panel has 1,024 scenes and two executed commands per scene. Across all 630 fits this gives {num(sum(2 * int(x["cells"]) for x in held))} held-out branch executions. The public scalar-environment subset produced {audit["scalar_packed_disagreements"]} disagreements with the packed simulator. Each fitted motor sees the same held-out scene panel, which enables paired comparisons. The latent command and deterministic motor identify the outcome probability exactly at each enumerated start. Performance elsewhere on the continuum remains an empirical generalization result.

Across the 630 fits, the median training cost was {num(med(cost, "training_steps"))} environment steps and the median selection cost was {num(med(cost, "selection_steps"))} additional environment steps. Median elapsed fit time including acquisition and selection was {med(cost, "wall_seconds"):.2f} seconds under the concurrent local workload. At the 90th percentile the fit required {num(np.quantile([int(x["updates"]) for x in cost], 0.9))} gradient updates. The largest budget used was {max(int(x["updates"]) for x in cost):,}. {floor} fits passed before a gradient update after changing the decoder and frame. We charge collection, reconstruction of successful trajectories, one-step gain probes, teacher calibration and student training separately. Certification dominates the interaction count for many fast fits. Update counts identify the first passing measured milestone; convergence can occur between measurements.

Across the readout fits, 58 of 126 early (2,400-step) source checkpoints passed with at most one readout fit. All 126 late (240,000-step) sources did so. Across widths, the corresponding counts were 162/210 for width 32 and 209/210 for width 384.

This is one deterministic toy manipulation environment with a binary success outcome, left/right symmetry, known action semantics and reset access. All original fits share one demonstration design per expert and width, and their five BC budgets are checkpoints along the same history. The three adaptation seeds vary both collection and optimization. They do not provide independent BC retrainings.

[Per-source costs]({R}final-costs.csv) · [Per-source continuous results]({R}continuous-confirmation.csv) · [Checksums and completeness audit]({R}audit.json)""")
    sections.append(f"""## Preserving the ordinary diffusion interface

The weights-only alternative labels **both possible four-action continuations at the same visited state**. Before commitment, they are equally likely. Once the red box moves beyond a short displacement threshold, the teacher continues toward its realized side. During training the student sees a forward-noised action chunk. For two teacher chunks, their known Gaussian forward-noise likelihoods give their posterior weights. Regressing to that posterior mean removes the extra randomness from sampling one target label. Mirrored hidden-unit pairs enforce horizontal reflection symmetry at the original network width. At deployment the saved policy uses the original eight stochastic reverse steps, the same observation and the original action-chunk interface.

Reflection by itself only relates two mirrored starts. A purple-side-split policy can satisfy that symmetry and still be deterministic at each start. Training on both continuations at a common state supplies the within-start choice.

The selected late-purple ordinary checkpoint achieved {dp["rmse"]:.4f} RMS at {pct(dp["success"])} native success in the high-precision test. Its interval concerns the **mean squared per-start error** over the fixed grid. Individual starts still have finite-rollout uncertainty. The full-factorial 1,024-update screen and larger continuation runs are in the ablation table.

[Higher-precision stochastic results]({R}high-precision.csv) · [Posterior-target implementation](mixture_motor.py) · [Public ordinary sampler checks]({OUTLINK}ordinary_public/s995131/receipt.json)""")
    sections.append(slice_text(rows, table, R))
    sections.append(native_text(rows, table, R, OUTLINK))
    ar = load(OUT / "targets" / "s993073" / "receipt.json")
    known = load(OUT / "targets" / "s998321" / "receipt.json")["known_targets"]
    shared_targets = load(OUT / "targets" / "s2004000011" / "receipt.json")["known_targets"]
    fitted = ar["fitted_targets"]
    tab = load(OUT / "table_target" / "s993083" / "receipt.json")["panels"]
    sections.append(f"""## Arbitrary desired surfaces

Let \\(t(s)\\) be the requested probability of right. Draw the persistent command right with probability \\(t(s)\\). If each branch succeeds and obeys its command, the realized right probability is \\(t(s)\\). More generally its joint right mass is \\((1-t)P(R\\mid L,s)+tP(R\\mid R,s)\\), and its conditional right fraction divides that mass by the corresponding mixture success rate. This identity is why both branches and failures are checked.

We tested the Adam-fitted motor and repeated the protocol on the faster exported readout. The readout faced all 14 original expert surfaces, constant right probabilities 0.1, 0.9 and 0.99, an asymmetric continuous wave, and a continuous ramp. Three surfaces also received a continuous-position test. Across {num(sum(v["ordinary_episodes"] for v in known.values()))} ordinary executions the number of command mismatches was {sum(v["command_errors"] for v in known.values())}. The exact per-start target error was {max(v["exact"]["rmse"] for v in known.values()):.4f}. The sampled maps fluctuate at the expected binomial scale. The shared-calibration purple motor repeated the same test with fresh noise and off-grid positions. It had {sum(v["command_errors"] for v in shared_targets.values())} command mismatches in {num(sum(v["ordinary_episodes"] for v in shared_targets.values()))} executions. [Shared-calibration target tests]({OUTLINK}targets/s2004000011/receipt.json)

In the first motor run, we also learned the gate from target examples. A six-coefficient model trained on 192 grid cells with 64 target labels per cell had held-cell RMS {fitted["asymmetric-wave-n64"]["held_rmse"]:.3f} on the asymmetric wave and {fitted["continuous-ramp-n64"]["held_rmse"]:.3f} on the ramp. On balanced shuffle its held-cell RMS was {fitted["balanced-shuffle-n64"]["held_rmse"]:.3f}. A table trained on labels at **every** cell recovered the deterministic checkerboard at RMS {tab["one-cell-checkerboard-n4"]["exact_target_rmse"]:.3f} with four labels per cell. On independently random soft probabilities, 256 labels per cell gave RMS {tab["soft-shuffle-n256"]["exact_target_rmse"]:.3f}. An arbitrary unseen cell needs either its requested probability or a generalization assumption.

For Lucas's ideal weighted log objective, $\\sum_j t_j \\log p_j = \\log a - H(t) - D_{{KL}}(t\\|q)$. A prescribed target therefore has a direct distribution-matching interpretation while keeping a separate reward for native success. Plain outcome entropy attains its maximum at uniformity. With unequal request frequencies and fixed native success, minimizing expected waiting time $w_R/q+w_L/(1-q)$ yields $q=\\sqrt{{w_R}}/(\\sqrt{{w_R}}+\\sqrt{{w_L}})$. If 90% of requests are right, the waiting-time optimum is 75% right. The distinction matters when translating a desired heatmap into a training objective.

The ordinary side-masked target-learning comparison reweights verified successful trajectories by desired cell and side before diffusion imitation. The ideal trajectory reweighting factor is \\(t(y\\mid s)/p_0(y\\mid s)\\) wherever the source has support. It keeps the source's successful motion distribution within each outcome. Explicit exploration or interventions are needed when the source supplies no example of a requested side.

[Target maps]({R}arbitrary-targets.png) · [Known targets on the exported readout]({OUTLINK}targets/s998321/receipt.json) · [Fitted target receipts]({OUTLINK}targets/s993073/receipt.json) · [Tabular target estimates]({OUTLINK}table_target/s993083/receipt.json)""")
    sections.append(target_text(table, OUTLINK))
    sections.append(archive_text(rows, table, R, OUTLINK))
    public_exports = {}
    for label in ("shared-readout-motor", "self-dense-motor"):
        j = load(OUT / "singleton" / label / "receipt.json")
        public_exports[label] = [
            sum(v["episodes"] for v in j["panels"].values()),
            sum(v["command_errors"] for v in j["panels"].values()),
        ]
    sections.append(f"""## Run locally

For a compact entry point, the [shared-calibration controller]({OUTLINK}selected/shared-readout-motor.pt), [dense self-imitation controller]({OUTLINK}selected/self-dense-motor.pt) and [ordinary calibrated diffusion actor]({OUTLINK}selected/ordinary-calibrated.pt) are all loadable exports of the late purple source. The public one-scene deployment API tested both commands and an asymmetric random command at each of the 960 grid and 2,048 fresh continuous starts. The shared-calibration motor gave {public_exports["shared-readout-motor"][1]} incorrect placements in {public_exports["shared-readout-motor"][0]:,} calls and the dense self-imitation motor gave {public_exports["self-dense-motor"][1]} in {public_exports["self-dense-motor"][0]:,}. [Shared motor deployment checks]({OUTLINK}singleton/shared-readout-motor/receipt.json) · [Self-imitation deployment checks]({OUTLINK}singleton/self-dense-motor/receipt.json)

Run these commands from the plunger-behavior-cloning checkout. The fit command prints the trained checkpoint, its SHA-256 and the achieved certificate. Existing matching receipts are reused.

```sh
.venv/bin/python studies/local_balance/fit_policy.py purple-side-split-w128-u240000 --method readout
.venv/bin/python studies/local_balance/policy.py outputs/local_balance/selected/readout-balanced-motor.pt --purple 0.32 --plunger -0.93 --right-probability 0.5 --seed 123
.venv/bin/python studies/local_balance/policy.py outputs/local_balance/selected/readout-balanced-motor.pt --target plunger-ramp --seed 123
```

The default `--method readout` retains the source features. Use `--method shared-readout` to reuse the historical balanced control’s calibration. Add `--shared-base 2` for the replicated smaller training groups. Use `--method self-only` for adaptive self-imitation and terminal-reward search, `--method self-robust` to include continuous-position reward search, `--method ordinary` for the ordinary diffusion interface with the geometric teacher, or `--method ordinary-self` for the ordinary sampler supervised by its own learned conditional motor. A caller can pass any reset probability to `PreparedMotor.run`. Use `--method self-dense` for the highest-budget reward-only continuous check. The CLI accepts `--target-grid` with a 30 × 32 NumPy array ordered by purple position, then plunger position. Use `ordinary-calibrated.pt` with the existing benchmark loader for the refined weights-only alternative. To calibrate another native checkpoint, run `native_calibrate.py --checkpoint PATH`. For a target inferred from sparse binary demonstrations, run `fit_surface.py counts.npz gate.npz --conservative` with arrays `right` and `total`, then pass `gate.npz` to `--target-grid`. The estimator of per-start squared error subtracts \\(\\hat q(1-\\hat q)/(g-1)\\) from each squared error for a cell with \\(g\\ge2\\) successes. Signed corrected MSE is retained in the data, and square roots use a zero lower bound. The joint left/right/failure metric includes every cell. The exact command enumeration needs no binomial correction.

[Protocol](PROTOCOL.md) · [Experiment log](JOURNAL.md) · [Estimator and native evaluator](core.py) · [Export manifest]({OUTLINK}selected/manifest.json)""")
    (HERE / "RESULTS.md").write_text(
        ("\n\n".join(sections) + "\n").replace("\\(", "$").replace("\\)", "$")
    )
    print("Wrote", HERE / "RESULTS.md")


if __name__ == "__main__":
    run()
