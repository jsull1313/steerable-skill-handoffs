"""Research comparisons for support, source features, stochastic tails, and unknown targets."""

import numpy as np
from analyze import BEST, REPORT, load
from core import OUT
from matched_slice import NATIVE
from native_continuous import DEST as CONTINUOUS_NATIVE
from package_policy import NAME, ORDINARY
from sweep import sources


def representation(read, table, link):
    names = sorted(sources("factorial"))
    rows = []
    for base in (1, 2, 4, 8):
        variant = BEST.replace("-b8-", f"-b{base}-") + "-irls-shared-even-n50-u60000"
        fits = [load(OUT / "waypoint" / variant / n / "result.json") for n in names]
        held = [
            load(OUT / "continuous" / "s998331-n1024" / "waypoint" / variant / n / "receipt.json")[
                "panels"
            ]
            for n in names
        ]
        hs = [j["history"][-1] for j in fits]
        c = fits[0]["calibration"]
        fixed = (
            c["native"]["native_trials"]
            + c["reconstructed_trials"]
            + c["probed_episodes"]
            + c["calibration_episodes"]
        )
        wrong = sum(
            1024 - j[k]["metrics"]["correct_pairs"] for j in held for k in ("uniform", "tight")
        )
        rows.append(
            [
                base,
                int(np.median([h["train_episodes"] for h in hs])),
                sum(h["train_episodes"] for h in hs),
                sum(h["gradient_updates"] > 0 for h in hs),
                sum(h["grid"]["correct_pairs"] == 960 for h in hs),
                wrong,
            ]
        )
    scratch = BEST.replace("-b8-", "-b8-scratch-") + "-irls"
    shots = [
        np.load(OUT / "waypoint" / scratch / n / "best-branches.npz")["outcomes"] for n in names
    ]
    scratch_hit = sum(np.all(o == [0, 1]) for o in shots)
    cold = load(OUT / "cold_repeat" / "receipt.json")["cases"]
    independent = load(OUT / "independent_positions" / "base998999-n4096" / "summary.json")
    edges = [load(f) for f in (OUT / "dense_edges" / "n8192-inner").glob("*/*/receipt.json")]
    edge_bad = sum(r["episodes"] // 2 - r["metrics"]["correct_pairs"] for r in edges)
    n_policy = independent["policies"]
    n_scene = independent["positions_per_panel"]
    # With equal sample counts, AM-GM bounds the probability of zero errors
    # by the all-policies-average success probability to the total trial count.
    mean_limit = -np.expm1(np.log(0.025) / (n_policy * n_scene))
    worst_limit = -np.expm1(np.log(0.05 / (2 * n_policy)) / n_scene)
    replicated = read(REPORT / "shared-readout-three-seeds.csv")
    own_shared = load(OUT / "independent_positions" / "base2003000007-n4096" / "summary.json")
    grouped = []
    for seed in (1, 2, 3):
        sz = [v for v in replicated if int(v["seed"]) == seed]
        grouped.append(
            [
                seed,
                int(sz[0]["donor_calibration"]),
                int(np.median([int(v["training_episodes"]) for v in sz])),
                sum(int(v["training_episodes"]) for v in sz),
                int(np.median([int(v["selection_episodes"]) for v in sz])),
                sum(int(v["gradient_updates"]) > 0 for v in sz),
                sum(int(v["grid_pairs"]) == 960 for v in sz),
                sum(int(v["uniform_wrong_pairs"]) + int(v["tight_wrong_pairs"]) for v in sz),
            ]
        )
    return f"""We also reused one calibration from the historical balanced control, which is outside the 210-checkpoint factorial. This cost {fixed} native collection, reconstruction, gain-probe and distance-search interactions once. The following counts charge every additional student's training episodes separately. Certification remains additional. Each variant received fresh uniform and inner-edge tests.

{table(["Base group size", "Median student episodes", "Student episodes for all 210", "Fits needing Adam", "Exact grids / 210", "Wrong held-out start pairs"], rows)}

The two-start base group was the smallest group to pass the full first sweep without an Adam fallback. We repeated it across the three joint training and collection seeds, calibrating the historical donor separately once per seed. Independent confirmation used 2,048 uniform and 2,048 inner-edge positions per trained policy, each tested in both directions.

{table(["Seed", "One-time donor cost", "Median student episodes", "All student episodes", "Median selection episodes", "Fits needing Adam", "Exact grids / 210", "Wrong held pairs"], grouped)}

A second confirmation sampled different positions for every shared-calibration student after its weights were frozen. Across {own_shared["episodes"]:,} branch executions, {own_shared["uniform_incorrect_pairs"]} uniform pairs and {own_shared["tight_incorrect_pairs"]} inner-edge pairs had a direction or placement error.

[All shared-calibration fits]({link}shared-readout-three-seeds.csv) · [Per-policy independent positions]({link}independent-positions-shared.csv)

The original features mattered. With fresh random weights of the same widths, the same geometry teacher, source-specific calibration and a budget up to 4,096 fitting milestones, {scratch_hit}/210 selected policies passed the grid. The trained source features allowed all 630 source-specific readouts to reach the grid objective with their hidden layers frozen. Random initialization used the same seed within each width, so this control does not give 210 independent random networks.

For replication, four example fits started from empty output directories, including the ordinary sampler. All learned tensors matched the references in {sum(not c["different_tensors"] for c in cold)}/{len(cold)} cases. The serialized container can have a different file hash after a fresh save.

The further test with unique positions for each trained readout executed **{independent["episodes"]:,} branches**. It found {independent["uniform_incorrect_pairs"]} incorrect uniform start pairs and {independent["tight_incorrect_pairs"]} incorrect inner-edge pairs, using {independent["positions_per_panel"]:,} scenes per policy per panel. These positions were drawn after freezing all 630 weights. A failure here means either requested direction goes wrong at a sampled position. For each continuous test distribution the mean failure probability over the 630 fixed policies is bounded above by {1e6 * mean_limit:.2f} per million at simultaneous 95% confidence across the two distributions. With zero errors and equal trials per policy, the probability of that observation is at most the average success probability raised to the total number of independent positions. Bonferroni bounds for every individual policy and panel give a looser simultaneous upper bound of {100 * worst_limit:.3f}% per position. These bounds apply to the specified sampling distributions.

A second test placed 8,192 interleaved plunger coordinates along each of the two inner boundaries, where earlier models made most of their errors. Across {len(edges)} policies and {sum(r["episodes"] for r in edges):,} further executed branches, {edge_bad} start pairs had either direction wrong. [Unique-position results]({link}independent-positions.csv)"""


def operational_text(read, table, link):
    rows = read(REPORT / "operational-outcomes.csv")
    subset = []
    for name, method, lab in [
        (NAME, "source", "Purple clone"),
        (NAME, "rarity@8192", "Purple, Lucas 8,192"),
        ("right90-n50-u60000", "source", "90%-right clone"),
        ("right90-n50-u60000", "rarity@8192", "90%-right, Lucas 8,192"),
        (NAME, "readout-coin", "Purple, fitted directional motor"),
    ]:
        r = next(v for v in rows if v["source"] == name and v["method"] == method)
        subset.append(
            [
                lab,
                f"{float(r['normalized_conditional_variance']):.3f}",
                f"{100 * float(r['requested_side_in_8']):.2f}%",
                f"{float(r['waiting_capped_at_16']):.2f}",
            ]
        )
    temp = load(OUT / "temperature" / "s998701-n32-cells96" / NAME / "t6" / "receipt.json")[
        "metrics"
    ]
    comparisons = []
    for name in (
        NAME,
        "wavy-boundary-w384-u240000",
        "plunger-ramp-w128-u60000",
        "right90-n50-u60000",
    ):
        line = [name]
        for mode in ("rarity", "annealed-rarity-2", "annealed-rarity-4"):
            f = OUT / "confirmation" / "s937601-n128" / (mode + "@1536") / name / "receipt.json"
            if f.exists():
                m = load(f)["metrics"]
                line.append(f"{m['rmse']:.3f} / {100 * m['success']:.1f}%")
            else:
                line.append("—")
        comparisons.append(line)
    return f"""## What the probabilities mean for repeated attempts

Suppose the operator requests left or right with equal probability, and every failed motor attempt consumes a trial. We estimated the chance of finding the requested side in eight independent executions from the same start, along with the expected number of attempts when stopping at the first hit or at trial 16. For the stochastic motor we averaged over subsets of 128 fresh trials, an unbiased estimate for independent draws. For the learned two-direction motor we used the two executed branch outcomes and the prescribed reset coin.

{table(["Policy", "Normalized within-start variance", "Requested side appears in 8", "Mean attempts, capped at 16"], subset)}

A separate support diagnostic increased diffusion noise on 96 development starts. At six times native noise, the purple clone showed both sides on {temp["both"]}/96 starts in 32 tries each and succeeded {100 * temp["success"]:.1f}% of the time. We also ran rarity PPO at higher temperature for 256 updates, annealed the noise to its native value by update 1,024, and continued to 1,536. The likelihood ratio and prior penalty used the actual training variance. All confirmation below uses the ordinary inference noise.

{table(["Source", "Standard rarity RMS / success", "Start at 2×", "Start at 4×"], comparisons)}

[Operational outcomes by checkpoint]({link}operational-outcomes.csv)"""


def native_text(read, table, link, outlink):
    precise = next((OUT / "deep" / "s998201-n4096").rglob("receipt.json"))
    original = load(precise)
    candidate = load(OUT / "native_calibration" / "s998901" / "receipt.json")
    selection = load(OUT / "native_calibration" / "s998901" / "selection.json")
    large = load(OUT / "exhaustive_native" / "s2000000011-n16384" / "receipt.json")
    t1 = load(next((OUT / "tails" / "s1800000029-n32768-k32").rglob("receipt.json")))
    t2 = load(next((OUT / "tails" / "s1800000037-n32768-k32").rglob("receipt.json")))
    transfer = read(REPORT / "native-calibration-transfer.csv")
    lines = []
    for name in sorted(set(v["source"] for v in transfer)):
        line = [name]
        for k in ("original", "frozen-transfer"):
            x = next(v for v in transfer if v["source"] == name and v["version"] == k)
            line.append(f"{float(x['rmse']):.3f} / {100 * float(x['success']):.2f}%")
        lines.append(line)
    screen = [
        load(OUT / "mixture" / NATIVE / n / "result.json")["confirmation"]["final"]["metrics"]
        for n in sources("factorial")
    ]
    selfmotor = [
        load(f)["confirmation"]["selected"]["metrics"]
        for f in (OUT / "mixture" / (ORDINARY + "-self-teacher")).glob("*/result.json")
    ]
    port = read(REPORT / "native-portfolio.csv")
    portfolio = []
    for label in ("before", "after"):
        rr = [r for r in port if r["version"] == label]
        mse = np.mean([float(r["corrected_mse"]) for r in rr])
        portfolio.append(
            [
                label.title(),
                len(rr),
                f"{np.sqrt(max(0, mse)):.4f}",
                f"{100 * np.mean([float(r['success']) for r in rr]):.3f}%",
            ]
        )
    learned_beliefs = [
        load(f)["confirmation"]["selected"]["metrics"]
        for f in (OUT / "mixture" / (ORDINARY + "-self-teacher-occupancy")).glob("*/result.json")
    ]
    offgrid = load(CONTINUOUS_NATIVE / "receipt.json")["results"]
    offgrid_rows = []
    for label in ("before", "after"):
        part = [x for x in offgrid if x["version"] == label]
        line = [label.title()]
        for panel in ("uniform", "tight"):
            v = next(x for x in part if x["panel"] == panel)
            lo, hi = v["uncertainty"]["rmse_interval"]
            line.append(f"{v['metrics']['rmse']:.4f} ({lo:.4f}–{hi:.4f})")
            line.append(f"{100 * v['metrics']['success']:.3f}%")
        offgrid_rows.append(line)
    ci = large["uncertainty"]["rmse_interval"]
    return f"""The full 210-checkpoint ordinary-sampler screen at exactly 1,024 gradient updates gave pooled per-start RMS {np.sqrt(max(0, np.mean([r["corrected_mse"] for r in screen]))):.3f} and {100 * np.mean([r["success"] for r in screen]):.2f}% native success. A separate ordinary student learned two continuations from its own clone's self-imitation motor. Across the {len(selfmotor)} representative sources, development-selected checkpoints gave pooled RMS {np.sqrt(max(0, np.mean([r["corrected_mse"] for r in selfmotor]))):.3f} and {100 * np.mean([r["success"] for r in selfmotor]):.2f}% success. It used the environment's attachment and displacement signals, reflection and the clone's own trajectories, with no waypoint action labels.

We tested whether the training mixture should infer its persistent direction from the current state. In a mixture of closed-loop skills, the correct action mixture at a visited state weights each skill by its share of visits to that state. When the state represents the relevant dynamics and the probabilities and skills are exact, this preserves the mixture’s average state-action occupancy and terminal outcome law. We trained a small reflection-symmetric classifier on 192 teacher trajectories and checked it on 64 more. On these {len(learned_beliefs)} sources the learned-posterior variant achieved pooled RMS {np.sqrt(max(0, np.mean([r["corrected_mse"] for r in learned_beliefs]))):.3f} and {100 * np.mean([r["success"] for r in learned_beliefs]):.2f}% success. This refinement did not improve the overall nine-source result.

### Refining the residual bias of the ordinary sampler

The original purple checkpoint was retested with {original["episodes"]:,} rollouts, yielding RMS {original["metrics"]["rmse"]:.4f}. Most remaining bias was concentrated at the two plunger coordinates closest to the center. We searched three scalar changes that preserve horizontal reflection and fold into existing weights. They rescale the cup-to-red offset, shift suction logits, and rescale horizontal action logits. A 45-candidate screen and {selection["finalist_count"]}-candidate confirmation used {selection["selection_episodes"]:,} native reward episodes. The selected values were {selection["selected"]["settings"]}. A first independent {candidate["episodes"]:,}-rollout check gave RMS {candidate["metrics"]["rmse"]:.4f}.

A further **{large["episodes"]:,} fresh rollouts**, {large["repeats"]:,} per start, gave RMS **{large["metrics"]["rmse"]:.4f}** with a fixed-grid approximate 95% interval of {ci[0]:.4f}–{ci[1]:.4f} and {100 * large["metrics"]["success"]:.4f}% observed native success. Simultaneous exact binomial bounds across both tails of all 960 starts put every conditional right probability within **{100 * large["simultaneous_absolute_bound"]:.2f} percentage points** of 50% at 95% familywise confidence. Independent samples of 32,768 trials on each of the original scan's 32 most biased cells reduced their observed maximum absolute error from {100 * t1["tail"]["observed_max"]:.2f} to {100 * t2["tail"]["observed_max"]:.2f} percentage points. The selected cells can differ from the true worst cells.

We also took 2,048 independent diffusion draws at each of 512 new uniform positions and 512 new inner-edge positions. We held the scenes and random noise fixed across the two policies, giving 4,194,304 actual episodes. Each interval below reflects rollout uncertainty conditional on those sampled positions.

{table(["Purple weights", "Uniform RMS (95% interval)", "Uniform success", "Inner-edge RMS (95% interval)", "Inner-edge success"], offgrid_rows)}

[Paired continuous native results]({outlink}native_continuous/s2001000037-n2048/receipt.json)

Transferring the purple policy's frozen calibration to four other source policies gave the following paired result from 256 trials per cell. The geometry and objective were identical for every source.

{table(["Other source", "Original RMS / success", "Transferred settings RMS / success"], lines)}

A broader per-source adaptation used the 1,024-update ordinary checkpoints for every 60k-BC source. Each source tested nine frozen candidate adjustments, reevaluated up to four finalists on new positions and noise, then received independent paired confirmation of both the starting and selected policies at 128 trials per grid cell. Selection minimized signed per-start squared bias plus twice the native failure rate.

{table(["Per-source calibration", "Policies", "Pooled per-start RMS", "Native success"], portfolio)}

[42-policy native calibration]({link}native-portfolio.csv) · [Expanded native direction maps]({link}native-bias.png) · [Native calibration transfer]({link}native-calibration-transfer.csv) · [Exhaustive stochastic benchmark]({outlink}exhaustive_native/s2000000011-n16384/receipt.json)"""


def archive_text(read, table, link, outlink):
    allrows = read(REPORT / "targets-from-expert-labels-conservative.csv")
    new = [r for r in allrows if int(r["seed"]) in (998811, 998813, 998817) and r["labels"] == "16"]
    lines = []
    for name in (
        "plunger-ramp",
        "single-cell-checkerboard",
        "broad-checkerboard",
        "wavy-boundary",
        "balanced-shuffle",
        "asymmetric-wave",
        "independent-soft",
    ):
        r = [x for x in new if x["surface"] == name and x["cells"] == "192"]
        f = [x for x in new if x["surface"] == name and x["cells"] == "960"]
        lines.append(
            [
                name,
                f"{np.mean([float(x['smooth_held_rms']) for x in r]):.3f}",
                f"{np.mean([float(x['adaptive_held_rms']) for x in r]):.4f}",
                f"{np.mean([float(x['adaptive_all_rms']) for x in f]):.4f}",
            ]
        )
    receipt = load(OUT / "archive_gates/s998801-conservative/receipt.json")
    return f"""### Learning an unknown requested surface from demonstrations

We read the actual episode-side labels and checkpoint-training view indices from the archived demonstration pool. The 14 view counts reproduced the design surfaces exactly. We withheld 768 starts, independently subsampled one, four or 16 of each observed start's 50 demonstrations without replacement, and gave the estimator only the observed left/right counts. Two additional targets, a smooth asymmetric wave and independent random cell probabilities, used synthetic binary labels.

The estimator uses cross-validation across observed positions to choose a constant, smooth logistic surface, rectangular partition, or periodic tile pattern. It falls back to a constant if the cross-validated improvement is small relative to its variation across positions, and learns a separate shrinkage weight for the observed local counts. This supplies a useful prior for periodic demonstrations while allowing an arbitrary table when examples cover the grid. The table below averages three fresh demonstration subsamples after adding the conservative selection rule.

{table(["Target", "Smooth only, unseen RMS", "Adaptive, unseen RMS", "Adaptive, all cells observed RMS"], lines)}

The periodic rule learned both checkerboards from 192 starts. The shuffled assignments illustrate the cost of unobserved arbitrary cells. Across six target families and two coverage levels we executed {receipt["sampled_episodes"]:,} fresh rollouts with a gate estimated from labels and observed {receipt["command_errors"]} discrepancies between sampled commands and native placements. The motor can therefore execute the fitted gate exactly on the checked grid even when the inferred gate differs from the desired probabilities.

[Learned target maps]({link}learned-targets.png) · [Expert-label experiments]({link}targets-from-expert-labels-conservative.csv) · [Fit a gate from your counts](fit_surface.py) · [Example deployable checkerboard gate]({outlink}archive_gates/s998801-conservative/single-cell-checkerboard/cells192-labels16-s998801/gate.npz)"""
