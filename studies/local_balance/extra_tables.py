"""Secondary study tables used in the final report."""

import numpy as np
from analyze import OUT, REPORT, load


def self_text(read, fmt, link):
    rows = read(REPORT / "self-only.csv")
    score = sum(int(x["grid_pairs"]) == 960 for x in rows)
    first = sum(int(x["stages"]) == 1 for x in rows)
    second = sum(int(x["stages"]) == 2 for x in rows)
    escalated = len(rows) - first - second
    uniform = sum(int(x["uniform_pairs"]) == 1024 for x in rows)
    tight = sum(int(x["tight_pairs"]) == 1024 for x in rows)
    repaired = [x for x in rows if int(x["stages"]) > 1]
    robust = read(REPORT / "self-robust.csv")

    def perfect(field, size):
        return sum(int(x[field]) == size for x in robust)

    misses = sum(int(x["after_tight_wrong"]) for x in robust)
    replicated = read(REPORT / "self-only-three-seeds.csv")
    n = len(replicated)
    first_exact = sum(int(x["grid_before"]) == 960 for x in replicated)
    dense_exact = sum(int(x["grid_after"]) == 960 for x in replicated)

    def wrong(when, panel):
        return sum(int(x[f"{when}_{panel}_wrong_pairs"]) for x in replicated)

    return f"""## A second route using only the clone's actions and native rewards

Starting from 32 rollouts at 16 positions, horizon-wide direction conditioning and horizontal reflection gave {first}/{len(rows)} perfect grid motors directly. For each remaining model we fitted two linear probes to the existing hidden units using its own observed attachment and transport progress. We perturbed the existing output layer along those probe directions, ranked candidates by actual terminal reward on difficult and previously successful starts, and retained improvements after a full-grid check. The accepted perturbations fold into the network weights. There is no additional action controller at deployment.

Terminal-reward search recovered {second} more source checkpoints. The final {escalated} required a larger 256-episode source collection. The adaptive procedure reached **{score}/{len(rows)} perfect grids** with no waypoint teacher or new expert demonstrations. Among cases entering the second stage, median total simulator interactions including search and selection were {np.median([int(x["total_episodes_including_selection"]) for x in repaired]):,.0f}. At 1,024 independently sampled continuous positions, {uniform}/{len(rows)} policies passed every command. On the 1,024 inner-edge positions, {tight}/{len(rows)} passed every command. 

We then allowed self-only reward search to inspect a 770-position continuous development set while retaining every exact grid command. With both versions rerun on identical fresh panels, the count of policies passing every uniform start rose from {perfect("before_uniform_pairs", 1024)} to **{perfect("after_uniform_pairs", 1024)}/{len(robust)}**, and the inner-edge count rose from {perfect("before_tight_pairs", 1024)} to **{perfect("after_tight_pairs", 1024)}/{len(robust)}**. Across the repaired policies the difficult panel had {misses} incorrect commands out of {len(robust) * 2048:,} executed. The median additional search and validation cost was {fmt(np.median([int(x["additional_episodes"]) for x in robust]))} episodes. The geometry-informed method retains the strongest three-seed validation.

Repeating the full adaptive procedure on all three seed pairs gave {first_exact}/{n} exact grids. We then added 4,097 interleaved plunger positions at each inner purple edge and 1,024 further random positions to the earlier development panel. This dense terminal-reward search retained {dense_exact}/{n} exact grids. On a new **matched** 4,096-position panel per policy, uniform-position misses changed from {wrong("before", "uniform")} to {wrong("after", "uniform")}, and inner-edge misses from {wrong("before", "tight")} to {wrong("after", "tight")}, out of {n * 4096:,} start pairs per panel. The dense checks cost a median of {np.median([int(r["dense_extra"]) for r in replicated]):,.0f} extra episodes. The 4,096 positions in each panel were shared across policies.

[All three self-only seeds]({link}self-only-three-seeds.csv) · [Self-only per-source results]({link}self-only.csv) · [Paired reward-only continuous repair]({link}self-robust.csv) · [Adaptive procedure](self_pipeline.py) · [Terminal-reward search](reward_search.py)"""


def slice_text(read, table, link):
    rr = read(REPORT / "matched-60k.csv")
    lines = []
    for name, label in [
        ("source", "Original clone"),
        ("rarity", "Lucas, 512 outer updates"),
        ("entropy", "Conditional entropy, 512 outer updates"),
        ("native", "Ordinary teacher-continuation diffusion, 1,024 gradient updates"),
    ]:
        part = [x for x in rr if x["method"] == name]
        lines.append(
            [
                label,
                len(part),
                f"{np.sqrt(max(0, np.mean([float(x['corrected_mse']) for x in part]))):.3f}",
                f"{100 * np.mean([float(x['success']) for x in part]):.2f}%",
            ]
        )
    return f"""A common-random-number confirmation at the 60,000-BC-update checkpoint compared every expert surface and width. Each of the 42 sources received 64 new rollouts per start per method.

{table(["Method", "Sources", "Pooled within-start RMS", "Native success"], lines)}

[Matched 60k-BC confirmation]({link}matched-60k.csv)"""


def target_text(table, link):
    dr = OUT / "native_targets" / "s975701-u8192-lr0.0003"
    nr = []
    for t in (
        "constant-0.1",
        "constant-0.5",
        "constant-0.9",
        "plunger-ramp",
        "asymmetric-wave",
        "single-cell-checkerboard",
    ):
        vals = [
            load(dr / n / t / "result.json")["metrics"]["rmse"]
            for n in ("purple-side-split-w128-u240000", "plunger-ramp-w128-u60000")
        ]
        nr.append([t, *[f"{v:.3f}" for v in vals]])
    dest = OUT / "gate_calibration" / "s995401-n64-test64"
    cr = load(dest / "purple-side-split-w128-u240000" / "u128" / "receipt.json")["targets"][
        "constant-0.9"
    ]
    m = cr["measurement"]
    naive = m["naive"]["metrics"]["joint_rmse"]
    joint = m["joint"]["metrics"]["joint_rmse"]
    return f"""Native side-masked replay imitation achieved the following target RMS on 128 independent executions per grid start. Selection used development starts and up to 8,192 gradient updates.

{table(["Requested surface", "From purple-side split", "From plunger ramp"], nr)}

When a learned branch is imperfect, a calibrated mixture can still improve target tracking. We estimated the left, right and failure probabilities of each branch using 64 executions per command per start. A two-branch model can reach outcome vectors on the line segment between these two probability triples. Projecting the desired triple onto the segment gives the least-squared joint-error gate. For the partially trained purple motor at update 128, with a requested 90% right, held-out joint RMS changed from {naive:.3f} with the raw gate to {joint:.3f} with the fitted projection. Some requested outcome vectors lie outside that attainable segment.

Maximum conditional entropy selects a uniform binary outcome. For a prescribed surface, minimizing conditional divergence to that surface retains the target-matching interpretation. A uniform outcome, a deterministic checkerboard, and a smooth 90%-right surface can all be valid specifications of this second task.

[Imperfect-branch gate calibration]({link}gate_calibration/s995401-n64-test64/purple-side-split-w128-u240000/u128/receipt.json)"""


def accelerator_text(read, table, link):
    v = read(REPORT / "readout-costs-and-validation.csv")
    base = read(REPORT / "final-costs.csv")

    def med(rows, k):
        return float(np.median([float(x[k]) for x in rows]))

    lines = []
    for i in (1, 2, 3):
        xy = [r for r in v if int(r["seed"]) == i]
        lines.append(
            [
                i,
                len(xy),
                int(med(xy, "readout_fits")),
                sum(int(r["gradient_updates"]) > 0 for r in xy),
                int(med(xy, "training_episodes")),
                int(med(xy, "selection_episodes")),
                sum(int(r["uniform_wrong"]) for r in xy),
                sum(int(r["tight_wrong"]) for r in xy),
            ]
        )
    variants = {
        "Early BC (2.4k)": lambda name: name.endswith("-u2400"),
        "Late BC (240k)": lambda name: name.endswith("-u240000"),
        "Width 32": lambda name: "-w32-" in name,
        "Width 384": lambda name: "-w384-" in name,
    }
    by = []
    for label, keep in variants.items():
        xy = [r for r in v if keep(r["name"])]
        by.append(
            [
                label,
                len(xy),
                int(med(xy, "readout_fits")),
                sum(int(r["readout_fits"]) <= 1 for r in xy),
                round(med(xy, "student_episodes")),
                int(med([r for r in base if keep(r["name"])], "updates")),
            ]
        )
    reps = [load(f) for f in (OUT / "dense_edges" / "n16384").glob("*/*/receipt.json")]
    edge_trials = sum(j["episodes"] for j in reps)
    edge_misses = sum(j["metrics"]["cells"] - j["metrics"]["correct_pairs"] for j in reps)
    return f"""## Faster convergence by fitting the last layer

The cloned actor already contains hidden features for reaching, grasping, carrying and releasing. At one training round we keep those features fixed and fit two outputs, horizontal motion and suction, to the calibrated teacher's actions. We first regress clipped inverse-tanh targets on standardized hidden features, with a quadratic penalty toward the clone's original weights. Two damped Newton steps per action then minimize the convex bounded-action logistic loss on those features. One readout fit consists of one two-output ridge solve and four scalar-output Newton solves. A minibatch Adam step and a readout fit have different costs.

Of {len(v)} fitted policies, {sum(int(r["grid_pairs"]) == 960 and int(r["development_pairs"]) == 770 for r in v)} passed all 960 grid and 770 development starts in both directions. {sum(r["frozen_except_first_two_outputs"] == "True" for r in v)} retained every original parameter outside the two fitted output rows and biases, verified by exact tensor comparison. The median was {med(v, "readout_fits"):.0f} readout fit with {med(v, "student_episodes"):.0f} teacher-labeled student/teacher-mixture episodes. Across the entire initialization and adaptation the median was {med(v, "training_episodes"):,.0f} training episodes or probes, plus {med(v, "selection_episodes"):,.0f} selection episodes. The original Adam recipe used medians of {med(base, "updates"):.0f} gradient updates and {med(base, "training_episodes"):,.0f} training episodes or probes. The largest readout count was {max(int(r["readout_fits"]) for r in v)}.

{table(["Seed", "Fits", "Median readout fits", "Needed Adam", "Median training queries", "Median selection queries", "Wrong uniform branches", "Wrong inner-edge branches"], lines)}

{table(["Source group", "Fits", "Median readout fits", "One fit or fewer", "Median student episodes", "Median original Adam updates"], by)}

The faster recipe received fresh positional tests at seed 998311. Four representative checkpoints from each of the Adam and readout methods also received a dense scan of 16,384 interleaved plunger positions at each of the four purple-band boundaries. Across {edge_trials:,} executed branches this scan found {edge_misses:,} start pairs with a failed or wrong command. These are finite samples of a continuous domain.

[Interaction-cost curves]({link}simulator-cost.png) · [Readout costs and independent tests]({link}readout-costs-and-validation.csv) · [Readout implementation](readout.py)"""


def other_ppo(conf, table):
    lines = []
    for method, label in [
        ("rarity@512", "Lucas rarity"),
        ("waiting@512", "Expected waiting time"),
        ("worst-side@512", "Worst successful side within a start"),
    ]:
        rr = [r for r in conf if r["method"] == method]
        mse = np.mean([float(r["corrected_mse"]) for r in rr])
        lines.append(
            [
                label,
                len(rr),
                f"{np.sqrt(max(0.0, mse)):.3f}",
                f"{100 * np.mean([float(r['success']) for r in rr]):.2f}%",
            ]
        )
    deep = []
    for end in (r for r in conf if r["method"] == "rarity@8192"):
        src = next(r for r in conf if r["source"] == end["source"] and r["method"] == "source")
        deep.append(
            [
                end["source"],
                f"{100 * float(src['right']):.1f}%",
                f"{100 * float(end['right']):.1f}%",
                f"{float(src['rmse']):.3f}",
                f"{float(end['rmse']):.3f}",
                int(end["both"]),
                f"{100 * float(end['success']):.2f}%",
            ]
        )
    return f"""A second matched comparison used 512 outer updates and 128 fresh trials per grid start. Minimizing expected waiting time for an equally likely requested side corresponds to minimizing the average of the reciprocals of its two joint success probabilities. Its derivative weights hits in inverse proportion to the **square** of their estimated probability. The worst-side objective maximizes the smaller of the two joint side-success probabilities within each start. Both use the same seven smoothed or tie-split reference observations. All three still require a scored trajectory showing the missing outcome to give it direct credit.

{table(["Reward at 512 updates", "Sources", "Pooled within-start RMS", "Native success"], lines)}

The four longer Lucas runs used 983,040 training rollouts per policy and were remeasured with 128 fresh trials at each start. The 90%-right and ramp controls show how much the original stochastic optimizer can achieve when it can already sample both sides. The purple split exposes the limit of the same feedback signal.

{table(["Checkpoint", "Initial right", "Final right", "Initial RMS", "Final RMS", "Starts showing both / 960", "Final success"], deep)}"""
