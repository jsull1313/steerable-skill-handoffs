# Which changes improved the claw policy?

The strongest actor result was donor-diverse verified splicing. The strongest critic result was actual downstream delivery using the frozen outcome critic on a splice-trained actor. The specialist and DAgger revealed two different ways an actor can lose J₄. A concentrated splice bank hurt clearance late in training. A biased teacher preserved clearance and pushed the ending distribution away from the target.

![Actor learning curves and four-chunk downstream delivery](training-and-steering.png)

The left panel shows three-seed means and the 93.75% population ceiling. In the right panel small points are individual seeds and the larger marks are means. Each selector gets one intervention at the same time in an episode.

## Evidence and scoring

All 135 OSCAR jobs completed. The analysis uses 148 native-score files and 18 four-selector delivery evaluations from the [launch receipt](launch-receipt.json). Each native policy saw the same 128 fresh uniform starts and 64 independent trajectories per start. For each start we computed the probability that four draws include a compatible ending using distinct trials, then averaged over equally likely downstream requests and starts. Failures count against both tasks. Seed means have equal weight. RMS is the per-start deviation in conditional right probability from 50%, corrected for finite trial counts and expressed in percentage points.

Dedicated steering tests used a separate panel of 128 starts × four repeats per downstream request and seed. They executed the successor. The smaller delivery checks in the native evaluation files use 64 starts × two repeats per task and a different noise panel. All steering numbers in section 2 use the dedicated panel.

Intervals below resample 128 paired layouts with replacement 10,000 times, carrying both arms, all repetitions and all three fitted seeds together. They describe panel uncertainty conditional on these fits. Acquisition for the splice factorial used one bank per rule. New donor banks and more actor seeds are the relevant independent replications. The intervals are exploratory and unadjusted for the number of comparisons.

## 1. Equal-cost splice acquisition and episode weighting

The #04 specialist contributed one million demonstrations and the #17 99%-right expert contributed 10,000. Each row uses the same replay-step allowance within its case. Archived weights use the claw layout coordinates and blue-side partition. Generic weights use standardized start descriptors, sampled deployment starts and categorical outcomes. Both use learned decision focus and EMA.

| Expert | Splice rule | Weights | Verified | Donors | J₄ at 25k (%) | J₄ at 200k (%) | Clearance at 200k (%) | Direction RMS (pp) |
|---|---|---|---|---|---|---|---|---|
| 04 | score | archived | 2,000 | 24 | 92.50 | 91.67 | 95.45 | 5.70 |
| 04 | score | generic | 2,000 | 24 | 92.55 | 91.75 | 95.79 | 6.09 |
| 04 | diverse | archived | 1,708 | 89 | 92.95 | 93.50 | 99.78 | 3.37 |
| 04 | diverse | generic | 1,708 | 89 | 93.03 | 93.38 | 99.75 | 4.55 |
| 04 | uniform-prefix | archived | 431 | 165 | 93.01 | 93.45 | 99.79 | 3.99 |
| 17 | score | archived | 2,040 | 22 | 93.24 | 93.39 | 99.80 | 4.48 |
| 17 | score | generic | 2,040 | 22 | 93.36 | 93.53 | 99.68 | 2.43 |
| 17 | diverse | archived | 1,972 | 66 | 93.43 | 93.54 | 99.83 | 3.30 |
| 17 | diverse | generic | 1,972 | 66 | 93.50 | 93.55 | 99.78 | 3.05 |

| Paired change in native J₄ | Mean (pp) | Seed 0, 1, 2 (pp) | Layout 95% interval (pp) |
|---|---|---|---|
| #04 diverse − score, archived | +1.829 | +1.470, +2.005, +2.012 | [+1.210, +2.528] |
| #04 diverse − uniform-prefix, archived | +0.053 | +0.045, -0.113, +0.228 | [-0.101, +0.219] |
| #04 generic − archived, diverse bank | -0.127 | -0.188, +0.061, -0.256 | [-0.211, -0.045] |
| #17 diverse − score, archived | +0.151 | +0.140, +0.191, +0.121 | [+0.032, +0.275] |
| #17 generic − archived, score bank | +0.145 | +0.202, +0.149, +0.085 | [+0.051, +0.245] |
| #17 generic − archived, diverse bank | +0.015 | -0.019, +0.056, +0.008 | [-0.053, +0.082] |

At a cap of 88,547 replay steps on #04, scoring alone found the most verified splices and used the fewest donors. With archived weights, extending optimization from 25k to 200k reduced clearance from 98.95% to 95.45%. For the diverse bank it stayed above 99.7%. The mean 10th percentile of per-layout J₄ rose from 86.73% for score-only to 92.20% for diverse. The benefit reaches poorly served starts.

The 2.08 pp gap from ideal for the score-only specialist decomposes into 1.61 pp from clearance and 0.47 pp from conditional imbalance. For diverse splicing, the corresponding values are 0.06 and 0.19 pp. For this decomposition, hypothetically give each observed clear an independent fair side, average availability over all size-four subsets at its start, and subtract observed availability. This isolates the mathematical contribution of each surface to the score. The training cause remains open.

Uniform-prefix shuffled candidate prefix times while keeping the best supported match at each time and verifying every accepted splice. Its 431 examples from 165 donors essentially tied the 1,708 diverse ones from 89 donors. In the earlier 431-per-arm, 25k-update experiment, uniform-prefix, diverse and score reached 93.19%, 93.10% and 92.76% on a different panel. Both comparisons favor variety. Donor reuse, prefix timing and trajectory similarity change together. [Earlier matched-bank results](../commute-launch/pilot-diagnostics.json)

On the new panel, the archived general splice-adaptive #04 model scored 93.03% and the historical full model scored 93.73%. The corresponding seed-zero diverse/archived fit scored 93.62%, a gain of 0.58 pp over the former and a difference of −0.11 pp from the latter. Each archival #04 reference has one training seed. On #17 the replay budget was 75,772 steps. The score/archived checkpoints exactly match the archived 10k reference hashes at all three seeds. Count those scores once. The diverse/generic combination reached 93.55%, with a 0.20 pp gap to ideal. Generic weighting merits confirmation across both cases, including the missing uniform-prefix/generic cell.

## 2. The outcome critic as a deployment steerer

All scorers saw the same motor candidates at a single intervention. The actor retained its usual inputs and outputs. The direct scorer was trained for delivery. The outcome critic predicted left, right and failure. The selector used the requested task to choose the compatible ending.

| Actor or collection rule | Ordinary (%) | Random of four (%) | Delivery steerer (%) | Frozen critic (%) | Critic B (%) | Critic C (%) |
|---|---|---|---|---|---|---|
| source | 50.00 | 49.97 | 60.51 | 60.61 | 61.26 | 59.96 |
| random | 49.84 | 49.77 | 65.23 | 65.49 | 65.43 | 65.56 |
| decision | 49.80 | 49.87 | 65.01 | 65.20 | 65.89 | 64.52 |
| critic | 49.74 | 49.90 | 65.36 | 65.56 | 65.76 | 65.36 |
| critic-total | 49.80 | 49.84 | 65.62 | 65.85 | 66.80 | 64.91 |
| splice | 49.90 | 49.90 | 69.14 | 69.34 | 68.36 | 70.31 |

On the source actor the critic gained 10.64 pp over random choice (paired layout interval 9.57 to 11.75). On the splice student it gained 19.43 pp (17.45 to 21.48). The splice student with the same frozen critic beat the critic-collected student by 3.78 delivery points (2.70 to 4.85), positive in each seed. The dedicated scorer and outcome critic were within 0.26 pp across all six actor types. A second dedicated scorer brought little in this particular environment. Correct ending and successful delivery coincided on every observed dedicated-panel execution. Tasks where several endings admit different successor success probabilities could separate these approaches.

Every actor reached the supplied red-held/idle intervention gate on these panels. This establishes useful chunk ranking and reuse after changing the actor. Choosing *when* to steer without a claw-specific signal is still an open experiment. Four action chunks at one time and four complete independent trajectories are different resources. The 93.75% native ceiling is not a delivery benchmark for this selector.

## 3. Critic-guided acquisition (C2)

All students started from the same seed-specific 2,500-update adaptation actor and received 25,000 further updates. The critic-total row pays for the original critic labels within the same total interaction allowance. The other critic row treats an existing critic as available.

| Collection | Student J₄ (%) | Clearance (%) | B at four (%) | C at four (%) | Accepted trajectories | Acquisition steps |
|---|---|---|---|---|---|---|
| random | 92.90 | 99.86 | 93.06 | 92.74 | 1,890 | 268,957 |
| decision | 92.94 | 99.85 | 93.03 | 92.84 | 1,890 | 269,078 |
| critic | 92.92 | 99.86 | 93.09 | 92.75 | 1,889 | 269,038 |
| critic-total | 92.86 | 99.85 | 93.01 | 92.71 | 1,408 | 200,295 |
| splice | 93.13 | 99.84 | 93.16 | 93.09 | 4,627 | 269,157 |

| Paired change in native J₄ | Mean (pp) | Seed 0, 1, 2 (pp) | Layout 95% interval (pp) |
|---|---|---|---|
| Critic − random | +0.016 | -0.065, +0.102, +0.013 | [-0.055, +0.084] |
| Label-charged critic − random | -0.040 | -0.064, +0.026, -0.083 | [-0.127, +0.044] |
| Decision score − random | +0.035 | +0.071, +0.056, -0.021 | [-0.028, +0.099] |
| Splice − critic | +0.209 | +0.528, +0.199, -0.100 | [+0.076, +0.346] |

The source actor scored 90.31%. Every fit improved it, including random selection. The archived fixed-bank 25k adaptation reference reached 93.39% on this panel. Its starting point and optimizer history differ from these continuations. A no-new-data continuation from the exact 2,500-update checkpoint would isolate the benefit of new evidence. The splice arm retained roughly 4,627 trajectories, including 1,142 verified splices, versus 1,889 for critic acquisition. Critic training cost an average of 68,744 simulator steps, about a quarter of the full allowance. The fork learner discards its paid-for full peer and parent rollouts from actor supervision. That is a concrete source of inefficiency we can change.

To diagnose selection, I reconstructed the three reference peers per training reset from the archived actor and random seeds, restricted to the prefixes all three equal-acquisition arms used. The replay reproduced every logged random-choice index, and the same replay procedure reproduced the archived C3 training peers exactly. Only 32.6% of C2 prefixes had an ending missing among their three peers. Relative to random choice, the critic selected a different chunk 24.4% of the time and produced a different terminal class 3.5% of the time. For a uniformly chosen request, the realized marginal chance that the fourth rollout supplied an ending missing from the three peers averaged 6.30% for random, 6.90% for decision scoring and 6.68% for the critic. The critic helped collection a little on this measure in each seed. Very little extra signal reached the actor. Reusing the peers and testing candidate choices at more consequential times are separate interventions.

## 4. Critic-weighted cloning on an identical bank (C3)

| Loss | Native J₄ (%) | Clearance (%) | Right among clears (%) | Direction RMS (pp) | B at four (%) | C at four (%) |
|---|---|---|---|---|---|---|
| full | 92.79 | 99.87 | 54.46 | 7.52 | 92.14 | 93.45 |
| uniform | 92.39 | 99.77 | 56.23 | 8.73 | 91.27 | 93.52 |
| weighted | 92.35 | 99.77 | 56.46 | 8.93 | 91.10 | 93.60 |

| Paired change in native J₄ | Mean (pp) | Seed 0, 1, 2 (pp) | Layout 95% interval (pp) |
|---|---|---|---|
| Weighted auxiliary − uniform auxiliary | -0.043 | -0.008, -0.080, -0.042 | [-0.092, +0.006] |
| Uniform auxiliary − full BC | -0.402 | -1.049, -0.276, +0.120 | [-0.570, -0.239] |
| Weighted auxiliary − full BC | -0.445 | -1.057, -0.356, +0.078 | [-0.625, -0.267] |

Most of the loss came from adding branch-chunk imitation at all. Uniform auxiliary training already shifted the student toward right endings. The bank offered two learner chunks and one biased reference chunk at each history. Imitating every candidate adds that proposal distribution to the loss. Its causal contribution to the rightward shift needs a control using learner-only candidates.

The critic was cross-fitted in four folds grouped by reset. Each seed had 256 histories. Measured chunk utilities differed within only 31, 30 and 56 histories, with two independent recorded suffixes per candidate. The bounded weights had 99.5–99.6% of the effective sample size of uniform weights. Only 6–9% of histories had a weight range exceeding 0.1. On the saved executions, drawing chunks proportional to those weights increased estimated marginal request coverage by only 0.21 pp versus uniform. That number describes branch choices, not student J₄. A useful critic can coexist with an almost uniform training signal. A larger global loss coefficient would also amplify imitation at the uninformative histories.

## 5. Deficit-targeted starts (N6)

On #17 a training-only screen mixed uniform starts with starts estimated to lack the alternate ending. Both resulting actors and the controls were evaluated under the original uniform deployment distribution.

| Reset allocation | J₄ (%) | Clearance (%) | Direction RMS (pp) | Screening steps | Distinct starts queried | Verified splices | Accepted trajectories |
|---|---|---|---|---|---|---|---|
| targeted | 93.42 | 99.63 | 3.89 | 71,254 | 1,058 | 1,118 | 5,609 |
| uniform-screen | 93.34 | 99.47 | 4.21 | 71,254 | 1,048 | 1,105 | 5,543 |
| uniform-gross | 93.35 | 99.51 | 4.28 | 0 | 1,406 | 1,504 | 7,549 |

| Paired change in native J₄ | Mean (pp) | Seed 0, 1, 2 (pp) | Layout 95% interval (pp) |
|---|---|---|---|
| Targeted − equal-screen uniform | +0.080 | +0.000, +0.096, +0.144 | [+0.015, +0.147] |
| Targeted − full-budget uniform | +0.075 | -0.045, +0.104, +0.167 | [+0.008, +0.142] |
| Targeted − frozen incoming actor | +0.034 | -0.004, +0.239, -0.132 | [-0.056, +0.127] |

Targeting matched or slightly improved both controls despite spending about 27% of the allowance on screening. The estimated selection distributions were fairly diffuse, with effective pool sizes of 9,222–9,468 among 10,000 recipients. The frozen starting actor was already at 93.39% and the direction of change relative to it varied across seeds. This is evidence for somewhat better allocation within this collection scheme. It provides little evidence for paying for another collection round on this near-ceiling case.

## 6. DAgger corrections, teacher competence and the reversal

All four arms started from the same 256-update checkpoint per seed. Continued BC used the same balanced demonstration bank throughout. The early-stop and always-biased arms had identical parameters after the first round.

| Teacher schedule | 6,250 J₄ (%) | 12,500 | 18,750 | 25,000 | Final clearance (%) | Final right among clears (%) | Final direction RMS (pp) |
|---|---|---|---|---|---|---|---|
| continue | 92.73 | 92.85 | 93.19 | 93.40 | 99.56 | 53.42 | 3.89 |
| biased | 91.70 | 86.48 | 83.48 | 82.74 | 99.74 | 75.99 | 26.30 |
| early | 91.70 | 92.86 | 93.11 | 93.36 | 99.43 | 52.26 | 3.98 |
| balanced | 92.80 | 93.19 | 93.45 | 93.52 | 99.89 | 52.92 | 3.40 |

| Paired change in native J₄ | Mean (pp) | Seed 0, 1, 2 (pp) | Layout 95% interval (pp) |
|---|---|---|---|
| biased − continued BC at 25k | -10.651 | -12.456, -9.188, -10.309 | [-11.524, -9.787] |
| early − continued BC at 25k | -0.035 | -0.014, -0.162, +0.070 | [-0.185, +0.120] |
| balanced − continued BC at 25k | +0.124 | -0.035, +0.007, +0.400 | [+0.009, +0.243] |

The native teacher cleared on 99.83% of trials, went right on 93.43% of clears, and scored 61.88% J₄. The rebalanced teacher cleared on 99.93%, went right on 50.87%, and scored 93.75%. With continued biased corrections, the student ended at 99.74% clearance and 75.99% right among clears. Of its 11.01 pp shortfall from ideal, about 10.94 pp came from conditional imbalance. The earlier apparent advantage of early teacher labels depends on the comparator. Even at round one the biased arm was 1.03 pp below continued balanced BC. Removing its labels after that round allowed recovery. The balanced teacher finished 0.12 pp above continued BC on average, with one seed slightly below and one essentially tied. Always-on corrections used about 69.8k teacher queries, one round about 18.8k, continued BC zero.

The paper can use this as a controlled example of an imitation objective and a handoff objective coming apart. DAgger addresses imitation at states visited by the learner. Here the teacher can be excellent at clearance while expressing an undesirable terminal distribution. The implementation mixes teacher chunks with balanced full-trajectory supervision and uses an unconditioned stochastic actor. [Original DAgger paper](https://proceedings.mlr.press/v15/ross11a.html)

## What to run next

1. **Confirm the general splicing recipe (N5/N8).** Cross score-based, donor-diverse and uniform-prefix ordering with general start-descriptor weighting on #04, #17 and fragmented #11. The uniform-prefix/generic cell is still missing. Keep the archived weighting and splice-nearest comparisons, including the historical #04 checkpoint. Use independent acquisition banks and actor seeds, equal replay-step budgets, matched 25k/200k checkpoints and an untouched 512-start × 256-rollout evaluation. Track donor concentration, prefix times, distinct recipient coverage and clearance in weak layouts. Add a matched accepted-count control to distinguish bank size from evidence variety. This is the highest-priority native J₄ test.
2. **Use the frozen critic to choose when to intervene.** Draw the same four chunks at eligible candidate histories, estimate how much the best chunk improves on their mean for the requested ending, and intervene once within a fixed budget. Compare against random timing, a learned decision score, and the existing claw gate as a reference. Select thresholds on independent validation layouts, keep candidate-scoring cost explicit and score actual B/C deliveries. Include the source and best splice student. A history-only score and an independent realized-suffix check guard against mistaking score variation for control.
3. **Make critic-guided collection earn its cost (C2 follow-up).** First reconstruct the already-paid successful peers and parents and fit both random and critic-selected arms with and without that shared evidence. Add a no-new-data continuation from the identical source, the decision scorer, and equal-step verified splicing. If the timing pilot identifies controllable histories, compare uniform-time and high-opportunity branching under identical continuation policies. Measure incremental verified missing endings per 1,000 simulator steps *before* training, then native J₄ after fitting. Debit critic labels and report the already-trained-critic case separately. The actor always sees its original observation and start descriptor.
4. **Keep N6 and C3 conditional.** For N6 use a source selected on an independent validation panel for demonstrable local deficits, with the same gross-cost, screen-cost and zero-interaction controls. For C3, first show an out-of-fold critic reliably ranks candidate utility on genuinely informative histories using independent suffixes. Then compare a gated advantage loss, an identically gated uniform loss, and full BC, with learner-only versus reference-proposed chunks separated. A sweep of the present auxiliary coefficient has low priority.

Hold C4 until either C2 or C3 beats its matched actor control. Hold broad critic refresh (C5) until the frozen model loses ranking or delivery on a new student. C1 label-efficiency curves become attractive if intervention timing works and suffix labels dominate cost. C6 offline RL, N7 policy gradients and additional biased-teacher DAgger sweeps have lower priority than these comparisons. This round covers the claw only.
