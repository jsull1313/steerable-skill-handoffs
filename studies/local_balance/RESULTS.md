# Fine-tuning for 50/50 at every plunger start

Local CPU study on an Apple M2 Max on 6 December 2026. Research began at 02:40 Eastern. This report was regenerated at 05:41 Eastern, 3.01 hours after the start.

**The direction-conditioned policy achieved exactly 50/50 and 100% native success at all 960 grid starts in all 630 fits.** It used a median of 1 fit of the original network's last layer and 0 Adam updates. New uniform and inner-edge positions produced 0 incorrect commands in 2,580,480 actual branch executions. The full study compares 14 expert surfaces, three widths and five BC training budgets. With one historical teacher calibration shared across 210 source networks per seed, the low-data version used a median of 12 teacher-labeled episodes per new clone. It passed every grid in all three seeds. Median additional selection cost was 3,588 episodes. Details and the blind continuous tests appear below.

On the full 210-checkpoint factorial, same-start Lucas rarity PPO reduced RMS bias from 24.9 to 20.6 percentage points in 512 outer updates. Conditional entropy and Lucas gave similar pooled error at their matched 128-update budget. The expert demonstration surface accounted for most of the differences in starting bias. Longer behavioral cloning and wider networks made the later motor adaptation faster.

The earlier Adam-trained motor executed left and right successfully at all 960 grid starts in 630/630 fits. These are three independent adaptation and collection seeds for each of 210 source checkpoints. The median fit took 32 gradient updates, 375 training episodes or short simulator probes, and 3,716 additional episodes for selection and certification. The learned motor samples a direction once at reset and executes its own learned feedback actions. If both commands work at a start, its right probability there equals the reset coin probability. Enumerating both commands in this deterministic simulator therefore measures the cell probability exactly. A geometry-informed training teacher supplies the action labels. Its calibrated feedback law alone solved every grid start for all 210 sources. A separate self-imitation experiment below tests how much can be achieved from the clone’s own rollouts and native rewards.

The weights-only result preserves the benchmark's original side-masked, eight-step stochastic diffusion sampler. After terminal-reward calibration its late-purple checkpoint achieved RMS 0.0051 and 100% observed native success in 15,728,640 independent executions. The late purple-side-split clone is the most revealing case for both algorithms. Its pooled behavior already appeared almost perfectly balanced while its individual starts were fully polarized. Changing the reset coin from a constant 0.5 to a prescribed function of the starting position then let the directional motor realize 19 supplied target surfaces. The final section also tests which surfaces can be inferred from sparse demonstration labels.

[Paired direction maps](../../outputs/local_balance/report/paired-direction.png) · [Native success maps](../../outputs/local_balance/report/paired-success.png) · [Runnable policies and hashes](../../outputs/local_balance/selected/manifest.json) · [All 210 paired results](../../outputs/local_balance/report/factorial.csv) · [Costs for all 630 fits](../../outputs/local_balance/report/final-costs.csv)

## One checkpoint, three outcomes

The source was trained for 240,000 BC updates with width 128 on the purple-side-split expert. After 8,192 Lucas updates, 50.01% of successful placements were right overall. At every one of the 960 starts, all observed successful trials still went to a single side. A return to the same start was the unit of evaluation.

| Adaptation | Training budget | Grid result |
|---|---|---|
| Lucas rarity PPO | 8,192 outer updates, 983,040 episodes | RMS 0.500, 98.38% success, 0/960 starts with both sides observed at 128 trials each |
| Ordinary diffusion with two teacher continuations | 4,096 selected gradient updates | RMS 0.0120 (95% interval 0.0106–0.0133), 983,040 fresh episodes, 100.00% success |
| Direction-conditioned motor, final-layer fit | 1 last-layer fit, 263 training episodes/probes, 3,588 selection episodes | RMS 0 and 100% success at every grid start by enumeration of both commands |

The earlier Adam-fitted direction-conditioned checkpoint also received a public simulator check. It reproduced both successful directions at 256/256 archived off-grid positions and 4,096/4,096 additional continuous positions in the public simulator. There were also 4,096 ordinary random command draws per panel. The separate single-environment, single-network-row deployment test made 5,952 calls across the grid and a new continuous panel, with 0 command errors.

[Scalar branch and coin-draw checks](../../outputs/local_balance/verification/final-purple/receipt.json) · [Singleton deployment checks](../../outputs/local_balance/singleton/final-purple/receipt.json) · [Ordinary diffusion uncertainty](../../outputs/local_balance/deep/s995121-n1024/mixture/s984011-lr0.001-u8192-tie1-rb1-ce1-n32-b0.015-constant-0.5/purple-side-split-w128-u240000/selected/receipt.json)

## What the original expert, width, and BC budget changed

The primary error is the root mean square distance of each start’s successful right fraction from 0.5, weighted equally over the 960 starts. A value of 0.20 means a 20-percentage-point RMS bias. We report native success separately because a method can appear balanced simply by failing on difficult starts. A cell needs two observed successes for its corrected squared bias to be estimable. At baseline this excluded 100 of 201,600 checkpoint–start combinations, versus 1 after entropy at 128 and zero after either Lucas budget. The joint left/right/failure metric in the data includes those cells.

Each of 14 expert demonstration surfaces supplied one training history at each of three widths. We tested the five saved checkpoints within each of those 42 histories. Each row below averages the same number of starts per checkpoint. RMS is the square root of the mean corrected cell-level squared bias. The last column pools all three adaptation seeds.

| Source group | Checkpoints | Initial RMS | Lucas 128 | Entropy 128 | Lucas 512 | Median Adam motor updates |
|---|---|---|---|---|---|---|
| All 210 | 210 | 0.249 | 0.226 | 0.227 | 0.206 | 32 |
| Width 32 | 70 | 0.243 | 0.224 | 0.224 | 0.205 | 48 |
| Width 128 | 70 | 0.249 | 0.229 | 0.228 | 0.208 | 16 |
| Width 384 | 70 | 0.255 | 0.227 | 0.229 | 0.205 | 16 |
| BC 2,400 | 42 | 0.253 | 0.218 | 0.220 | 0.198 | 256 |
| BC 12,000 | 42 | 0.237 | 0.220 | 0.219 | 0.193 | 64 |
| BC 60,000 | 42 | 0.245 | 0.221 | 0.224 | 0.205 | 16 |
| BC 120,000 | 42 | 0.252 | 0.231 | 0.230 | 0.208 | 16 |
| BC 240,000 | 42 | 0.259 | 0.241 | 0.241 | 0.225 | 16 |

Across all checkpoints, native success was 98.41% initially, 99.17% after 128 Lucas updates, 99.14% after 128 entropy updates and 99.40% after 512 Lucas updates. The conventional PPO variants execute 120 training episodes per outer update and take four Adam steps. The 128-update factorial therefore uses 15,360 training episodes and 512 gradient steps per checkpoint. A 512-update run uses 61,440 training episodes and 2,048 gradient steps. Using the protocol’s 99% success and two-percentage-point RMS thresholds as a screen, the count was 1/210 at baseline, 7/210 after Lucas 128, 5/210 after entropy 128 and 10/210 after Lucas 512. A small measured RMS on a 16-draw-per-cell screen requires more trials to resolve. In the nine-source independent 128-draw test, neither same-start Lucas nor entropy at 1,536 updates met both thresholds on any source.

For this fixed factorial, the expert-surface main effect accounted for 84.0% of the between-checkpoint variation in initial corrected squared bias and 82.8% after 128 Lucas updates. Width and BC budget each explained under 1% as a main effect on those two responses. Their interactions and differences across source histories account for the remainder. For the first Adam adaptation seed the BC budget explained 53.4% and width 12.1% of variation in log-transformed updates to certification.

The expert distribution matters through the **learned starting surface**. A deterministic single-cell checkerboard in the demonstrations was largely smoothed out by cloning. The late purple-side-split clone retained its boundary. Both demonstration sets have the same aggregate left/right proportions.

| Expert surface | Initial RMS | Lucas 128 | Entropy 128 | Lucas 512 |
|---|---|---|---|---|
| purple-side-split | 0.500 | 0.499 | 0.500 | 0.500 |
| wavy-boundary | 0.407 | 0.369 | 0.373 | 0.316 |
| single-cell-checkerboard | 0.096 | 0.048 | 0.052 | 0.048 |
| balanced-shuffle | 0.069 | 0.066 | 0.057 | 0.051 |
| plunger-ramp | 0.240 | 0.197 | 0.198 | 0.144 |
| soft-quadrants | 0.104 | 0.081 | 0.089 | 0.072 |

[All 14 surfaces and 15 width–budget combinations](../../outputs/local_balance/report/factorial-imbalance.png) · [Factor summaries](../../outputs/local_balance/report/factor-summary.csv) · [Fixed-design variance decomposition](../../outputs/local_balance/report/factor-decomposition.csv)

## What each objective learned from on-policy rollouts

Let $p_R(s),p_L(s)$ be the joint probabilities of a native success on each side, $a=p_R+p_L$, and $q=p_R/a$. A globally 50/50 clone that always goes left on half the grid and right on the rest has zero within-start variance and an RMS bias of 0.5. At each start, conditional variance $q(1-q)$, conditional binary entropy and the balanced log objective all have their optimum at $q=1/2$ when both outcomes are feasible. They give different training signals. Maximizing conditional entropy also requires a separate incentive for native success.

* **Lucas rarity** uses seven independent references at a start, eight scored rollouts, and a smoothed inverse-count bonus for the successful side. The ideal joint objective is $\tfrac12\log p_R+\tfrac12\log p_L$. For seven references, the actual expected bonus for side $j$ is proportional to $[1-(1-p_j)^8]/p_j$. It stays finite for a very rare side. If every scored rollout at a start takes the same successful side, the within-start advantage is zero.
* **Conditional entropy** assigns successful side $j$ credit proportional to $(-\log q_j-H(q))/a$. **Conditional variance** uses $(1-2q)(1[j=R]-q)/a$. Both estimate the distribution with independent same-start references. The separate success multiplier targets 0.995.
* **Finite coverage** rewards finding a requested side at least once in eight rolls. Its ideal derivative is proportional to $8(1-p_j)^7$. **Cross-fit rarity** averages valid reference/scored splits and uses all 15 executions for gradient credit.

The pooled-reference control independently draws every reference rollout from the reset distribution. It uses the same 64 scored and 56 reference episodes per outer update as Lucas’s same-start run. Both use a within-start leave-one-out baseline on scored rollouts.

The nine prespecified checkpoints include the historically balanced and 90%-right controls. The following confirmation uses 128 fresh trials at every start. PPO rows use 1,536 outer updates and 184,320 training episodes. Both replay rows use 2,048 supervised updates with verified same-source trajectories.

| Method | Sources | Pooled within-start RMS | Native success |
|---|---|---|---|
| Original clone | 9 | 0.291 | 98.58% |
| Lucas rarity, same-start references | 9 | 0.214 | 99.15% |
| Lucas rarity, independent aggregate references | 9 | 0.254 | 99.39% |
| Conditional entropy | 9 | 0.220 | 99.44% |
| Cross-fit rarity | 9 | 0.205 | 99.62% |
| Conditional variance | 9 | 0.226 | 99.29% |
| Eight-rollout coverage | 9 | 0.242 | 99.41% |
| Balanced replay, ordinary diffusion | 9 | 0.119 | 99.29% |
| Balanced replay, persistent code and stochastic diffusion | 9 | 0.030 | 97.97% |

For the separate matched useful-variance PPO run, the nine 16-trial full-grid panels gave pooled RMS 0.227 and native success 99.32%. The larger independent panels above support the more precise method comparisons. Additional experiments followed a warm start from direction-masked replay with rarity PPO, historical count estimates, and an objective that increases the weight on highly biased cells.

[PPO learning curves](../../outputs/local_balance/report/ppo-learning-curves.png) · [Matched stochastic panels](../../outputs/local_balance/report/representative-confirmation.csv) · [Weights-only refinements and ablations](../../outputs/local_balance/report/native-ablations.csv) · [Original implemented rewards](rarity.py)

## Does the selection metric change which checkpoint we would keep?

For each of the 42 expert-surface and width combinations, we compared the same 20 candidates formed by five BC lengths crossed with the original clone, Lucas at 128 or 512 updates, and entropy at 128. We selected on 192 reflection-paired starts with 16 rollouts per candidate per start. Both rules used the same 98% success filter whenever any candidate met it. We independently reran the two selected policies and measured the 768 unseen starting positions at 64 trials per start. These are held-out positions for this post hoc model-selection comparison.

| Selection criterion | Training histories | Held-start RMS | Held-start success |
|---|---|---|---|
| Aggregate right fraction | 42 | 0.194 | 99.27% |
| Within-start squared bias | 42 | 0.162 | 99.53% |

The criteria selected different checkpoint weights in 37 of the 42 histories. For the width-128 plunger ramp, the checkpoint selected by pooled bias had held-start RMS 0.326. Selecting by within-start bias brought that to 0.116.

[Selected checkpoints and independent outcomes](../../outputs/local_balance/report/selection-metric.csv)

A second matched comparison used 512 outer updates and 128 fresh trials per grid start. Minimizing expected waiting time for an equally likely requested side corresponds to minimizing the average of the reciprocals of its two joint success probabilities. Its derivative weights hits in inverse proportion to the **square** of their estimated probability. The worst-side objective maximizes the smaller of the two joint side-success probabilities within each start. Both use the same seven smoothed or tie-split reference observations. All three still require a scored trajectory showing the missing outcome to give it direct credit.

| Reward at 512 updates | Sources | Pooled within-start RMS | Native success |
|---|---|---|---|
| Lucas rarity | 9 | 0.235 | 99.28% |
| Expected waiting time | 9 | 0.221 | 99.36% |
| Worst successful side within a start | 9 | 0.235 | 99.23% |

The four longer Lucas runs used 983,040 training rollouts per policy and were remeasured with 128 fresh trials at each start. The 90%-right and ramp controls show how much the original stochastic optimizer can achieve when it can already sample both sides. The purple split exposes the limit of the same feedback signal.

| Checkpoint | Initial right | Final right | Initial RMS | Final RMS | Starts showing both / 960 | Final success |
|---|---|---|---|---|---|---|
| purple-side-split-w128-u240000 | 50.0% | 50.0% | 0.500 | 0.500 | 0 | 98.38% |
| wavy-boundary-w384-u240000 | 48.6% | 50.3% | 0.474 | 0.218 | 898 | 99.60% |
| plunger-ramp-w128-u60000 | 51.6% | 47.8% | 0.209 | 0.051 | 960 | 99.73% |
| right90-n50-u60000 | 95.5% | 59.3% | 0.456 | 0.097 | 960 | 99.65% |

## What the probabilities mean for repeated attempts

Suppose the operator requests left or right with equal probability, and every failed motor attempt consumes a trial. We estimated the chance of finding the requested side in eight independent executions from the same start, along with the expected number of attempts when stopping at the first hit or at trial 16. For the stochastic motor we averaged over subsets of 128 fresh trials, an unbiased estimate for independent draws. For the learned two-direction motor we used the two executed branch outcomes and the prescribed reset coin.

| Policy | Normalized within-start variance | Requested side appears in 8 | Mean attempts, capped at 16 |
|---|---|---|---|
| Purple clone | 0.000 | 50.00% | 8.52 |
| Purple, Lucas 8,192 | 0.000 | 50.00% | 8.51 |
| 90%-right clone | 0.169 | 64.81% | 6.41 |
| 90%-right, Lucas 8,192 | 0.962 | 99.13% | 2.09 |
| Purple, fitted directional motor | 1.000 | 99.61% | 2.00 |

A separate support diagnostic increased diffusion noise on 96 development starts. At six times native noise, the purple clone showed both sides on 0/96 starts in 32 tries each and succeeded 50.5% of the time. We also ran rarity PPO at higher temperature for 256 updates, annealed the noise to its native value by update 1,024, and continued to 1,536. The likelihood ratio and prior penalty used the actual training variance. All confirmation below uses the ordinary inference noise.

| Source | Standard rarity RMS / success | Start at 2× | Start at 4× |
|---|---|---|---|
| purple-side-split-w128-u240000 | 0.500 / 98.5% | 0.500 / 98.6% | 0.500 / 98.9% |
| wavy-boundary-w384-u240000 | 0.355 / 99.5% | 0.221 / 99.8% | 0.227 / 99.5% |
| plunger-ramp-w128-u60000 | 0.082 / 99.4% | 0.107 / 99.9% | — |
| right90-n50-u60000 | 0.062 / 99.9% | 0.050 / 99.8% | — |

[Operational outcomes by checkpoint](../../outputs/local_balance/report/operational-outcomes.csv)

## How the controller improved

| Step | What the final algorithm does |
|---|---|
| 1 | Collect two native trajectories at each of 16 grid starts. Use successful endpoints to bracket candidate drop distances. Estimate the horizontal action gain with short native probes. Select a successful placement distance at inner-edge calibration starts. |
| 2 | Train the **original source network weights** on the feedback actions of that calibrated teacher at states the student actually visits. The teacher observes the cup, red center, attachment bit and target. Sample continuous starts alongside grid starts and revisit failed development starts. |
| 3 | Reflect left commands into a common rightward frame. In this task the student suppresses the purple horizontal coordinate, fixed reset descriptor and elapsed time. Recompute the first learned action after each physics step. At deployment all control actions come from the trained neural network. |
| 4 | Check both commands at all 960 grid starts and at a 770-start continuous development panel. Stop at the first measured candidate that passes both. Run the final independent confirmation on new positions. |

A wrong saturated suction output caused a width-32 student to carry red to the correct position and hold it there until timeout. With action $a=\tanh z$ and teacher target $u$, squared error has gradient $2(a-u)(1-a^2)$. Logistic cross-entropy with target $(1+u)/2$ and logit $2z$ has gradient $a-u$. Both target the same conditional mean action. Adding 0.15 times the logistic loss to squared error preserves a learning signal at saturation. Ten pilot checkpoints selected a learning rate of 0.003 and an eight-start base collection group before the three-seed run.

| Intervention in development order | Sources with all 960 command pairs correct | Median first grid pass among passing sources |
|---|---|---|
| Verified self-replay, persistent code | 158/210 | 512 |
| 32 native trials, reflection, no geometry teacher | 167/210 | 32 |
| Calibrated teacher, four learned actions per decision | 209/210 | 128 |
| Calibrated teacher, one action per decision, grid selection | 210/210 | 32 |
| Continuous training and pure squared action loss | 209/210 | 32 |
| Continuous training and pure logistic action loss | 210/210 | 96 |
| Final mixed loss and inner-edge validation | 210/210 | 32 |

With collection, regularization, learning rate, and one-action decoding held fixed, pure squared loss passed 209/210 grids and pure logistic loss passed 210/210. The median first passes were 32 and 96 updates respectively. The final recipe also changes the learning rate, collection-group size, and validation panel. Its speed reflects the combination.

The early four-action controller passed on-grid for 209/210 sources. Only 113/210 passed every pair on the original 1,024-position uniform holdout. A failed pickup near the center exposed oscillation inside the four-action chunk. Replanning after one action and adding continuous development starts improved transfer.

A supervised teacher action at every student step supplies more information than a terminal PPO reward. The teacher is a substantial task-specific prior. Its stand-alone calibrated feedback law solved all 960 grid pairs on 210/210 sources. The source weights with the new decoder and masking, before gradient training, did so on 3/210. The neural result measures how quickly a cloned motor can acquire this calibrated behavior. The 32-trial self-only row uses neither the waypoint supervisor nor expert actions. It is the comparison to use for a weaker supervision assumption.

[Convergence by update budget](../../outputs/local_balance/report/convergence.png) · [Teacher and decoder controls](control_ablation.py) · [Training and selection protocol](PROTOCOL.md)

## Faster convergence by fitting the last layer

The cloned actor already contains hidden features for reaching, grasping, carrying and releasing. At one training round we keep those features fixed and fit two outputs, horizontal motion and suction, to the calibrated teacher's actions. We first regress clipped inverse-tanh targets on standardized hidden features, with a quadratic penalty toward the clone's original weights. Two damped Newton steps per action then minimize the convex bounded-action logistic loss on those features. One readout fit consists of one two-output ridge solve and four scalar-output Newton solves. A minibatch Adam step and a readout fit have different costs.

Of 630 fitted policies, 630 passed all 960 grid and 770 development starts in both directions. 630 retained every original parameter outside the two fitted output rows and biases, verified by exact tensor comparison. The median was 1 readout fit with 48 teacher-labeled student/teacher-mixture episodes. Across the entire initialization and adaptation the median was 288 training episodes or probes, plus 3,588 selection episodes. The original Adam recipe used medians of 32 gradient updates and 375 training episodes or probes. The largest readout count was 3.

| Seed | Fits | Median readout fits | Needed Adam | Median training queries | Median selection queries | Wrong uniform branches | Wrong inner-edge branches |
|---|---|---|---|---|---|---|---|
| 1 | 210 | 1 | 0 | 288 | 3588 | 0 | 0 |
| 2 | 210 | 1 | 0 | 287 | 3588 | 0 | 0 |
| 3 | 210 | 1 | 0 | 288 | 3588 | 0 | 0 |

| Source group | Fits | Median readout fits | One fit or fewer | Median student episodes | Median original Adam updates |
|---|---|---|---|---|---|
| Early BC (2.4k) | 126 | 2 | 58 | 96 | 256 |
| Late BC (240k) | 126 | 1 | 126 | 48 | 16 |
| Width 32 | 210 | 1 | 162 | 48 | 48 |
| Width 384 | 210 | 1 | 209 | 48 | 16 |

The faster recipe received fresh positional tests at seed 998311. Four representative checkpoints from each of the Adam and readout methods also received a dense scan of 16,384 interleaved plunger positions at each of the four purple-band boundaries. Across 1,048,576 executed branches this scan found 0 start pairs with a failed or wrong command. These are finite samples of a continuous domain.

[Interaction-cost curves](../../outputs/local_balance/report/simulator-cost.png) · [Readout costs and independent tests](../../outputs/local_balance/report/readout-costs-and-validation.csv) · [Readout implementation](readout.py)

We also reused one calibration from the historical balanced control, which is outside the 210-checkpoint factorial. This cost 240 native collection, reconstruction, gain-probe and distance-search interactions once. The following counts charge every additional student's training episodes separately. Certification remains additional. Each variant received fresh uniform and inner-edge tests.

| Base group size | Median student episodes | Student episodes for all 210 | Fits needing Adam | Exact grids / 210 | Wrong held-out start pairs |
|---|---|---|---|---|---|
| 1 | 6 | 1470 | 1 | 210 | 0 |
| 2 | 12 | 2724 | 0 | 210 | 0 |
| 4 | 24 | 5568 | 0 | 210 | 0 |
| 8 | 48 | 10970 | 0 | 210 | 0 |

The two-start base group was the smallest group to pass the full first sweep without an Adam fallback. We repeated it across the three joint training and collection seeds, calibrating the historical donor separately once per seed. Independent confirmation used 2,048 uniform and 2,048 inner-edge positions per trained policy, each tested in both directions.

| Seed | One-time donor cost | Median student episodes | All student episodes | Median selection episodes | Fits needing Adam | Exact grids / 210 | Wrong held pairs |
|---|---|---|---|---|---|---|---|
| 1 | 240 | 12 | 2724 | 3588 | 0 | 210 | 0 |
| 2 | 240 | 12 | 2900 | 3588 | 0 | 210 | 0 |
| 3 | 216 | 12 | 2832 | 3588 | 0 | 210 | 0 |

A second confirmation sampled different positions for every shared-calibration student after its weights were frozen. Across 10,321,920 branch executions, 0 uniform pairs and 0 inner-edge pairs had a direction or placement error.

[All shared-calibration fits](../../outputs/local_balance/report/shared-readout-three-seeds.csv) · [Per-policy independent positions](../../outputs/local_balance/report/independent-positions-shared.csv)

The original features mattered. With fresh random weights of the same widths, the same geometry teacher, source-specific calibration and a budget up to 4,096 fitting milestones, 92/210 selected policies passed the grid. The trained source features allowed all 630 source-specific readouts to reach the grid objective with their hidden layers frozen. Random initialization used the same seed within each width, so this control does not give 210 independent random networks.

For replication, four example fits started from empty output directories, including the ordinary sampler. All learned tensors matched the references in 4/4 cases. The serialized container can have a different file hash after a fresh save.

The further test with unique positions for each trained readout executed **10,321,920 branches**. It found 0 incorrect uniform start pairs and 0 incorrect inner-edge pairs, using 4,096 scenes per policy per panel. These positions were drawn after freezing all 630 weights. A failure here means either requested direction goes wrong at a sampled position. For each continuous test distribution the mean failure probability over the 630 fixed policies is bounded above by 1.43 per million at simultaneous 95% confidence across the two distributions. With zero errors and equal trials per policy, the probability of that observation is at most the average success probability raised to the total number of independent positions. Bonferroni bounds for every individual policy and panel give a looser simultaneous upper bound of 0.247% per position. These bounds apply to the specified sampling distributions.

A second test placed 8,192 interleaved plunger coordinates along each of the two inner boundaries, where earlier models made most of their errors. Across 630 policies and 20,643,840 further executed branches, 0 start pairs had either direction wrong. [Unique-position results](../../outputs/local_balance/report/independent-positions.csv)

## A second route using only the clone's actions and native rewards

Starting from 32 rollouts at 16 positions, horizon-wide direction conditioning and horizontal reflection gave 167/210 perfect grid motors directly. For each remaining model we fitted two linear probes to the existing hidden units using its own observed attachment and transport progress. We perturbed the existing output layer along those probe directions, ranked candidates by actual terminal reward on difficult and previously successful starts, and retained improvements after a full-grid check. The accepted perturbations fold into the network weights. There is no additional action controller at deployment.

Terminal-reward search recovered 42 more source checkpoints. The final 1 required a larger 256-episode source collection. The adaptive procedure reached **210/210 perfect grids** with no waypoint teacher or new expert demonstrations. Among cases entering the second stage, median total simulator interactions including search and selection were 26,856. At 1,024 independently sampled continuous positions, 189/210 policies passed every command. On the 1,024 inner-edge positions, 172/210 passed every command. 

We then allowed self-only reward search to inspect a 770-position continuous development set while retaining every exact grid command. With both versions rerun on identical fresh panels, the count of policies passing every uniform start rose from 186 to **210/210**, and the inner-edge count rose from 172 to **208/210**. Across the repaired policies the difficult panel had 2 incorrect commands out of 430,080 executed. The median additional search and validation cost was 1,540 episodes. The geometry-informed method retains the strongest three-seed validation.

Repeating the full adaptive procedure on all three seed pairs gave 630/630 exact grids. We then added 4,097 interleaved plunger positions at each inner purple edge and 1,024 further random positions to the earlier development panel. This dense terminal-reward search retained 630/630 exact grids. On a new **matched** 4,096-position panel per policy, uniform-position misses changed from 37 to 1, and inner-edge misses from 52 to 4, out of 2,580,480 start pairs per panel. The dense checks cost a median of 19,976 extra episodes. The 4,096 positions in each panel were shared across policies.

[All three self-only seeds](../../outputs/local_balance/report/self-only-three-seeds.csv) · [Self-only per-source results](../../outputs/local_balance/report/self-only.csv) · [Paired reward-only continuous repair](../../outputs/local_balance/report/self-robust.csv) · [Adaptive procedure](self_pipeline.py) · [Terminal-reward search](reward_search.py)

## Independent validation and cost for the earlier Adam motor

| Adaptation seed | Sources | Median updates | Median training episodes/probes | Median selection episodes | Wrong uniform branches | Wrong inner-edge branches |
|---|---|---|---|---|---|---|
| 1 | 210 | 32 | 353 | 3,716 | 0 | 0 |
| 2 | 210 | 32 | 371 | 3,716 | 0 | 0 |
| 3 | 210 | 32 | 384 | 3,716 | 0 | 0 |

Each held-out panel has 1,024 scenes and two executed commands per scene. Across all 630 fits this gives 2,580,480 held-out branch executions. The public scalar-environment subset produced 0 disagreements with the packed simulator. Each fitted motor sees the same held-out scene panel, which enables paired comparisons. The latent command and deterministic motor identify the outcome probability exactly at each enumerated start. Performance elsewhere on the continuum remains an empirical generalization result.

Across the 630 fits, the median training cost was 22,768 environment steps and the median selection cost was 120,118 additional environment steps. Median elapsed fit time including acquisition and selection was 2.01 seconds under the concurrent local workload. At the 90th percentile the fit required 512 gradient updates. The largest budget used was 1,024. 9 fits passed before a gradient update after changing the decoder and frame. We charge collection, reconstruction of successful trajectories, one-step gain probes, teacher calibration and student training separately. Certification dominates the interaction count for many fast fits. Update counts identify the first passing measured milestone; convergence can occur between measurements.

Across the readout fits, 58 of 126 early (2,400-step) source checkpoints passed with at most one readout fit. All 126 late (240,000-step) sources did so. Across widths, the corresponding counts were 162/210 for width 32 and 209/210 for width 384.

This is one deterministic toy manipulation environment with a binary success outcome, left/right symmetry, known action semantics and reset access. All original fits share one demonstration design per expert and width, and their five BC budgets are checkpoints along the same history. The three adaptation seeds vary both collection and optimization. They do not provide independent BC retrainings.

[Per-source costs](../../outputs/local_balance/report/final-costs.csv) · [Per-source continuous results](../../outputs/local_balance/report/continuous-confirmation.csv) · [Checksums and completeness audit](../../outputs/local_balance/report/audit.json)

## Preserving the ordinary diffusion interface

The weights-only alternative labels **both possible four-action continuations at the same visited state**. Before commitment, they are equally likely. Once the red box moves beyond a short displacement threshold, the teacher continues toward its realized side. During training the student sees a forward-noised action chunk. For two teacher chunks, their known Gaussian forward-noise likelihoods give their posterior weights. Regressing to that posterior mean removes the extra randomness from sampling one target label. Mirrored hidden-unit pairs enforce horizontal reflection symmetry at the original network width. At deployment the saved policy uses the original eight stochastic reverse steps, the same observation and the original action-chunk interface.

Reflection by itself only relates two mirrored starts. A purple-side-split policy can satisfy that symmetry and still be deterministic at each start. Training on both continuations at a common state supplies the within-start choice.

The selected late-purple ordinary checkpoint achieved 0.0120 RMS at 100.00% native success in the high-precision test. Its interval concerns the **mean squared per-start error** over the fixed grid. Individual starts still have finite-rollout uncertainty. The full-factorial 1,024-update screen and larger continuation runs are in the ablation table.

[Higher-precision stochastic results](../../outputs/local_balance/report/high-precision.csv) · [Posterior-target implementation](mixture_motor.py) · [Public ordinary sampler checks](../../outputs/local_balance/ordinary_public/s995131/receipt.json)

A common-random-number confirmation at the 60,000-BC-update checkpoint compared every expert surface and width. Each of the 42 sources received 64 new rollouts per start per method.

| Method | Sources | Pooled within-start RMS | Native success |
|---|---|---|---|
| Original clone | 42 | 0.245 | 98.82% |
| Lucas, 512 outer updates | 42 | 0.204 | 99.41% |
| Conditional entropy, 512 outer updates | 42 | 0.203 | 99.37% |
| Ordinary teacher-continuation diffusion, 1,024 gradient updates | 42 | 0.041 | 99.96% |

[Matched 60k-BC confirmation](../../outputs/local_balance/report/matched-60k.csv)

The full 210-checkpoint ordinary-sampler screen at exactly 1,024 gradient updates gave pooled per-start RMS 0.040 and 99.20% native success. A separate ordinary student learned two continuations from its own clone's self-imitation motor. Across the 9 representative sources, development-selected checkpoints gave pooled RMS 0.073 and 99.89% success. It used the environment's attachment and displacement signals, reflection and the clone's own trajectories, with no waypoint action labels.

We tested whether the training mixture should infer its persistent direction from the current state. In a mixture of closed-loop skills, the correct action mixture at a visited state weights each skill by its share of visits to that state. When the state represents the relevant dynamics and the probabilities and skills are exact, this preserves the mixture’s average state-action occupancy and terminal outcome law. We trained a small reflection-symmetric classifier on 192 teacher trajectories and checked it on 64 more. On these 9 sources the learned-posterior variant achieved pooled RMS 0.075 and 99.80% success. This refinement did not improve the overall nine-source result.

### Refining the residual bias of the ordinary sampler

The original purple checkpoint was retested with 3,932,160 rollouts, yielding RMS 0.0121. Most remaining bias was concentrated at the two plunger coordinates closest to the center. We searched three scalar changes that preserve horizontal reflection and fold into existing weights. They rescale the cup-to-red offset, shift suction logits, and rescale horizontal action logits. A 45-candidate screen and 8-candidate confirmation used 1,041,600 native reward episodes. The selected values were [1.0, -0.2, 1.1]. A first independent 1,966,080-rollout check gave RMS 0.0056.

A further **15,728,640 fresh rollouts**, 16,384 per start, gave RMS **0.0051** with a fixed-grid approximate 95% interval of 0.0048–0.0054 and 100.0000% observed native success. Simultaneous exact binomial bounds across both tails of all 960 starts put every conditional right probability within **3.81 percentage points** of 50% at 95% familywise confidence. Independent samples of 32,768 trials on each of the original scan's 32 most biased cells reduced their observed maximum absolute error from 5.46 to 1.85 percentage points. The selected cells can differ from the true worst cells.

We also took 2,048 independent diffusion draws at each of 512 new uniform positions and 512 new inner-edge positions. We held the scenes and random noise fixed across the two policies, giving 4,194,304 actual episodes. Each interval below reflects rollout uncertainty conditional on those sampled positions.

| Purple weights | Uniform RMS (95% interval) | Uniform success | Inner-edge RMS (95% interval) | Inner-edge success |
|---|---|---|---|---|
| Before | 0.0140 (0.0128–0.0150) | 100.000% | 0.0154 (0.0143–0.0165) | 100.000% |
| After | 0.0065 (0.0048–0.0079) | 100.000% | 0.0070 (0.0053–0.0083) | 100.000% |

[Paired continuous native results](../../outputs/local_balance/native_continuous/s2001000037-n2048/receipt.json)

Transferring the purple policy's frozen calibration to four other source policies gave the following paired result from 256 trials per cell. The geometry and objective were identical for every source.

| Other source | Original RMS / success | Transferred settings RMS / success |
|---|---|---|
| diagonal-gradient-w32-u2400 | 0.026 / 99.72% | 0.031 / 99.67% |
| plunger-ramp-w128-u60000 | 0.007 / 100.00% | 0.008 / 100.00% |
| right90-n50-u60000 | 0.014 / 100.00% | 0.002 / 100.00% |
| wavy-boundary-w384-u240000 | 0.004 / 100.00% | 0.007 / 100.00% |

A broader per-source adaptation used the 1,024-update ordinary checkpoints for every 60k-BC source. Each source tested nine frozen candidate adjustments, reevaluated up to four finalists on new positions and noise, then received independent paired confirmation of both the starting and selected policies at 128 trials per grid cell. Selection minimized signed per-start squared bias plus twice the native failure rate.

| Per-source calibration | Policies | Pooled per-start RMS | Native success |
|---|---|---|---|
| Before | 42 | 0.0409 | 99.962% |
| After | 42 | 0.0280 | 99.972% |

[42-policy native calibration](../../outputs/local_balance/report/native-portfolio.csv) · [Expanded native direction maps](../../outputs/local_balance/report/native-bias.png) · [Native calibration transfer](../../outputs/local_balance/report/native-calibration-transfer.csv) · [Exhaustive stochastic benchmark](../../outputs/local_balance/exhaustive_native/s2000000011-n16384/receipt.json)

## Arbitrary desired surfaces

Let $t(s)$ be the requested probability of right. Draw the persistent command right with probability $t(s)$. If each branch succeeds and obeys its command, the realized right probability is $t(s)$. More generally its joint right mass is $(1-t)P(R\mid L,s)+tP(R\mid R,s)$, and its conditional right fraction divides that mass by the corresponding mixture success rate. This identity is why both branches and failures are checked.

We tested the Adam-fitted motor and repeated the protocol on the faster exported readout. The readout faced all 14 original expert surfaces, constant right probabilities 0.1, 0.9 and 0.99, an asymmetric continuous wave, and a continuous ramp. Three surfaces also received a continuous-position test. Across 2,727,936 ordinary executions the number of command mismatches was 0. The exact per-start target error was 0.0000. The sampled maps fluctuate at the expected binomial scale. The shared-calibration purple motor repeated the same test with fresh noise and off-grid positions. It had 0 command mismatches in 2,727,936 executions. [Shared-calibration target tests](../../outputs/local_balance/targets/s2004000011/receipt.json)

In the first motor run, we also learned the gate from target examples. A six-coefficient model trained on 192 grid cells with 64 target labels per cell had held-cell RMS 0.006 on the asymmetric wave and 0.010 on the ramp. On balanced shuffle its held-cell RMS was 0.509. A table trained on labels at **every** cell recovered the deterministic checkerboard at RMS 0.000 with four labels per cell. On independently random soft probabilities, 256 labels per cell gave RMS 0.027. An arbitrary unseen cell needs either its requested probability or a generalization assumption.

For Lucas's ideal weighted log objective, $\sum_j t_j \log p_j = \log a - H(t) - D_{KL}(t\|q)$. A prescribed target therefore has a direct distribution-matching interpretation while keeping a separate reward for native success. Plain outcome entropy attains its maximum at uniformity. With unequal request frequencies and fixed native success, minimizing expected waiting time $w_R/q+w_L/(1-q)$ yields $q=\sqrt{w_R}/(\sqrt{w_R}+\sqrt{w_L})$. If 90% of requests are right, the waiting-time optimum is 75% right. The distinction matters when translating a desired heatmap into a training objective.

The ordinary side-masked target-learning comparison reweights verified successful trajectories by desired cell and side before diffusion imitation. The ideal trajectory reweighting factor is $t(y\mid s)/p_0(y\mid s)$ wherever the source has support. It keeps the source's successful motion distribution within each outcome. Explicit exploration or interventions are needed when the source supplies no example of a requested side.

[Target maps](../../outputs/local_balance/report/arbitrary-targets.png) · [Known targets on the exported readout](../../outputs/local_balance/targets/s998321/receipt.json) · [Fitted target receipts](../../outputs/local_balance/targets/s993073/receipt.json) · [Tabular target estimates](../../outputs/local_balance/table_target/s993083/receipt.json)

Native side-masked replay imitation achieved the following target RMS on 128 independent executions per grid start. Selection used development starts and up to 8,192 gradient updates.

| Requested surface | From purple-side split | From plunger ramp |
|---|---|---|
| constant-0.1 | 0.059 | 0.039 |
| constant-0.5 | 0.065 | 0.057 |
| constant-0.9 | 0.074 | 0.045 |
| plunger-ramp | 0.080 | 0.043 |
| asymmetric-wave | 0.187 | 0.176 |
| single-cell-checkerboard | 0.500 | 0.505 |

When a learned branch is imperfect, a calibrated mixture can still improve target tracking. We estimated the left, right and failure probabilities of each branch using 64 executions per command per start. A two-branch model can reach outcome vectors on the line segment between these two probability triples. Projecting the desired triple onto the segment gives the least-squared joint-error gate. For the partially trained purple motor at update 128, with a requested 90% right, held-out joint RMS changed from 0.371 with the raw gate to 0.342 with the fitted projection. Some requested outcome vectors lie outside that attainable segment.

Maximum conditional entropy selects a uniform binary outcome. For a prescribed surface, minimizing conditional divergence to that surface retains the target-matching interpretation. A uniform outcome, a deterministic checkerboard, and a smooth 90%-right surface can all be valid specifications of this second task.

[Imperfect-branch gate calibration](../../outputs/local_balance/gate_calibration/s995401-n64-test64/purple-side-split-w128-u240000/u128/receipt.json)

### Learning an unknown requested surface from demonstrations

We read the actual episode-side labels and checkpoint-training view indices from the archived demonstration pool. The 14 view counts reproduced the design surfaces exactly. We withheld 768 starts, independently subsampled one, four or 16 of each observed start's 50 demonstrations without replacement, and gave the estimator only the observed left/right counts. Two additional targets, a smooth asymmetric wave and independent random cell probabilities, used synthetic binary labels.

The estimator uses cross-validation across observed positions to choose a constant, smooth logistic surface, rectangular partition, or periodic tile pattern. It falls back to a constant if the cross-validated improvement is small relative to its variation across positions, and learns a separate shrinkage weight for the observed local counts. This supplies a useful prior for periodic demonstrations while allowing an arbitrary table when examples cover the grid. The table below averages three fresh demonstration subsamples after adding the conservative selection rule.

| Target | Smooth only, unseen RMS | Adaptive, unseen RMS | Adaptive, all cells observed RMS |
|---|---|---|---|
| plunger-ramp | 0.018 | 0.0260 | 0.0074 |
| single-cell-checkerboard | 0.506 | 0.0001 | 0.0000 |
| broad-checkerboard | 0.511 | 0.0001 | 0.0000 |
| wavy-boundary | 0.317 | 0.2055 | 0.0000 |
| balanced-shuffle | 0.515 | 0.5021 | 0.0000 |
| asymmetric-wave | 0.019 | 0.0196 | 0.0069 |
| independent-soft | 0.273 | 0.2710 | 0.0987 |

The periodic rule learned both checkerboards from 192 starts. The shuffled assignments illustrate the cost of unobserved arbitrary cells. Across six target families and two coverage levels we executed 737,280 fresh rollouts with a gate estimated from labels and observed 0 discrepancies between sampled commands and native placements. The motor can therefore execute the fitted gate exactly on the checked grid even when the inferred gate differs from the desired probabilities.

[Learned target maps](../../outputs/local_balance/report/learned-targets.png) · [Expert-label experiments](../../outputs/local_balance/report/targets-from-expert-labels-conservative.csv) · [Fit a gate from your counts](fit_surface.py) · [Example deployable checkerboard gate](../../outputs/local_balance/archive_gates/s998801-conservative/single-cell-checkerboard/cells192-labels16-s998801/gate.npz)

## Run locally

For a compact entry point, the [shared-calibration controller](../../outputs/local_balance/selected/shared-readout-motor.pt), [dense self-imitation controller](../../outputs/local_balance/selected/self-dense-motor.pt) and [ordinary calibrated diffusion actor](../../outputs/local_balance/selected/ordinary-calibrated.pt) are all loadable exports of the late purple source. The public one-scene deployment API tested both commands and an asymmetric random command at each of the 960 grid and 2,048 fresh continuous starts. The shared-calibration motor gave 0 incorrect placements in 9,024 calls and the dense self-imitation motor gave 0 in 9,024. [Shared motor deployment checks](../../outputs/local_balance/singleton/shared-readout-motor/receipt.json) · [Self-imitation deployment checks](../../outputs/local_balance/singleton/self-dense-motor/receipt.json)

Run these commands from the plunger-behavior-cloning checkout. The fit command prints the trained checkpoint, its SHA-256 and the achieved certificate. Existing matching receipts are reused.

```sh
.venv/bin/python studies/local_balance/fit_policy.py purple-side-split-w128-u240000 --method readout
.venv/bin/python studies/local_balance/policy.py outputs/local_balance/selected/readout-balanced-motor.pt --purple 0.32 --plunger -0.93 --right-probability 0.5 --seed 123
.venv/bin/python studies/local_balance/policy.py outputs/local_balance/selected/readout-balanced-motor.pt --target plunger-ramp --seed 123
```

The default `--method readout` retains the source features. Use `--method shared-readout` to reuse the historical balanced control’s calibration. Add `--shared-base 2` for the replicated smaller training groups. Use `--method self-only` for adaptive self-imitation and terminal-reward search, `--method self-robust` to include continuous-position reward search, `--method ordinary` for the ordinary diffusion interface with the geometric teacher, or `--method ordinary-self` for the ordinary sampler supervised by its own learned conditional motor. A caller can pass any reset probability to `PreparedMotor.run`. Use `--method self-dense` for the highest-budget reward-only continuous check. The CLI accepts `--target-grid` with a 30 × 32 NumPy array ordered by purple position, then plunger position. Use `ordinary-calibrated.pt` with the existing benchmark loader for the refined weights-only alternative. To calibrate another native checkpoint, run `native_calibrate.py --checkpoint PATH`. For a target inferred from sparse binary demonstrations, run `fit_surface.py counts.npz gate.npz --conservative` with arrays `right` and `total`, then pass `gate.npz` to `--target-grid`. The estimator of per-start squared error subtracts $\hat q(1-\hat q)/(g-1)$ from each squared error for a cell with $g\ge2$ successes. Signed corrected MSE is retained in the data, and square roots use a zero lower bound. The joint left/right/failure metric includes every cell. The exact command enumeration needs no binomial correction.

[Protocol](PROTOCOL.md) · [Experiment log](JOURNAL.md) · [Estimator and native evaluator](core.py) · [Export manifest](../../outputs/local_balance/selected/manifest.json)
