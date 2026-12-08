# Paired actor replication and end-to-end steering

All 86 OSCAR jobs completed successfully. The donor-diverse recipe improved mean native four-rollout availability on both expert distributions. The difference was small and varied by training bank on the B specialist. The largest practical gain came from the externally steered execution of a frozen actor. A full-budget critic choosing the intervention time raised actual delivery by 15.07–20.61 percentage points over the strongest control at comparable sampling cost.

![Paired native J4 changes and downstream delivery for three timing rules](paired-results.png)

Each dot on the left is a matched pair of actor fits. Bank colors distinguish the three shared recipient draws within each expert case. The right panel averages B and C equally. Percentages beside the actors indicate the critic's training-data budget. The pickup and sampled-time controls received enough candidates to match adaptive timing's mean total motor draws on validation.

## Did the new training recipe beat splice-adaptive?

| Expert demonstrations | Original splice-adaptive J₄ | Donor-diverse J₄ | Difference in pp [95% layout interval] | Positive pairs | Clearance, original → diverse |
|---|---:|---:|---:|---:|---:|
| #04 B specialist, 1M | 93.181% | 93.244% | +0.063 [+0.039, +0.087] | 7/9 | 99.780% → 99.862% |
| #17 99%-right, 10k | 93.324% | 93.555% | +0.231 [+0.200, +0.264] | 8/9 | 99.389% → 99.767% |

Both recipes used the same 2,048 candidate recipient draws per bank, replay-step allowance, learned decision focus, width-128 actor, training seeds and 200,000 updates with EMA. The original used score-ordered splices and the original layout-specific weights. The candidate used donor-diverse ordering and generic start-state weights. Each pair used identical layouts and noise. I recomputed J₄ from the raw left/right/failure counts on 512 new layouts × 256 executions per fit, using the probability of at least one hit among four distinct recorded rollouts. The table averages the three banks and three crossed actor seeds equally. Intervals resample entire layouts and condition on these fits. The banks and candidate fits had also been used in the previous method-selection round. New baseline fits and fresh test layouts strengthen the comparison, while performance on additional acquisition banks remains open. [Replication summary](replication-summary.json)

- **#04.** The earlier +0.271 pp against one archived checkpoint shrinks to +0.063 pp. Changes averaged −0.018, +0.083 and +0.124 pp across the three banks. The candidate improves B availability from 90.43% to 90.69% while C moves from 95.93% to 95.80%. Its overall right share among successful runs is 50.02%, yet its conditional right probability still deviates from 50% by an average of 5.58 pp RMS across fits, down from 5.82. The exact native J₄ ceiling is 93.75%.
- **#17.** The earlier +0.103 pp becomes +0.231 pp. All three bank means favor donor-diverse, by +0.118, +0.175 and +0.400 pp. One original fit struggled with clearance and produced a +0.789 pp paired difference. Omitting that pair leaves +0.162 pp across the other eight. The statewise RMS deviation falls from 4.12 to 2.98 pp. B availability improves from 93.46% to 93.93% and C stays near 93.18%.
- **What the replay bought.** On #04 the diverse banks used 68–79 distinct donors and accepted 1,532–1,654 splices, versus 17–20 donors and 1,976–2,010 accepts for the original. On #17 they used 65–67 donors versus 23–26. A higher accepted count alone would have favored the original. This comparison evaluates the combined change to ordering and weighting. The previous round contains the donor-ordering comparison with weights held fixed. [Previous experiments](../claw-round-three/results.md)

### How much room remains?

At each start let q be clearance probability. If successful endings were balanced there and q stayed fixed, four-draw availability would be 1 − (1 − q/2)⁴. The difference from the 93.75% ideal measures the cost of failures under that counterfactual. The difference between that counterfactual and measured J₄ gives the remaining cost of directional imbalance. The estimates average over starts and fit pairs and use distinct-rollout estimates for powers of q.

| Expert | Recipe | Gap attributable to clearance (pp) | Gap attributable to directional imbalance (pp) |
|---|---|---:|---:|
| #04 | Original | 0.056 | 0.513 |
| #04 | Donor-diverse | 0.035 | 0.471 |
| #17 | Original | 0.165 | 0.261 |
| #17 | Donor-diverse | 0.059 | 0.136 |

The new #17 recipe gains about 0.106 pp from improved clearance and 0.125 pp from improved balance under this decomposition. On #04 roughly 93% of the remaining gap is attributable to statewise imbalance. That gives a specific target if actor training resumes.

## Does the critic improve a requested handoff in practice?

The downstream request goes to the external selector. The actor has its original inputs and proposes ordinary action chunks. The adaptive selector inspects up to the first 12 boundaries, ranks four chunks at each inspection, and intervenes once the critic's score advantage crosses a validation-selected threshold. Both budget-matched controls use the same frozen critic. One chooses the strongest fixed tick or pickup gate on validation. Pickup won all 12 selections. The other independently samples an intervention time from the validation distribution for that task, including the chance of no intervention. Each row averages three seeds evaluated on the same 128 fresh layouts × four repeats per request. All episodes count. [Steering summary](steering-summary.json)

| Frozen actor | Critic training budget | Ordinary | Pickup, matched | Sampled time, matched | Adaptive B | Adaptive C | Adaptive mean | Adaptive − pickup in pp [95% layout interval] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Continued BC | 25% | 49.77% | 72.04% | 55.47% | 83.27% | 81.90% | 82.58% | +10.55 [+7.62, +13.67] |
| Continued BC | 100% | 49.77% | 72.17% | 54.98% | 88.35% | 86.13% | 87.24% | +15.07 [+12.14, +18.00] |
| Donor-diverse #04 | 25% | 50.00% | 65.62% | 54.72% | 82.75% | 87.50% | 85.12% | +19.50 [+15.82, +23.21] |
| Donor-diverse #04 | 100% | 50.00% | 65.59% | 55.05% | 83.79% | 88.61% | 86.20% | +20.61 [+17.12, +24.12] |

**Timing carries information about the current episode.** Adaptive timing beat pickup in each seed for both actors and budgets. Sampling the marginal time distribution delivered only 55% even with a comparable motor budget. With the full critic, adaptive timing intervened before the paired pickup boundary in 71% of its interventions for continued BC and 77% for #04. A descriptive comparison of paired trajectories also shows the tradeoff. On continued BC, 21.35% of all paired trials succeeded only with adaptive timing and 6.28% succeeded only with pickup. For #04 those fractions were 25.88% and 5.27%. Timing and candidate allocation together produce this measured gain.

**The value of more critic supervision depends on the actor.** Moving from roughly 17.1k to 68.7k recorded training simulator steps improved adaptive delivery by 4.65 pp on continued BC [3.55, 5.83], positive in each seed. The #04 gain was 1.07 pp [−0.10, +2.21], with one seed favoring the quarter-budget critic by 5.27 pp. The earlier cheap-critic result survives for pickup, where even the enlarged candidate pool changes by less than 0.15 pp with more supervision. Adaptive timing also uses score magnitudes to decide when to intervene. The data support full-budget steering on continued BC and a quarter-budget option for #04 when collection is costly. Equivalence of the two budgets on #04 remains unestablished.

**Sampling cost and latency.** Draws count every generated action chunk, including ordinary execution and candidates discarded while scanning. Validation matched the mean draws. Held-out pickup and adaptive means differed by 0.50–0.88 chunks across settings. Latency figures below are mean single-episode, single-CPU wall times on a separate panel of 16 layouts per request and seed. End-to-end latency includes executing the successor and varies with how the episode ends.

| Actor, critic budget | Motor draws, pickup → adaptive | Skill A ms, pickup → adaptive | End-to-end ms, pickup → adaptive |
|---|---:|---:|---:|
| Continued BC, 25% | 27.53 → 28.04 | 18.8 → 28.0 | 60.8 → 68.2 |
| Continued BC, 100% | 27.78 → 28.66 | 20.4 → 28.5 | 64.7 → 67.4 |
| Donor-diverse #04, 25% | 27.25 → 27.76 | 17.5 → 24.8 | 68.0 → 58.7 |
| Donor-diverse #04, 100% | 26.61 → 27.39 | 17.3 → 24.8 | 67.9 → 57.9 |

## Research decision

Keep the donor-diverse recipe as the default expert-BC method for these two distributions. Its generic weighting removes a claw-specific assumption, and the matched comparison supports a small improvement. Its practical case is stronger on #17. For adapting the existing policy, continued balanced BC remains the best native recipe tested in the preceding round. Both conclusions concern the binary claw task. The deployment result supports a separate claim that a frozen critic can convert the actor's alternatives into higher actual delivery while preserving the actor interface.

I would pause broad actor-training sweeps. If higher delivery is the priority, test a gain threshold that relaxes over successive inspections. With the full critic, episodes with no intervention account for 250 of 392 remaining failures on continued BC (64%) and 252 of 424 on #04 (59%). Delivery on all no-intervention trials was 54% and 52%, respectively. Only 66 of those 250 misses and 49 of those 252 misses even reached the twelfth inspection. A fallback confined to that boundary would arrive too late for most of them. Compare the existing fixed threshold with one simple decreasing schedule, selected on validation, at comparable mean motor draws on fresh layouts. Use elapsed chunk count as its only additional input to preserve the external steerer’s portability. Earlier intervention could also disrupt trajectories that currently succeed, so report both rescues and losses across all trials. If improving native J₄ is the priority, the #04 statewise balance gap above is the clearer target.
