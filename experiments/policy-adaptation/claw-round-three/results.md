# Claw confirmation and the case for further experiments

Use donor-diverse verified splicing with generic start-state weights as the working recipe for expert-demonstration BC. Its improvement over the original splice-adaptive checkpoint is modest. For adapting the 90%-right source, continuing balanced BC on its existing evidence was the strongest native policy in the matched trial. The largest practical gain was using a frozen critic to choose when to intervene during a requested handoff.

![Native J₄ change and measured delivery versus motor draws](confirmation-and-steering.png)

## Learning the native actor

The finalist retained the unconditioned diffusion actor, learned decision focus, verification by replay and EMA. It prefers less-used donors among comparably scored proposals and balances categorical outcomes using sampled deployment starts and standardized descriptors. The original episode weights used the claw's layout coordinates and a split by blue-block side. The generic weighting rule avoids that requirement. Evidence of performance here comes from the binary claw environment.

| Confirmation case | Original splice-adaptive J₄ | Donor-diverse J₄ | Change in pp, paired layout 95% interval | Range across nine new fits | Splice-nearest J₄ |
|---|---:|---:|---:|---:|---:|
| #04 B specialist, 1M demos | 93.030% | 93.301% | +0.271 [+0.196, +0.348] | 93.164–93.388% | 93.202% |
| #17 99%-right, 10k demos | 93.464% | 93.567% | +0.103 [+0.058, +0.157] | 93.460–93.634% | 93.594% |
| #11 fragmented, 10k demos | 93.646% | 93.661% | +0.015 [−0.009, +0.038] | 93.616–93.698% | 93.683% |

Every policy was evaluated on the same 512 fresh uniform layouts and 256 executions per layout. I recomputed four-draw availability from each layout's raw left, right and failure counts. Each finalist mean weights three independent acquisition banks and three crossed actor seeds equally. Each archived reference contributes one trained checkpoint per case. Intervals use 4,000 paired layout resamples, retaining all fits together, and describe uncertainty about the evaluation panel conditional on these checkpoints. Bank means on #04 were 93.255%, 93.305% and 93.343%. The stronger across-algorithm claim would require matched baseline replication. The 93.75% ceiling applies to uniformly requested B/C and four independent full candidates.

- **#04.** Clearance improved from 98.65% to 99.87%. The per-start direction RMS moved from 4.87 to 5.25 pp. With observed clearance held fixed, the finalist's estimated shortfall from ideal divides into 0.03 pp from failed clears and 0.42 pp from direction imbalance. Its global right share among clears is 49.76%, yet B/C four-draw availability is 90.90%/95.70%. The older claw-specific specialist fit still scores 93.69%, 0.39 pp ahead on the same panel.
- **#17.** Direction RMS improved from 4.35 to 2.84 pp while clearance fell from 99.99% to 99.76%. Better balance bought the net J₄ improvement. The 0.23 pp clearance loss falls within the selection protocol's 0.5 pp allowance.
- **#11.** Recipe selection used #04 and #17. The held-out case replicated near-ceiling performance. The archived baseline was already within 0.11 points of ideal.

The previous specialist pilot overestimated the size of the donor-ordering effect. On three fresh banks with generic weighting and matched verification cost, diverse beat score-only by 0.045 pp on #04 and 0.178 pp on #17 at 200k updates. The earlier single-bank generic-weight comparison on #04 was about 1.63 pp. Uniform-prefix actually had the highest #04 validation mean at 93.242% versus 93.156% for diverse. It missed the clearance rule on #17. Donor-diverse was the best shared eligible rule. New versus archived also changes bank construction and weighting, and the #04 archived recipe used a larger recipient allowance. For a causal claim about components, the same-round controlled comparisons are the relevant ones. [Earlier pilot](../claw-round-two/results.md) · [Original specialist and BC controls](../../continuous-designs/learned-focus-trial/comparison.md)

## Adapting an existing policy

From the same 2,500-update checkpoint, every student received 25,000 further updates. The no-new-data arm retained the original balanced supervision, which already includes verified splices. The new-data arms split supervision between original and added evidence. These figures address the value of another round of collection for this particular actor and training mixture.

| Adaptation comparison | Native J₄ | Clearance |
|---|---:|---:|
| Continue balanced BC on existing evidence | **93.482%** | 99.618% |
| Spend the interaction allowance on ordinary collection and splicing | 93.183% | 99.866% |
| Critic-selected branches, add back successful peers and parents | 93.134% | 99.862% |
| Random branches, add back successful peers and parents | 93.094% | 99.866% |
| Decision-selected branches, add back successful peers and parents | 93.080% | 99.849% |
| Critic-selected branches, peers and parents, critic labels charged to budget | 93.012% | 99.854% |

Returning the paid-for trajectories improved the existing-critic arm by 0.122 pp (paired layout interval +0.025 to +0.232). Its difference versus the corresponding random arm was +0.040 pp (−0.033 to +0.112). It finished 0.348 pp below continued BC (−0.586 to −0.115), with per-seed differences of −0.973, −0.076 and +0.005 pp. The critic produced 0.732 previously missing reset–ending pairs per 1,000 acquisition steps, compared with 0.706 for random selection and 0.752 for the decision score. Charging the original critic labels reduced its yield to 0.583. The extra evidence can improve clearance, but continued BC produced better average four-draw availability.

This reinforces the earlier distinction. Continuous biased-teacher DAgger pulled the student toward one ending while retaining almost perfect clearance. Uniform and critic-weighted extra branch-chunk imitation also fell below full-trajectory BC on the same bank. A useful predictor of terminal outcomes has yet to give us a strong native actor update. [Controls and learning curves](../claw-round-two/results.md)

## Steering at deployment

The actor proposes unconditioned chunks. The external selector uses the downstream request. At each inspected boundary, the frozen critic estimates the probability of the compatible ending for each of four proposals. It intervenes once, at the first boundary where the best exceeds their average by a validation-selected threshold. Otherwise the actor proceeds normally. Each actor/seed combination selected its threshold on validation layouts. All methods then used the same fresh test layouts. The test contains 128 uniform layouts × four repeats per request and seed. All trials, including those with no intervention, are in the denominator.

| Timing rule | Source delivery | Splice-student delivery | Mean action chunks drawn on splice student |
|---|---:|---:|---:|
| Ordinary execution | 49.90% | 49.93% | 10.24 |
| Random time, critic chooses chunk | 53.09% | 54.33% | 12.86 |
| Supplied pickup gate, critic chooses chunk | 61.95% | 67.22% | 13.30 |
| Learned decision timing, critic chooses chunk | 62.14% | 77.67% | 30.45 |
| Frozen critic chooses time and chunk | **71.71%** | **80.34%** | **31.48** |

On the splice student, critic timing yielded 81.32% actual B delivery and 79.36% actual C delivery. Its gain over the pickup gate was 13.12 pp [10.64, 15.63], positive in each seed. Its gain over decision timing was 2.67 pp [1.40, 4.07], with per-seed gains of 0.00, 3.61 and 4.39 pp. On the source actor the corresponding gains were 9.77 and 9.57 pp. These intervals resample whole layouts, preserving paired tasks, repeats and fits. Motor draws are diffusion action chunks generated per episode, including ordinary execution and unused candidates. They measure sampling work. Latency was unmeasured.

The critic intervened on 70.4% of splice-student trials. On 66.6% of those interventions it acted before pickup, comparing ticks on the paired pickup-gate runs. On no-intervention trials delivery agreed with paired ordinary execution. Early choices are a plausible mechanism worth testing against a simple earlier schedule. The scan covered the first 12 chunk boundaries. Correct endings and deliveries coincided on this panel. The threshold, gate comparison and payoff can change on other actors or tasks. The splice student in this test was the earlier adaptation student. The nine new expert-BC fits and the no-new-data adaptation winner have yet to receive this timing comparison.

## How much critic supervision is warranted?

| Recorded simulator budget | Mean suffixes | Mean steps | Pickup delivery MC / TD | Test Brier score MC / TD |
|---|---:|---:|---:|---:|
| 25% | 376 | 17,118 | 61.72% / 61.69% | 0.325 / 0.296 |
| 50% | 768 | 33,884 | 61.75% / 61.72% | 0.283 / 0.273 |
| 100% | 1,536 | 68,744 | 61.75% / 61.75% | 0.267 / 0.259 |

One-chunk TD improved probability prediction at every budget on both unseen branch panels. The lower Brier score did not translate into a discernible pickup-gate delivery gain. One-quarter-budget Monte Carlo was within 0.04 delivery points of full-budget Monte Carlo here. Adaptive timing depends on actual probability differences as well as chunk rankings. The label-efficiency experiment evaluated pickup-gated delivery on the source actor, so extending the cheap-critic result to adaptive timing requires an execution test. [Aggregate metrics](summary.json)

## Research decision

1. **Prioritize one end-to-end deployment comparison.** Test adaptive timing on the continued-BC adaptation winner and a representative new donor-diverse actor. Compare a 25%-budget MC critic with a full-budget critic using the same protocol. Lock thresholds on validation. Give the strongest fixed-time or pickup selector comparable total diffusion draws, and include a schedule sampled from the validation distribution of intervention times. Measure actual B/C deliveries, per-task rates, total draws and latency on fresh layouts. This establishes how much of the gain comes from recognizing an opportunity in the current episode, whether it transfers to the chosen actors, and what it costs.
2. **For a paper claim that the actor-training algorithm beats splice-adaptive, replicate the archived recipe.** Start with #04 and #17, using matched bank draws, replay budgets, actor seeds and evaluation layouts. Use the already-tested components. If the advantage disappears, report comparable near-ceiling performance with a more general weighting rule. Held-out #11 already supplies evidence about preserving performance on a different expert distribution.
3. **Pause broad actor-improvement sweeps.** Put critic-weighted BC, more biased-teacher rounds, offline RL and policy-gradient sweeps behind a concrete failure case with headroom. If one more unified actor/critic experiment is warranted, first demonstrate that branching at critic-selected times buys more independently verified missing endings per simulator step than ordinary splicing. Only then spend the actor-fitting budget. The current evidence already supports writing up general verified-splice BC, its failure modes, and the separate deployment result.
