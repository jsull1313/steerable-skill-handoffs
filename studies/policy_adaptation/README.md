# Adapting an existing clearance policy

Does online rarity-weighted diffusion PPO or a fresh diffusion clone trained by local upsampling make more useful clearances available at the same starting layout? Each method starts with access to the same frozen Skill A checkpoint and receives the same number of simulator attempts. The runnable experiment includes the [90%-right clone](../../models/clearance-right90-plain.pt), [claw-position ramp](../../models/clearance-smooth.pt) and [B specialist](../../models/clearance-b-specialist.pt). The specialist is the no-splice adaptive-weight checkpoint from the [verified handoff trial](../../experiments/continuous-designs/verified-handoff-trial/e04/adaptive/result.json). Its original evaluation observed zero C-compatible outcomes.

## Run

From the paper checkout, use its locked Python 3.12 environment.

```sh
bash studies/policy_adaptation/full.sh
```

The launcher runs three independent adaptation seeds per checkpoint, one job at a time. After each completed trial it stores the observation array in verified, lossless gzip form. The pilot bank sizes suggest about 1 GB of peak working space on this Mac. Pass an output directory as its first argument to use a larger volume. For individual jobs use `uv run --locked --extra successors python -m studies.policy_adaptation.run --profile full`. That Python entry point retains uncompressed banks. Use `--sources right90 ramp` or `--seeds 1` to select individual jobs. Jobs with disjoint source–seed pairs can share an output directory. Repeating a command reuses completed trials. Interrupted Lucas fits resume at sixteen-round checkpoints. BC resumes at saved optimizer milestones. An interrupted fixed-bank collection regenerates from its seeds.

| Profile | Default seeds | Rollouts per method per source and seed | PPO updates | Fresh BC updates | Held-out A layouts × attempts | Delivery layouts × repeats per request and schedule |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| smoke | 0 | 240 | 8 | 128 | 16 × 8 | 8 × 1 |
| pilot | 7 | 7,680 | 256 | 25,000 | 128 × 64 | 32 × 2 |
| full | 0, 1, 2 | 61,440 | 2,048 | 200,000 | 512 × 256 | 128 × 4 |

The pilot and smoke use separate evaluation seeds from the full comparison. Each trial also evaluates an early BC checkpoint with exactly as many Adam steps as PPO. The primary comparison matches online interaction and allows each recipe its prescribed optimizer budget. Equal step counts are a secondary comparison. A full-batch PPO step and a 256-example denoising step have different compute costs.

## Training

In each round, draw eight uniform layouts, then execute 15 independent full trajectories per layout. Both arms receive the same sequence of training layouts and per-attempt diffusion noise. Their first round consequently has the same trajectories. Subsequent Lucas rounds use the updated actor. Both deployment actors receive the initial layout and current observation with the requested side masked.

**Lucas.** Start from the checkpoint. At each layout, reserve seven trajectories as independent references and score the remaining eight. For a successful side with reference count X, give its scored rollout reward 0.5 × (7 + 3) / (X + 1) plus the clearance multiplier. Failures earn zero. Subtract the mean reward of the other seven scored peers. Optimize the sampled reverse-diffusion transitions for four PPO epochs with clip 0.2, Adam learning rate 0.00008, gradient norm cap 1, and a Gaussian KL penalty of 0.015 to the frozen source. The nonnegative clearance multiplier starts at 1 and changes by 0.5 times the shortfall in that round's all-attempt clearance. We set its target half a percentage point below the checkpoint's previously measured clearance. This choice gives each source a feasible initial reference. Reference and failed executions consume the same training budget as scored successes. The implementation follows the original grid study's split-reference rarity PPO.

**Fixed rollout bank with upsampling.** Collect the entire budget from the original checkpoint with no guidance. Save all outcomes and durations. Use only successful trajectories for imitation. Apply the paper's exact nearest-demonstration weights within blue-position band and side. Repeated trajectories of a side at a layout share that site's Voronoi area. When a band lacks a side, record the gap and distribute training mass among the represented strata. Train a randomly initialized width-128 diffusion actor with the [upsampling control](../atlas_bc/fair.py), including its 25% emphasis on the first loaded motion and bias-corrected EMA. Both BC readouts come from the same fit. All motor training uses the source policy's own attempted actions. Expert demonstrations, donor continuations and successor labels are excluded from both arms.

## Evaluation and interpretation

The primary outcome, J4, is the probability that four independent full trajectories at one fresh layout contain a compatible clearance for an equally likely B or C request. Estimate it from all four-attempt subsets within each layout and average across layouts. Report native clearance beside J4 and compare it with the frozen source on the same test panel. The prespecified tolerance is a drop of 0.5 percentage points. For a preservation claim, inspect the paired clearance interval against that margin. The CSV flag uses the point estimate. Compare methods separately for the right-biased source, spatial ramp and specialist.

The secondary outcomes include noise-corrected RMS deviation of the successful rightward share from 50% per layout, the number of layouts with enough clearances to estimate it, the number with both sides observed, and B- and C-specific availability. Failed trials stay in the clearance and availability denominators. A blank direction RMS means no layout had two observed clearances.

An independent simulator panel measures actual delivery by each frozen successor, first unsteered and then using the same [frozen chunk scorer](frozen-steerer.pt) for all policies. The steerer was previously fitted on 1,024 labeled trajectories of the fair diffusion source. It ranks four candidate action chunks once after pickup. J4 uses four full trajectories. These two measurements have different proposal budgets and units of execution. All evaluation attempts are separate from training.

Results are under `outputs/policy-adaptation/<profile>/`, or the directory selected with `--out`. The runner records models, training support, seeds, source checksums, per-layout rollout outcomes, delivered requests and the original baseline. `scores.csv` gives every source–seed–arm result. `comparisons.json` gives signed J4 and clearance differences, per-seed J4 differences, and paired percentile intervals from 2,000 bootstrap draws over training seeds and held-out layouts. For a single seed this interval reflects only variation across test layouts. The full design can be reproduced from its code and weight hashes in each trial's `design.json`.

## One-seed pilot

At 7,680 attempts per method and checkpoint, the 90%-right source gave 61.59% four-proposal availability. Lucas reached 85.21% and upsampled BC reached 93.81%. The ramp went from 70.19% to 75.25% and 93.60%, respectively. Both specialist fits stayed at 50.00%. The ideal population J4 is 93.75%; finite held-out estimates fluctuate around it. The 25,000-update BC fits and the 256-update Lucas fits all cleared on at least 98.90% of evaluation attempts. At 256 updates, the fresh BC actors cleared on only 16.6–28.1% of attempts.

Under the fixed, once-after-pickup steerer, mean actual B/C delivery on the ramp was 63.28% for the source, 60.16% for Lucas and 60.94% for the 25,000-step clone. More available endings alone did not improve delivery on that small panel. Each policy received 64 actual requests per color.

[Before and after direction maps](../../experiments/policy-adaptation/pilot/direction-maps.png) · [All pilot scores](../../experiments/policy-adaptation/pilot/scores.csv) · [Paired intervals](../../experiments/policy-adaptation/pilot/comparisons.json)

Rebuild the maps from the saved held-out counts.

```sh
uv run python experiments/policy-adaptation/plot.py experiments/policy-adaptation/pilot/direction-counts.npz experiments/policy-adaptation/pilot/direction-maps.png
```

The [pilot manifest](../../experiments/policy-adaptation/pilot/manifest.json) pins the original paper BC trainer at repository revision `ab5ef228`. The upsampling control uses the archived sampling rule, which reproduced every saved parameter of the 256-step right-biased pilot clone on the same bank. The original trial directories on this Mac are under `outputs/policy-adaptation/archived-pilot/pilot/`.

## Branching from random histories

The follow-up applies the same rarity reward, clearance floor, source KL and four-epoch PPO update to a sampled action chunk. Each training layout supplies seven independent reference episodes and two independent parent episodes. From each parent, sample one live chunk boundary uniformly, restore the simulator there, and draw independent next chunks and native continuations. Each chunk gets its terminal score minus the other siblings' mean score. Only its own denoising transitions enter PPO. Weight the gain and KL by the parent's number of visited chunks to account for selecting just one. The native success multiplier uses the nine ordinary reset episodes per layout. Training uses no pickup or phase annotations.

The first comparison draws three siblings per history, for 7,680 completed episodes and continuations in all. The second adjusts the number of siblings before their outcomes are known, using the recorded cumulative Lucas simulator-step budget. It charges all reference and parent steps and all steps taken after each fork. All six fits use seed 7, the original 512 training layouts and 256 PPO updates. The original three source policies reproduced their archived held-out clearance outcomes and deliveries exactly.

| Starting policy | Original J4 | Lucas | Branching, equal completions | Branching, Lucas step budget | Upsampled BC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 90%-right | 61.59% | 85.21% | 74.83% | 82.41% | 93.81% |
| Claw ramp | 70.19% | 75.25% | 73.54% | 72.13% | 93.60% |
| B specialist | 50.00% | 50.00% | 50.00% | 50.00% | 50.00% |

The simulator-step comparison used 272,580, 272,509 and 284,146 steps, respectively, within 0.06% of the archived Lucas totals. Native clearance was 99.95%, 99.80% and 98.93%. On the right-biased source the paired J4 difference from Lucas was −2.79 percentage points (95% layout bootstrap interval −4.66 to −0.73). On the ramp it was −3.12 points (−4.54 to −1.60). These intervals measure variation across held-out layouts for the single training seed. Both branching fits on the specialist saw zero fork points with both clearance directions represented among the siblings.

[All scores and interaction budgets](../../experiments/policy-adaptation/branch-pilot/scores.csv) · [Paired differences](../../experiments/policy-adaptation/branch-pilot/contrasts.csv) · [Direction maps](../../experiments/policy-adaptation/branch-pilot/direction-maps.png) · [Clearance maps](../../experiments/policy-adaptation/branch-pilot/clearance-maps.png)

Run the following from the checkout to reproduce the extension using the archived pilot. A newly completed baseline profile can also be passed to `--previous`. Each fitted policy and its round-by-round branching counts are under `outputs/branch-adaptation/pilot/<source>/s7/`.

```sh
.venv/bin/python -m studies.branch_adaptation.run --previous outputs/policy-adaptation/archived-pilot/pilot
.venv/bin/python -m experiments.policy-adaptation.branch_report --previous outputs/policy-adaptation/archived-pilot/pilot --current outputs/branch-adaptation/pilot --dest experiments/policy-adaptation/branch-pilot
```

## Starting from scratch or fine-tuning on self-rollouts

For each of the three starting policies, seeds 7, 8 and 9 each supply a fixed bank of 7,680 native attempts from 512 training layouts. The three arms share the successful episodes in that bank. Two arms use the same local upsampling weights and minibatches, starting either from random weights or from the original diffusion checkpoint. The third starts at the original checkpoint and samples successful episodes at their observed frequencies. The latter comparison measures the effect of the full local sampler, including its weighting over starting layouts.

All arms optimize the same denoising loss with a fresh Adam optimizer, learning rate 0.0003, batch size 256, the historical 25% emphasis on the first loaded motion, and the same weight averaging. The sampler and diffusion noise generators are seeded identically within a comparison. The bank stays fixed for all 25,000 updates. The checkpoints at 256, 2,500 and 25,000 updates all receive the original held-out clearance and delivery panels. Seed 7 reproduces the archived fresh fits and evaluation arrays at both archived checkpoints.

```sh
.venv/bin/python -m studies.initialization.run
.venv/bin/python -m experiments.policy-adaptation.initialization_report
```

The runner reuses matching archived banks when available and collects the remaining banks locally. It stores checkpoints, optimizer states, policy hashes and per-layout outcomes under `outputs/initialization-pilot/`. [Learning curves](../../experiments/policy-adaptation/initialization-pilot/learning-curves.png) · [Three-seed means](../../experiments/policy-adaptation/initialization-pilot/means.csv) · [Per-seed scores](../../experiments/policy-adaptation/initialization-pilot/per-seed.csv) · [Paired differences](../../experiments/policy-adaptation/initialization-pilot/paired.csv)

| Starting policy | Source J4 | Fresh, upsampled | Pretrained, upsampled | Pretrained, observed frequencies |
| --- | ---: | ---: | ---: | ---: |
| 90%-right | 61.59% | 93.62% | 93.51% | 55.69% |
| Claw ramp | 70.19% | 93.48% | 93.56% | 64.47% |
| B specialist | 50.00% | 50.00% | 50.00% | 50.00% |

The table gives three-seed means at 25,000 updates. Warm minus fresh with upsampling was −0.11 percentage points on the 90%-right policy (paired 95% interval −0.34 to +0.10) and +0.08 on the ramp (−0.12 to +0.29). Intervals resample the three paired training seeds and the common evaluation layouts. At 256 updates, upsampled fine-tuning already achieved 92.90% and 87.38% J4, with native clearance of 99.93% and 99.81%. The corresponding fresh fits averaged 39.55% and 38.77% J4, with 34.55% and 31.92% native clearance. Across the three specialist banks, none of the 1,536 sampled training layouts yielded both directions among its 15 native rollouts.
