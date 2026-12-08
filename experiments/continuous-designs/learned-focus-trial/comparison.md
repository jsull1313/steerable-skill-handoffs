# Learned decision focus on the three expert banks

The full policy uses verified splices and adaptive episode weights. All fits use seed 0 and 200,000 updates. Each policy was evaluated using the same 512 uniform starts and 256 candidates at each start. A four-candidate request is served when at least one skill-A endpoint is compatible with its uniformly chosen successor. Its ideal availability is 93.75%.

| Source | Demonstrations | Upsampling J₄ | Previous full J₄ | Revised full J₄ | Change from previous (pp, paired 95% interval) |
|---|---:|---:|---:|---:|---:|
| B specialist | 1,000,000 | 50.000% | 93.715% | 92.994% | -0.721 [-0.809, -0.637] |
| 99% right | 10,000 | 89.503% | 91.188% | 93.471% | +2.283 [+2.015, +2.545] |
| Fragmented pockets | 10,000 | 93.614% | 93.644% | 93.630% | -0.015 [-0.041, +0.011] |

The largest gain was on the 99%-right expert. Changing the focus and loss weighting on the previous bank reproduced nearly all of that gain. The B specialist still covered both downstream requests after training, but its clearance and per-start direction balance declined relative to the previous full policy. The revised specialist's splices drew on 26 donors, down from 6,853. The specialist comparison changes both the matcher and the training procedure, so it cannot isolate the effect of donor reuse. Both versions were close to the theoretical ceiling on fragmented pockets.

## Full policy behavior

| Source | Version | Direction RMS (pp) | Right among clears | Clearance | B at four | C at four | J₂ |
|---|---|---:|---:|---:|---:|---:|---:|
| B specialist | Previous | 0.74 | 49.74% | 99.89% | 93.74% | 93.69% | 74.94% |
| B specialist | Revised | 5.10 | 50.33% | 98.64% | 90.66% | 95.33% | 74.05% |
| 99% right | Previous | 12.81 | 59.43% | 99.83% | 91.54% | 90.83% | 73.28% |
| 99% right | Revised | 4.28 | 48.72% | 99.99% | 93.93% | 93.02% | 74.81% |
| Fragmented pockets | Previous | 2.31 | 49.25% | 99.90% | 93.28% | 94.01% | 74.90% |
| Fragmented pockets | Revised | 2.17 | 49.79% | 99.80% | 93.13% | 94.13% | 74.85% |

## Same-bank check on the 99%-right expert

One additional fit used the previous augmented bank and its exact episode weights, the learned scorer and the revised time sampler. This gives two paired differences. The first measures changing the focus and loss weighting together. The second measures changing the splice bank, refitting the focus predictors and recomputing adaptive weights while retaining the revised procedure.

| Comparison | Change in J₄ (pp, paired 95% interval) | Direction RMS change (pp) | Clearance change (pp) |
|---|---:|---:|---:|
| Switch focus on the previous bank | +2.231 [+1.979, +2.480] | -8.249 [-8.923, -7.539] | +0.101 [+0.070, +0.134] |
| Switch to the new bank with learned focus | +0.052 [-0.020, +0.118] | -0.278 [-0.778, +0.250] | +0.062 [+0.047, +0.077] |

The fixed-bank policy reached 93.419% J₄, 99.93% clearance and 4.56 pp direction RMS.

## All matched arms

| Source | Training arm | Previous J₄ | Revised J₄ | Change (pp, paired 95% interval) | Previous RMS (pp) | Revised RMS (pp) |
|---|---|---:|---:|---:|---:|---:|
| B specialist | Adaptive weights | 50.000% | 50.000% | +0.000 [-0.000, +0.000] | 50.00 | 50.00 |
| B specialist | Splices + nearest | 93.701% | 93.176% | -0.525 [-0.581, -0.469] | 1.29 | 5.40 |
| B specialist | Splices + adaptive | 93.715% | 92.994% | -0.721 [-0.809, -0.637] | 0.74 | 5.10 |
| 99% right | Adaptive weights | 90.018% | 92.369% | +2.351 [+1.963, +2.770] | 14.97 | 9.15 |
| 99% right | Splices + nearest | 91.048% | 93.603% | +2.555 [+2.307, +2.811] | 13.24 | 2.90 |
| 99% right | Splices + adaptive | 91.188% | 93.471% | +2.283 [+2.015, +2.545] | 12.81 | 4.28 |
| Fragmented pockets | Adaptive weights | 93.634% | 93.675% | +0.040 [+0.012, +0.069] | 2.36 | 1.67 |
| Fragmented pockets | Splices + nearest | 93.683% | 93.672% | -0.010 [-0.035, +0.013] | 1.66 | 1.88 |
| Fragmented pockets | Splices + adaptive | 93.644% | 93.630% | -0.015 [-0.041, +0.011] | 2.31 | 2.17 |

## Added trajectories

| Source | Version | Replay attempts | Verified additions | Added left | Distinct donors |
|---|---|---:|---:|---:|---:|
| B specialist | Previous | 8,192 | 8,192 | 4,073 | 6,853 |
| B specialist | Revised | 12,549 | 7,877 | 3,989 | 26 |
| 99% right | Previous | 2,444 | 2,047 | 2,038 | 77 |
| 99% right | Revised | 2,379 | 2,040 | 2,033 | 22 |
| Fragmented pockets | Previous | 2,048 | 2,048 | 1,488 | 1,600 |
| Fragmented pockets | Revised | 2,401 | 2,033 | 1,407 | 277 |

## Where did the learned scorer focus?

For each verified splice whose actions diverge from its original trajectory, we located the first recorded action difference. The table counts how often each four-action focus window includes that step. Both columns use the same trajectories in each row. The historical window uses the claw-specific motion rule for this retrospective comparison. The learned window uses the gain in predicting the ending from observed actions.

| Splice bank | Pairs with a recorded difference | Historical window contains first difference | Learned window contains first difference |
|---|---:|---:|---:|
| B specialist | 7,877 | 7,756 (98.5%) | 7,756 (98.5%) |
| 99% right | 2,040 | 2,018 (98.9%) | 2,016 (98.8%) |
| Fragmented pockets | 2,033 | 1,983 (97.5%) | 1,983 (97.5%) |
| 99% right, previous bank | 2,047 | 1,362 (66.5%) | 2,029 (99.1%) |

On the previous 99%-right bank, 670 verified splices first moved the held block right and ended left. The learned window covered the first action difference from the original trajectory in 670 of these cases. The historical window covered it in 0. The revised matcher produced 0 such examples in this run. The fixed-bank comparison measures the combined effect of focus selection and loss weighting.

Intervals resample paired layouts 5,000 times. They describe sampling uncertainty on this evaluation panel for one training seed. Direction RMS measures deviation from 50/50 conditional on a successful clearance, with a finite-rollout correction. B and C scores measure compatible endpoints for the requested successor. Actual successor delivery was outside this evaluation.

[Previous versus revised heatmaps](version-heatmaps.png) · [All revised arms and heatmaps](results.md) · [Paired measurements](version-comparison.json) · [Run design](design.json)
