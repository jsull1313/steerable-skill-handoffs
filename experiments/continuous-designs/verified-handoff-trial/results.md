# Archived handoff comparison with the claw-specific focus rule

For the current method and its paired rerun, see the [learned-focus comparison](../learned-focus-trial/comparison.md).

All policies trained for 200,000 updates at width 128 with seed 0. Each was evaluated at the same 512 independent layouts with 256 independent attempts per layout. J4 is four-candidate oracle availability for an equally likely B or C request. Direction RMS measures deviation from a 50/50 share conditional on clearance. Intervals below resample paired layouts and describe this training seed.

Compare the starting expert, state-based upsampling and the three new fits in the [B specialist](e04/policy-heatmaps.png), [99% right](e17/policy-heatmaps.png) and [fragmented pockets](e11/policy-heatmaps.png) heatmaps. Each shows rightward share among clears and clearance among all attempts. The expert column uses the known source law. The learned maps smooth rollout counts with identical Gaussian weights for every policy, using a standard deviation of 6% of each axis within each valid band. All tabulated metrics use observed rollout outcomes.

| Source | Demonstrations | Sampler | Direction RMS (pp) | Clearance (%) | J4 (%) | Δ J4 (pp, paired 95% interval) |
|---|---:|---|---:|---:|---:|---:|
| B specialist | 1,000,000 | Original upsampling | 50.00 | 98.26 | 50.00 | — |
| B specialist | 1,000,000 | Adaptive weights | 50.00 | 98.55 | 50.00 | +0.000 [-0.000, +0.000] |
| B specialist | 1,000,000 | Splices + nearest | 1.29 | 99.90 | 93.70 | +43.701 [+43.679, +43.721] |
| B specialist | 1,000,000 | Splices + adaptive | 0.74 | 99.89 | 93.71 | +43.715 [+43.693, +43.735] |
| 99% right | 10,000 | Original upsampling | 15.19 | 97.48 | 89.50 | — |
| 99% right | 10,000 | Adaptive weights | 14.97 | 99.21 | 90.02 | +0.515 [+0.115, +0.924] |
| 99% right | 10,000 | Splices + nearest | 13.24 | 99.96 | 91.05 | +1.545 [+0.896, +2.247] |
| 99% right | 10,000 | Splices + adaptive | 12.81 | 99.83 | 91.19 | +1.686 [+1.031, +2.385] |
| Fragmented pockets | 10,000 | Original upsampling | 2.54 | 99.85 | 93.61 | — |
| Fragmented pockets | 10,000 | Adaptive weights | 2.36 | 99.88 | 93.63 | +0.021 [-0.000, +0.041] |
| Fragmented pockets | 10,000 | Splices + nearest | 1.66 | 99.90 | 93.68 | +0.069 [+0.045, +0.093] |
| Fragmented pockets | 10,000 | Splices + adaptive | 2.31 | 99.90 | 93.64 | +0.030 [+0.005, +0.057] |

## Which downstream requests gained coverage?

Each percentage is the chance that at least one of four skill-A candidates clears the region on the side needed by the requested successor.

| Source | Original B (%) | Original C (%) | Splices + adaptive B (%) | Splices + adaptive C (%) |
|---|---:|---:|---:|---:|
| B specialist | 100.00 | 0.00 | 93.74 | 93.69 |
| 99% right | 90.95 | 88.06 | 91.54 | 90.83 |
| Fragmented pockets | 93.53 | 93.70 | 93.28 | 94.01 |

## What did adaptive weights add to the same verified splices?

| Source | Change in J4 vs. splices + nearest (pp) | Paired 95% interval (pp) |
|---|---:|---:|
| B specialist | +0.014 | [+0.000, +0.028] |
| 99% right | +0.140 | [+0.044, +0.240] |
| Fragmented pockets | -0.038 | [-0.055, -0.022] |

## Replay budget

| Source | Original demos | Attempts | Verified additions | Added left | Added right | Distinct donors |
|---|---:|---:|---:|---:|---:|---:|
| B specialist | 1,000,000 | 8,192 | 8,192 | 4,073 | 4,119 | 6,853 |
| 99% right | 10,000 | 2,444 | 2,047 | 2,038 | 9 | 77 |
| Fragmented pockets | 10,000 | 2,048 | 2,048 | 1,488 | 560 | 1,600 |

Training uses the original selected demonstrations and their recorded actions. The two splice arms share the same added recipient replays. Extra simulation is counted above. Both use the historical 192 uniform-time and 64 decision-focused training chunks per batch. Proposed splice cuts are ranked with out-of-fold outcome predictors on observed dynamic features. Different cut pairs are attempted until the opposite outcome is physically verified or the search is exhausted.

Adaptive sampling minimizes the squared-distance and shared-lineage variance bound over up to 12 nearby candidates. A ratio grid including nearest-only is chosen on training lineages using a fixed, randomly initialized probe actor's denoising loss as a proxy. Uniform anchor mass is integrated numerically with scrambled Sobol points. The splice-nearest control uses exact Voronoi weights. The paper's baseline was reused from the same archived banks.

The paired-comparisons file also reports clearance and direction-error intervals, and results inside and outside the fragmented expert's right-only pockets. Each heldout.npz stores starts, baseline outcomes and treatment outcomes. Learner randomness across seeds and actual successor execution are outside this screening run.
