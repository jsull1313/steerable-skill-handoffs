# Current handoff BC with learned decision focus and verified splices

All policies trained for 200,000 updates at width 128 with seed 0. Each was evaluated at the same 512 independent layouts with 256 independent attempts per layout. J4 is four-candidate oracle availability for an equally likely B or C request. Direction RMS measures deviation from a 50/50 share conditional on clearance. Intervals below resample paired layouts and describe this training seed.

Compare the starting expert, state-based upsampling and the three new fits in the [B specialist](e04/policy-heatmaps.png), [99% right](e17/policy-heatmaps.png) and [fragmented pockets](e11/policy-heatmaps.png) heatmaps. Each shows rightward share among clears and clearance among all attempts. The expert column uses the known source law. The learned maps smooth rollout counts with identical Gaussian weights for every policy, using a standard deviation of 6% of each axis within each valid band. All tabulated metrics use observed rollout outcomes.

| Source | Demonstrations | Sampler | Direction RMS (pp) | Clearance (%) | J4 (%) | Δ J4 (pp, paired 95% interval) |
|---|---:|---|---:|---:|---:|---:|
| B specialist | 1,000,000 | Original upsampling | 50.00 | 98.26 | 50.00 | — |
| B specialist | 1,000,000 | Adaptive weights | 50.00 | 98.93 | 50.00 | +0.000 [-0.000, +0.000] |
| B specialist | 1,000,000 | Splices + nearest | 5.40 | 99.46 | 93.18 | +43.176 [+43.118, +43.230] |
| B specialist | 1,000,000 | Splices + adaptive | 5.10 | 98.64 | 92.99 | +42.994 [+42.907, +43.076] |
| 99% right | 10,000 | Original upsampling | 15.19 | 97.48 | 89.50 | — |
| 99% right | 10,000 | Adaptive weights | 9.15 | 99.71 | 92.37 | +2.866 [+2.462, +3.298] |
| 99% right | 10,000 | Splices + nearest | 2.90 | 99.92 | 93.60 | +4.100 [+3.529, +4.720] |
| 99% right | 10,000 | Splices + adaptive | 4.28 | 99.99 | 93.47 | +3.968 [+3.392, +4.596] |
| Fragmented pockets | 10,000 | Original upsampling | 2.54 | 99.85 | 93.61 | — |
| Fragmented pockets | 10,000 | Adaptive weights | 1.67 | 99.87 | 93.67 | +0.061 [+0.032, +0.090] |
| Fragmented pockets | 10,000 | Splices + nearest | 1.88 | 99.90 | 93.67 | +0.058 [+0.027, +0.090] |
| Fragmented pockets | 10,000 | Splices + adaptive | 2.17 | 99.80 | 93.63 | +0.016 [-0.014, +0.045] |

## Which downstream requests gained coverage?

Each percentage is the chance that at least one of four skill-A candidates clears the region on the side needed by the requested successor.

| Source | Original B (%) | Original C (%) | Splices + adaptive B (%) | Splices + adaptive C (%) |
|---|---:|---:|---:|---:|
| B specialist | 100.00 | 0.00 | 90.66 | 95.33 |
| 99% right | 90.95 | 88.06 | 93.93 | 93.02 |
| Fragmented pockets | 93.53 | 93.70 | 93.13 | 94.13 |

## What did adaptive weights add to the same verified splices?

| Source | Change in J4 vs. splices + nearest (pp) | Paired 95% interval (pp) |
|---|---:|---:|
| B specialist | -0.182 | [-0.274, -0.094] |
| 99% right | -0.132 | [-0.186, -0.085] |
| Fragmented pockets | -0.043 | [-0.070, -0.016] |

## Replay budget

| Source | Original demos | Attempts | Verified additions | Added left | Added right | Distinct donors |
|---|---:|---:|---:|---:|---:|---:|
| B specialist | 1,000,000 | 12,549 | 7,877 | 3,989 | 3,888 | 26 |
| 99% right | 10,000 | 2,379 | 2,040 | 2,033 | 7 | 22 |
| Fragmented pockets | 10,000 | 2,401 | 2,033 | 1,407 | 626 | 277 |

Training uses the original selected demonstrations and their recorded actions. The two splice arms share the same added recipient replays. Extra simulation is counted above. The revised arms propose splices from observed histories and next-action differences. All three focus on complete chunks selected by held-out predictive gain, mixed with uniform time and importance-corrected. The archived comparator uses its historical time sampler.

Adaptive sampling minimizes the squared-distance and shared-lineage variance bound over up to 12 nearby candidates. A ratio grid including nearest-only is chosen on training lineages using a fixed, randomly initialized probe actor's denoising loss as a proxy. Uniform anchor mass is integrated numerically with scrambled Sobol points. The splice-nearest control uses exact Voronoi weights. The paper's baseline was reused from the same archived banks.

The paired-comparisons file also reports clearance and direction-error intervals, and results inside and outside the fragmented expert's right-only pockets. Each heldout.npz stores starts, baseline outcomes and treatment outcomes. Learner randomness across seeds and actual successor execution are outside this screening run.
