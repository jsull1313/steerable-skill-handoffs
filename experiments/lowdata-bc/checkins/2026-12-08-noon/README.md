# Continuous Claw results at 12:04 p.m. EST, December 8, 2026

OSCAR had evaluated **8,194 of 11,880 checkpoints (69.0%)**, covering **134,250,496 rollouts**. Both MLP sizes had finished. Slurm listed 296 completed training workers, 32 running and 122 queued at the snapshot, with no failed workers. A worker trains four sampling methods on one expert, demonstration budget, replicate and model configuration. The final collection job was waiting for its dependencies.

| Backbone and capacity | Evaluated checkpoints | Planned checkpoints | Fully evaluated four-method workers (of 75) |
| --- | ---: | ---: | ---: |
| mlp small | 1,980 | 1,980 | 75 |
| mlp standard | 1,980 | 1,980 | 75 |
| ddpm-act small | 1,034 | 1,980 | 35 |
| ddpm-act standard | 917 | 1,980 | 31 |
| temporal-unet small | 1,259 | 1,980 | 44 |
| temporal-unet standard | 1,024 | 1,980 | 36 |

## What the sample budget changes

The width-128 MLP has all three replicates. The comparisons below fix training at 25,000 updates across every demo budget. Each row gives equal weight to all five experts and all three dataset/initialization pairs. Error is the mean across fits of the statewise RMS error in rightward probability among successful clearances, in percentage points. The repeated-layout estimator corrects for finite rollout noise. Smaller values are better. Vanilla BC is scored against its generating expert. The three balancing methods are scored against 50/50 at each start.

| Expert demonstrations | Vanilla BC · source error | Global · fair error | Starting-state · fair error | Donor-diverse · fair error | Donor-diverse clearance |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 | 18.31 | 43.63 | 41.79 | 14.36 | 98.04% |
| 50 | 10.29 | 36.29 | 31.46 | 6.64 | 98.58% |
| 100 | 7.60 | 32.79 | 21.39 | 4.49 | 99.52% |
| 300 | 5.89 | 29.74 | 14.44 | 3.10 | 99.60% |
| 1,000 | 5.02 | 28.24 | 12.03 | 3.35 | 99.54% |

At 20 original demonstrations, donor-diverse BC cuts mean fair-target error to 14.36 points and clears 98.04% of attempts. At 100, error drops to 4.49 points while clearance reaches 99.52%. This method includes additional simulator replay for candidate splices and unlabeled starts for weighting.

## Training duration

With 20 demonstrations, vanilla BC's source error rose from 14.70 points at 5k updates to 23.62 at 50k. With 1,000 demonstrations it fell from 8.32 at 5k to 3.40 at 200k. Donor-diverse fair-target error at 20 demos rose from 14.36 at 25k to 16.83 at 50k, while at 100 demos it improved from 4.49 to 3.70. Each point is the mean across the same five experts and three datasets.

![Directional error by model training duration and demonstration budget](checkpoint-curves.png)

## Which expert the clone learns

The table gives vanilla BC's source-imitation error at 25,000 updates, averaged over three width-128 MLP fits.

| Expert | 20 demos | 50 demos | 100 demos | 300 demos | 1,000 demos |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50/50 everywhere | 34.65 | 17.13 | 12.15 | 7.84 | 3.76 |
| 90% right everywhere | 13.16 | 6.75 | 6.75 | 5.84 | 5.74 |
| 90% B-compatible | 21.07 | 13.26 | 10.90 | 7.02 | 6.89 |
| Claw-position ramp | 22.66 | 14.30 | 8.19 | 8.76 | 8.73 |
| 100% B-compatible | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

The deterministic B specialist is easy to imitate even in a very small bank. A printed zero is the corrected error rounded to two decimals. The fair source is the hardest of these five to imitate at 20 demonstrations.

| Expert, 100 demos | Vanilla BC · source error | Global · fair error | Starting-state · fair error | Donor-diverse · fair error |
| --- | ---: | ---: | ---: | ---: |
| 50/50 everywhere | 12.15 | 10.98 | 5.83 | 2.90 |
| 90% right everywhere | 6.75 | 24.02 | 21.26 | 5.12 |
| 90% B-compatible | 10.90 | 44.81 | 22.80 | 4.82 |
| Claw-position ramp | 8.19 | 34.14 | 7.06 | 2.59 |
| 100% B-compatible | 0.00 | 50.00 | 50.00 | 7.02 |

The 90%-B-compatible source is balanced in aggregate. At 100 demos, pooled reweighting leaves 44.81 points of local error from the fair target, while starting-state weighting reaches 22.80 and donor-diverse BC reaches 4.82. For the 100%-B-compatible specialist, the strict local target is unsupported in each band. The table includes the declared supported-groups-only control. At 100 demos that control has 50.00 points of error from fair, while donor-diverse BC reaches 7.02 and clears 99.37% of attempts. The CSV distinguishes every supported-only fit.

![Direction surfaces for the five experts and four fitted policies](direction-maps-100.png)

## Comparing the backbones

At 25,000 updates all six model configurations have completed the first bank for every expert and budget. The table uses that same bank and actor seed in all 25 conditions. This comparison is provisional until all three replicates finish. Small and standard refer to the two parameter budgets in the launch design.

| Backbone | Capacity | Vanilla BC · source error | Vanilla clearance | Donor-diverse · fair error | Donor-diverse clearance |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | small | 8.56 | 97.51% | 6.49 | 99.09% |
| MLP | standard | 8.81 | 98.16% | 4.59 | 99.10% |
| DDPM-ACT | small | 11.82 | 95.87% | 5.20 | 98.45% |
| DDPM-ACT | standard | 13.98 | 96.44% | 7.06 | 99.18% |
| Temporal U-Net | small | 6.32 | 97.30% | 4.20 | 99.21% |
| Temporal U-Net | standard | 8.34 | 98.64% | 4.60 | 99.25% |

## Collected outputs

- [Checkpoint scores](checkpoint-scores.csv) contains one row per completed evaluation, with both target errors, clearance, four-candidate availability, sample support, checkpoint hash and original cluster path.
- [Full checkpoint metrics](checkpoint-records.json.gz) retains the original precision, selected smoothing bandwidths, validation scores, Slurm snapshot and manifest of evaluated checkpoints.
- [Rollout outcomes and maps](rollouts-and-maps.npz) retains every scored left/right/failure outcome losslessly across both panels. Values are −1 for failure, 0 for left and 1 for right. Arrays are aligned by the `paths` field. The 10,240 continuous surface starts and 192 repeated starts are stored once. The `direction` and `clearance` arrays contain compact previews of the original Gaussian fits, at 64 claw coordinates by 32 blue coordinates per band in float16. The original 256 × 128 grids and PNG for each checkpoint remain on OSCAR at the path in the scores CSV. [Archive checksum](rollouts-and-maps.sha256)
