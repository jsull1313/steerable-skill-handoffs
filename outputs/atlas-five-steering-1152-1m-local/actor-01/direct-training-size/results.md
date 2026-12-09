# Does a larger rollout bank improve the fair policy’s direct steerer?

The 4,096- and 8,192-trajectory banks include the original 1,024 labeled trajectories. All added layouts are distinct. The frozen diffusion actor generated ordinary unsteered Skill A executions, and each successful clearance was followed by B and C on separate simulator branches. Every chunk inherited its trajectory’s two delivery labels. The actor, successors, equal-episode weighting, architecture, learning rate, model initialization seed and update budgets match across bank sizes.

Each result measures actual delivery over eight executions per request at each of the same 512 atlas layouts. The paired comparisons use common layout and diffusion noise and resample layouts for their 95% intervals. All fits use one training seed. The primary comparison is 8,192 versus 1,024 labeled rollouts at 650 updates. The 10,400-update fits also measure the effect of training longer at each bank size.

| Labeled rollouts | Updates | B | C | Mean requested delivery | Difference from 1,024 at same updates (95% CI) | Difference from oracle (95% CI) |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 650 | 91.75% | 90.94% | 91.35% | Reference | -2.02 [-2.62, -1.40] |
| 1,024 | 10,400 | 92.02% | 91.58% | 91.80% | Reference | -1.56 [-2.18, -0.95] |
| 4,096 | 650 | 91.89% | 91.82% | 91.86% | +0.51 [+0.05, +0.98] | -1.50 [-2.09, -0.90] |
| 4,096 | 10,400 | 92.99% | 91.85% | 92.42% | +0.62 [-0.01, +1.26] | -0.94 [-1.53, -0.35] |
| 8,192 | 650 | 91.70% | 91.55% | 91.63% | +0.28 [-0.21, +0.76] | -1.73 [-2.33, -1.12] |
| 8,192 | 10,400 | 92.21% | 92.90% | 92.55% | +0.76 [+0.11, +1.39] | -0.81 [-1.37, -0.26] |

The oracle found a compatible ending among four complete trajectories on 93.36% of requests. The learned steerers drew four fresh action chunks per replan. Differences are in percentage points.

[Trajectory, chunk and successor counts](labeled-rollouts.csv) · [Per-request results and intervals](delivery.csv) · [Original training-duration comparison](../direct-duration/results.md)
