# Scene-dependent demonstrations and model capacity

All 14 datasets contain 50 expert demonstrations per scene, for 48,000 per dataset. Each has **exactly 24,000 left and 24,000 right placements overall**. What changes is the conditional probability of a right placement at each purple-box and plunger position. Training uses the same expert pool and three widths. Each pattern/width combination is a separate fit with one seed and five saved checkpoints.

![Target probability of a right placement across all fourteen distributions](figures/expert-distributions.png)

| Two-hidden-layer model | Width | Trainable parameters |
| --- | ---: | ---: |
| Small | 32 | 3,368 |
| Medium | 128 | 25,736 |
| Large | 384 | 175,496 |

The columns in each paired figure show 2,400, 12,000, 60,000, 120,000, and 240,000 optimizer updates. Each cell uses 32 closed-loop rollouts from the exact starting scene. The upper panel shows the right fraction among successful placements, and the lower panel shows placement success among all attempts. Gray marks the unsampled band. Dark cells in the direction panel mark zero observed successes.

**[Browse all 14 paired figures in one PDF](figures/scene-maps.pdf)**

| Expert distribution | Expert distribution |
| --- | --- |
| [Purple-side split](figures/purple-side-split.png) | [Alternating columns](figures/alternating-columns.png) |
| [Same-side quadrants](figures/same-side-quadrants.png) | [Soft rings](figures/soft-rings.png) |
| [Wavy boundary](figures/wavy-boundary.png) | [Balanced shuffle](figures/balanced-shuffle.png) |
| [Diagonal gradient](figures/diagonal-gradient.png) | [Plunger ramp](figures/plunger-ramp.png) |
| [Broad checkerboard](figures/broad-checkerboard.png) | [Soft quadrants](figures/soft-quadrants.png) |
| [Single-cell checkerboard](figures/single-cell-checkerboard.png) | [Curved wave](figures/curved-wave.png) |
| [Alternating rows](figures/alternating-rows.png) | [Two local preferences](figures/two-local-preferences.png) |

### What changed with width

At 240,000 updates the wavy-boundary probability error fell from 37.2 to 30.9 to 11.8 percentage points across the three widths. On the single-cell checkerboard the largest policy succeeded on 99.9% of attempts, yet its right probability was 42.9% on left-target cells and 43.2% on right-target cells. In this fit, the policy learned the manipulation but barely distinguished neighboring checkerboard cells.

[Final-checkpoint summary](figures/final-capacity.png) · [Wavy-boundary direction](figures/wavy-direction.png) · [Wavy-boundary success](figures/wavy-success.png) · [All 210 measurements](grid.csv)

The scene-level RMSE compares each scene's right share among successes with its own expert target, subtracts estimated binomial sampling variance, averages squared errors equally across scenes with at least two successes, and takes the square root after clipping the mean at zero. The table also includes an unconditional joint error over left, right, and failure across all 960 scenes. One training initialization per condition limits conclusions about variability across seeds. Exposure is matched by optimizer updates; larger models use more computation per update.

See the [training design](design.json), [expert selections](views.npz), [raw rollout outcomes](outcomes/grid), and [reproduction guide](../../docs/reproduction.md).
