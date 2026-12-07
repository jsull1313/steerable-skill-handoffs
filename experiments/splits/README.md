# Balanced and 90%-right demonstrations

We prescribed the same direction mix **at every training scene**. The expert could always place the red box either way. For each of two direction mixes and three dataset sizes, we trained a diffusion policy of hidden width 128 and saved it at 2,400, 12,000, and 60,000 optimizer updates. This gives six continuous fits and 18 checkpoints. The three sizes receive the same update budgets, with batch size 256.

| Demonstrations per scene | 50/50, left / right | 90% right, left / right | Total training episodes |
| ---: | ---: | ---: | ---: |
| 10 | 5 / 5 | 1 / 9 | 9,600 |
| 20 | 10 / 10 | 2 / 18 | 19,200 |
| 50 | 25 / 25 | 5 / 45 | 48,000 |

### What the policies learned

With 50 demonstrations per scene and 60,000 updates, the balanced clone went right on **43.2%** of successful on-grid placements. The 90%-right clone went right on **95.5%**. Their placement success rates were 99.4% and 98.6%, respectively. On the 256 held-out layouts the corresponding right shares were 43.8% and 95.1%. These are single-seed estimates across layouts. The scene maps show how each split varies with the starting state.

![Placement success and right share on the training grid](figures/on-grid.png)

| Evaluation panel | Layouts × rollouts per checkpoint | Figures and measurements |
| --- | --- | --- |
| Training grid | 960 × 32 | [50/50 scene map](figures/balanced-by-scene.png), [90%-right scene map](figures/right90-by-scene.png), [summary table](grid.csv) |
| Continuous held-out | 256 × 64, organized in reflected pairs | [Placement and direction](figures/held-out.png), [held-out minus on-grid](figures/held-out-minus-grid.png), [training curves](figures/training-trends.png), [summary table](held-out.csv) |
| Cell midpoints | 868 × 32 | [Midpoints compared with their four training-grid corners](midpoints.csv) |

The midpoint table reports all cells, the plunger-center subset, and the off-center subset. The reference gives each midpoint equal weight and distributes its weight equally among its four corners. The reported intervals quantify rollout sampling uncertainty for these fixed policies and scenes.

The [training design](design.json), [exact episode selections](views.npz), [individual outcomes](outcomes), and [reproduction commands](../../docs/reproduction.md) accompany these figures.
