# Training duration of the fair policy’s direct steerer

The frozen width-1,152 actor, 1,024 labeled trajectories, two delivery heads, optimizer, learning rate, and sampling seed match the five-policy experiment. Replaying the first 650 optimizer updates reproduced every saved parameter exactly. At each planning step the steerer ranked four new four-action chunks for the requested successor.

## Duration sweep

Actual successor delivery on the same 1,024 layouts and diffusion noise streams as the original final evaluation. Both requests ran once per layout.

| Optimizer updates | B delivery | C delivery | Mean delivery |
|---:|---:|---:|---:|
| 650 | 91.11% | 91.70% | 91.41% |
| 1,300 | 90.33% | 91.11% | 90.72% |
| 2,600 | 91.50% | 90.14% | 90.82% |
| 5,200 | 91.11% | 90.14% | 90.62% |
| 10,400 | 90.43% | 92.29% | 91.36% |

## Confirmation on the oracle layouts

The strongest longer checkpoint on the duration sweep was update 10,400. Both checkpoints then used eight fresh executions per request at each of the 512 atlas layouts. These starts are disjoint from the steerer training and selection panels. The two checkpoints shared diffusion noise. The oracle averages every four-rollout subset among 256 independent unsteered trajectories at each of these same layouts. An open requested route counts as available to the oracle. Steerer success requires actual delivery by the frozen successor.

| Policy | Equal-request rate | Difference from four-rollout oracle |
|---|---:|---:|
| Direct, 650 updates | 91.35% | -2.02 pp (95% CI -2.62 to -1.40) |
| Direct, 10,400 updates | 91.80% | -1.56 pp (95% CI -2.18 to -0.95) |
| Four-full-rollout oracle | 93.36% | — |

Longer training changed delivery by +0.45 pp (95% CI -0.22 to +1.11). Intervals resample whole layouts, keeping both requests, repetitions, oracle values and model predictions together. This duration comparison uses one training seed and one bank.

[Duration sweep](duration-sweep.csv) · [Training loss](train-loss.csv) · [Confirmation estimates and failure counts](confirmation.json)
