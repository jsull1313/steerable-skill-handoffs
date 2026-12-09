# Four-candidate steering on five diffusion policies

Each frozen Skill A had width 1,152 and was trained for 1,000,000 updates. At every planning step the actor independently sampled four four-action chunks from its current state. A two-head steerer scored each chunk for the requested successor and executed the highest-scoring chunk. After clearance the requested frozen successor ran in the simulator. A timeout or failed delivery scored zero.

## Final held-out delivery

The delivery columns use 1,024 new layouts, with both requests tested on every layout. The native control executed one unranked chunk per replan. Values are percentages. The last column is the paired difference in percentage points with its 95% layout-bootstrap interval.

| Frozen policy | Native mean | Four-rollout oracle, trained policy | Four-rollout oracle, ideal expert | Direct B / C | Direct mean | Assisted B / C | Assisted mean | Assisted − direct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fair expert | 49.41 | 93.36 | 93.75 | 91.11 / 91.70 | 91.41 | 91.41 / 90.72 | 91.06 | -0.34 [-1.37, +0.68] |
| 90% right | 48.10 | 61.05 | 67.19 | 62.30 / 59.47 | 60.89 | 62.50 / 60.35 | 61.43 | +0.54 [-0.63, +1.66] |
| 99% right | 48.58 | 50.61 | 51.97 | 51.17 / 47.46 | 49.32 | 51.07 / 46.97 | 49.02 | -0.29 [-0.93, +0.34] |
| 90% B-compatible | 49.66 | 61.45 | 67.19 | 96.78 / 26.27 | 61.52 | 96.78 / 24.41 | 60.60 | -0.93 [-2.00, +0.10] |
| B specialist | 49.07 | 50.11 | 50.00 | 96.88 / 0.10 | 48.49 | 96.39 / 0.10 | 48.24 | -0.24 [-0.68, +0.20] |

The four-rollout oracle chooses a compatible endpoint whenever one of four independent full Skill A trajectories from the same start opens the requested route. It assumes the successor delivers when its route is open. If one ordinary rollout opens that route with probability $p$, four offer it with probability $1-(1-p)^4$. We average over layouts and weight B and C equally.

For each trained policy we used 256 recorded full rollouts at each of 512 separate atlas layouts. At each layout we averaged over all four-rollout subsets, counting a failed clearance as a miss for both requests. For the ideal expert we used its exact side probabilities and perfect clearance. The learned steerers instead receive four fresh chunks at every replan, so their delivery rate can exceed the whole-rollout benchmark. [Atlas measurements](../atlas-native-bc-20261207a/final-metrics.csv)

## Learning speed

![Learning curves](learning-curves.png)

The main fits used 1,024 unsteered A trajectories with B and C delivery labels obtained by executing both successors after each clearance. Each visited chunk inherited its episode’s labels. A failures scored zero for both tasks. The classifier learned from the cleared endpoints in this same bank. Its final probabilities supervised a second steerer on 2,048 disjoint A-only trajectories, with failures assigned zero. Each fit used 650 AdamW updates. Chunk sampling gave equal total weight to each episode. There was one training seed per role and one actor checkpoint per policy.

The curves use 384 held-out layouts, with paired starts and diffusion innovations across methods, updates and requests. At each saved checkpoint we reran the entire steered A and its requested successor. We tested each endpoint classifier against actual B/C delivery labels among unsteered clearances, both on its own actor and on a common fair-actor panel with equal counts in the four blue-side × red-parking-side groups. Accuracy averages both request heads. The classifier table also reports Brier scores. The 1,024-layout final panel uses distinct starts and noise from the curves.

| Policy | Classifier on own endpoints, final | On balanced endpoints, final | First sustained ≥95% balanced accuracy on curve |
|---|---:|---:|---:|
| Fair expert | 100.00% | 100.00% | 64 |
| 90% right | 100.00% | 100.00% | 128 |
| 99% right | 100.00% | 72.77% | Below threshold |
| 90% B-compatible | 100.00% | 100.00% | 128 |
| B specialist | 99.90% | 50.00% | Below threshold |

For each steerer, the table gives the first measured update that attained 90% of its final improvement over native delivery and stayed above that mark at all later checkpoints. We report this descriptive milestone only for gains of at least five percentage points on the curve panel. Assisted fits used 650 classifier updates before the first steerer update.

| Policy | Direct steerer updates | Assisted steerer updates |
|---|---:|---:|
| Fair expert | 64 | 64 |
| 90% right | 256 | 128 |
| 99% right | Gain below 5 pp | Gain below 5 pp |
| 90% B-compatible | 128 | 128 |
| B specialist | Gain below 5 pp | Gain below 5 pp |

## Delivery by label budget

These are the 650-update fits on the 384-layout curve panel. Each entry gives direct / classifier-assisted delivery in percent. The four labeled banks are nested prefixes, and all assisted fits share the same 2,048 A-only trajectories.

| Policy | 16 labeled | 64 labeled | 256 labeled | 1,024 labeled |
|---|---:|---:|---:|---:|
| Fair expert | 89.58 / 92.32 | 90.89 / 92.06 | 91.80 / 91.93 | 91.41 / 91.93 |
| 90% right | 49.87 / 45.57 | 56.38 / 60.94 | 61.20 / 61.59 | 61.59 / 61.33 |
| 99% right | 49.22 / 48.44 | 49.48 / 49.09 | 49.61 / 49.09 | 48.96 / 49.61 |
| 90% B-compatible | 57.68 / 53.78 | 52.21 / 61.46 | 61.98 / 62.11 | 61.72 / 62.11 |
| B specialist | 48.57 / 47.53 | 47.53 / 47.40 | 48.44 / 47.40 | 47.79 / 47.53 |

## Labeled training rollouts

The table shows the full 1,024-episode labeled bank for each frozen actor. The two successor labels on a clearance come from separate copies of the same terminal state.

| Policy | Left | Right | A failed | B delivered | C delivered |
|---|---:|---:|---:|---:|---:|
| Fair expert | 511 | 500 | 13 | 474 | 537 |
| 90% right | 78 | 916 | 30 | 514 | 480 |
| 99% right | 4 | 997 | 23 | 537 | 464 |
| 90% B-compatible | 480 | 535 | 9 | 942 | 73 |
| B specialist | 468 | 544 | 12 | 1012 | 0 |

## Files and reproduction

[Delivery by request and update](delivery.csv) · [Classifier accuracy and Brier scores](classifier.csv) · [Paired differences and intervals](paired-differences.csv)

Each actor folder holds the banks, source hashes and seeds, individual evaluation trials, and saved classifier and steerer weights. The full learning-curve bundle is named `n1024-models.pt` and contains state dictionaries by role and optimizer step. Use `restore` from the study driver to load one.

From the paper checkout with the five actor checkpoints under the native atlas fit directory, run the following locally.

```sh
for stage in prepare train evaluate; do
  for actor in 1 2 17 3 4; do
    .venv/bin/python -m studies.handoff_steering.atlas_five "$stage" "$actor"
  done
done
.venv/bin/python -m studies.handoff_steering.atlas_five_report
```
