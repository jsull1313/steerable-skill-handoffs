# Learning curves across five training seeds

Each of the five frozen diffusion policies had five paired direct and classifier-assisted fits. Repeat 0 is the archived original fit. Four fresh repeats varied model initialization and minibatch sampling for both steerers and the endpoint classifier. All five fits shared the actor, successor policies, 1,024 labeled A rollouts, and 2,048 additional A-only rollouts for classifier-assisted training.

Each point averages five measured checkpoint scores with equal weight. The shaded bands show one sample standard deviation across fits, clipped to the range of possible rates. The 384 curve layouts and diffusion noise streams were identical across repeats, checkpoints, and methods. These bands describe training variability conditional on the collected data and test panel. Each steerer ranked four chunks per replan and ran its requested successor in the simulator. Assisted steerers started after 650 classifier updates.

![Checkpoint means and variation across training seeds](learning-curves.png)

## Final held-out performance

Values are means ± one training-seed standard deviation, in percent. Delivery averages both requests on 1,024 separate held-out layouts. Balanced classifier accuracy uses the same matched fair-actor endpoints for all actors.

| Frozen policy | Unsteered delivery | Direct delivery | Assisted delivery | Balanced classifier accuracy |
|---|---:|---:|---:|---:|
| Fair expert | 49.41 | 91.34 ± 0.22 | 91.12 ± 0.21 | 100.00 ± 0.00 |
| 90% right | 48.10 | 61.01 ± 0.39 | 61.92 ± 0.35 | 100.00 ± 0.00 |
| 99% right | 48.58 | 49.44 ± 0.21 | 48.90 ± 0.11 | 71.93 ± 1.11 |
| 90% B-compatible | 49.66 | 61.48 ± 0.16 | 60.83 ± 0.28 | 100.00 ± 0.00 |
| B specialist | 49.07 | 48.25 ± 0.20 | 48.17 ± 0.19 | 50.00 ± 0.00 |

## When the steerers learned

For each fit we found the first measured checkpoint that reached 90% of its final gain over unsteered delivery and stayed above that level through update 650 on the curve panel. We used the original study’s minimum gain of five percentage points. Entries give the median checkpoint and the range across qualifying fits. Each checkpoint counts steerer updates.

| Frozen policy | Direct, median [range] | Assisted, median [range] |
|---|---:|---:|
| Fair expert | 64 [32–64] | 32 [32–64] |
| 90% right | 256 [128–650] | 128 [128–128] |
| 99% right | All gains below 5 pp | All gains below 5 pp |
| 90% B-compatible | 128 [128–128] | 256 [128–256] |
| B specialist | All gains below 5 pp | All gains below 5 pp |

## The early dip in the fair actor’s direct steerer

This table follows the same five fits from update 4 through update 64 on the curve panel.

| Steerer updates | Mean delivery ± SD | Original delivery |
|---:|---:|---:|
| 4 | 56.61 ± 4.66% | 64.19% |
| 8 | 52.86 ± 2.64% | 51.30% |
| 16 | 53.10 ± 2.18% | 51.04% |
| 32 | 78.26 ± 9.42% | 81.25% |
| 64 | 89.92 ± 0.69% | 89.71% |

Delivery fell from update 4 to 8 in 4 of the five fits and rose from update 16 to 32 in 5 of the five.

[Vector figure](learning-curves.pdf) · [Per-fit scores and seeds](per-seed.csv) · [Checkpoint means and standard deviations](summary.csv)

To reproduce a new fit, run `python -m studies.handoff_steering.atlas_seed_repeats ACTOR REPEAT` from the checkout with its project interpreter. Actors are 1, 2, 17, 3, and 4. Fresh repeats are 1 through 4. Run `python -m studies.handoff_steering.atlas_seed_report` to rebuild this report.
