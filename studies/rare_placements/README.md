# High-precision evaluation of right-biased placements

## Focused evaluation on the original 960 scenes

The focused run evaluates the saved dense-grid policies at a fixed width at 10,000, 100,000, and 1,000,000 updates. For each checkpoint it uses the exact 30 purple-box and 32 plunger coordinates from the original study. The study's training grid had 60 × 64 coordinates. The two grids share their endpoints and differ across their interiors.

| Demonstrations placed right | New attempts per scene per checkpoint |
| --- | ---: |
| 90% | 1,024 |
| 99% | 4,096 |
| 99.9% | 16,384 |

The nine evaluations total 61,931,520 attempts. Each of eight Slurm array tasks handles a disjoint subset of scenes, using eight CPU workers and writing restartable tiles. The seed is independent of the earlier studies. Within this evaluation the same scene and replicate block use a common random stream across checkpoints and distributions.

On OSCAR, set `PLUNGER_RUN` to the completed dense training run and `RARE_RUN` to a fresh output directory per width. Write `{"width": 384}` to `$RARE_RUN/width.json` to evaluate width 384. Runs without this file use the original width of 128. The submitted layout uses `$RARE_RUN/code` for `small_grid.py`, `evaluate.py`, and the streaming-compatible `studies/dense_grid/measure.py`. Submit `small_grid.sh` as a Slurm array with indices 0–7 and eight CPUs per task.

To render the report locally, copy the evaluation's `counts/`, `receipts/`, and its `width.json` when present plus the training run's `design.json`, `right_counts.npy`, and nine matching `fits/*/u*.json` files into the same output directory. From the repository root, run the command below with `RARE_RUN` pointing to that directory.

```sh
PYTHONPATH=studies/dense_grid:src .venv/bin/python studies/rare_placements/small_grid_report.py
```

The report verifies file checksums, checkpoint identities, and attempt totals before writing three two-row maps, a PDF, a CSV, and `scene-counts.npz`. The archive lists its axes and stores counts in distribution, checkpoint, purple position, plunger position, outcome order. Its outcome labels are left, right, and failed. The plotted right share uses successful attempts as its denominator at each scene. The summary's pooled right share weights scenes by their number of successes.

## Earlier full-grid design

The original full-grid evaluation was stopped when the scope changed. Its design reuses all 450 frozen policy checkpoints from the three right-biased distributions in the dense-grid study (five widths and 30 checkpoints per distribution). At every one of the 3,840 scenes it collects 1,024 new attempts for 90% right, 4,096 for 99%, and 16,384 for 99.9%. The original 32 attempts are excluded. Success is the fraction of all attempts that land on either side. The right share uses successful placements as its denominator.

The Slurm arrays assign one checkpoint to each task. CPU tasks use six processes on widths through 1,152. GPU tasks run width 3,456. Each task verifies the weight fingerprint recorded by the original study, then saves left, right and failure counts in atomic tiles of 64 scenes. Seeds depend on scene and block of 256 repeats. Using the same random stream across checkpoints on a given backend supports paired comparisons. CPU and CUDA have different normal generators. Within each scene the draws in successive blocks are fresh. Resubmitting an array index checks and reuses its existing tiles.

The report verifies every tile fingerprint and trial total, and exports the raw conditional numerators and denominators plus the axes, widths and checkpoint labels in three compressed NumPy archives. All three direction maps use the same piecewise scale. Up to 50% right the scale is linear. Above 50% it is logarithmic in the left share plus 0.0001, so that zero observed left placements has a finite endpoint. The success scale remains linear. With zero left placements in S successful independent trials, the exact one-sided 95% upper bound on the left probability is 1 minus 0.05 raised to the power 1/S.

The OSCAR run directory is the original dense-20261206a directory followed by rare-right-v1. The source snapshot is under code, the array IDs under jobs, restartable tiles under counts, and verified exports under results. The watcher schedules bounded replacements for failed Slurm elements and triggers the final report when the full set is available.
