# Dense-grid behavior cloning on OSCAR

This study asks how closely an action diffusion policy reproduces the expert’s left/right distribution at each starting scene, and how often it completes the placement. The agent observes the current and initial state. It receives neither the intended side nor the distribution name.

## Design

| Quantity | Setting |
|---|---|
| Purple center | 30 equally spaced positions on each of [−0.95, −0.32] and [+0.32, +0.95] |
| Plunger center | 64 equally spaced positions from −0.93 through +0.93 |
| Expert pool | 1,000 successful left and 1,000 successful right episodes per scene, across 3,840 scenes |
| Training data | 1,000 distinct episodes per scene per distribution, selected by an integer right-count map |
| Policies | One fit per combination of 20 distributions and hidden widths 32, 128, 384, 1,152, and 3,456 |
| Optimization | Adam, learning rate 0.0003, 1,000,000 updates of 256 examples per fit |
| Evaluation | 32 independent rollouts at each exact training-grid scene, with matched evaluation streams across checkpoints |
| Replication | One training seed per fit. The 32 rollouts estimate within-scene outcome variability. |

The 14 original patterns are joined by four constant right-probability maps (0.5, 0.9, 0.99, and 0.999) and two spatially structured 90% right maps. In **left-pocket**, the 12 innermost positive-purple columns and upper 32 plunger positions always go left. In **scattered-left**, every tenth diagonal of grid indices goes left. A training view selects the requisite counts from the same shared pool at each scene. Sampling first selects a trajectory uniformly and then an action-chunk anchor uniformly within it.

Checkpoints, in thousands of updates, are 1, 5, 10, 15, 20, 30, 40, 50, 75, 100, 125, 150, 175, 200, 250, 300, and every 50 from 350 through 1,000. The widest policies advance in four stages so early results become available for all 20 distributions. Intermediate stops preserve optimizer and random-generator state.

## Run and recovery

The December 6 run lives under `/oscar/scratch/jsulli41/plunger-bc/dense-20261206a`. On OSCAR, these read-only commands show the experiment and scheduler status.

```bash
export PLUNGER_RUN=/oscar/scratch/jsulli41/plunger-bc/dense-20261206a
cd "$PLUNGER_RUN"
python3 source/studies/dense_grid/status.py
squeue -u "$USER" -o "%.18i %.20j %.9T %.12M %R"
cat receipts/jobs.json
```

The frozen source manifest, design, right-count arrays, job history, and preflight measurements live with the run. Each CPU job stages one checksummed copy of the arrays for its ten workers. Fit and evaluation locks let workers take available work. Two GPU workers split the width-3,456 fits. Checkpoints, restart states, outcome archives, and completion records are published by atomic rename.

The cluster health check submits its successor, reads Slurm accounting, and can resubmit a failed shard twice from its saved state. Once all 100 training and evaluation completion records exist, it submits the report. The final verifier checks checkpoint and outcome hashes, recomputes metrics from individual trials, and writes 100 paired scene-map sheets plus a 3,000-row checkpoint table in `results/`. The final receipt lists the file hashes and total trial count. It appears only once all 368,640,000 rollout outcomes have been verified.

## Entry points

- `design.py` defines axes, distribution quotas, seeds, and checkpoint steps.
- `data_stage.py` collects demonstrations and assembles the lossless cache. Collection verifies a native expert trajectory per side per cell and reconstructs every stored training observation exactly.
- `parity.py`, `pilot.py`, and `audit_node.py` compare against the original environment, exercise recovery, and time the full data path.
- `learning.py`, `measure.py`, and `worker.py` train, evaluate, and schedule fits within each allocation.
- `control.py`, `job.sh`, `watch.sh`, and `report.sh` manage the cluster jobs. `status.py` reads progress and `report.py` verifies the outputs and creates the figures.

## One figure per distribution

Each figure repeats the expert direction map for the five hidden widths. The 30 checkpoint columns contain direction among successful placements above success among all 32 rollouts. Gray marks the excluded purple positions, dark slate marks a scene with zero successes, and a solid black panel marks a missing evaluation.

To make a fixed-time snapshot during training, run the following in the project environment on a CPU allocation. Supply a fresh output directory. The extractor verifies outcome checksums and trial counts before recording the right and successful rollout counts at every scene.

```bash
python studies/dense_grid/scene_map_snapshot.py "$PLUNGER_RUN" /path/to/new-snapshot --workers 4
```

Copy the snapshot to the plotting machine, then run the renderer with Poppler's `pdftoppm` on the path.

```bash
uv run python studies/dense_grid/scene_maps.py /path/to/new-snapshot outputs/dense-grid/figures
```

The renderer writes one PNG per distribution, a zoomable 20-page `scene-maps.pdf`, and `coverage.json` with the cutoff and available checkpoint count for each figure.
