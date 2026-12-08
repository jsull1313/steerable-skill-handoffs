# Steerable skill handoffs

[Read the working paper](output/pdf/steerable-skills.pdf) · [LaTeX source](manuscript/steerable-skills.tex) · [Continuous expert distributions](experiments/continuous-designs/successful-experts.pdf)

Skill A clears the red block from the target. B delivers blue and C delivers yellow. Red's final position determines which route is open. Each reset samples two continuous coordinates, the blue block's position and the claw's position. Yellow mirrors blue. We measure clearance among all attempts, and rightward placement among clearances. Direction is undefined wherever no attempts clear.

## Current method for learning Skill A from demonstrations

Use **learned decision focus with simulator-verified trajectory splicing** for new handoff BC work. The full method (`splice-adaptive`) balances successful endings locally, learns which four-action window is most informative about each trajectory’s ending, and mixes focused and uniform time samples with an importance correction. Splices propose a different ending using recorded observation and action histories. A replay from the recipient start must verify the ending before the trajectory enters training.

The [training guide](studies/atlas_bc/README.md#current-handoff-training) gives the entry point. The [paired comparison and heatmaps](experiments/continuous-designs/learned-focus-trial/comparison.md) explain the choice. In the 99%-right case the full method raised four-candidate coverage from 91.19% to 93.47%. On the B specialist it scored 92.99% versus the earlier 93.71%, and both methods scored about 93.6% on fragmented pockets. This is the project’s preferred recipe for transfer. All three measurements use the claw and one training seed.

## Run the claw

From the repository root, install the locked Python 3.12 environment. The successors extra loads the two frozen delivery policies.

```sh
uv sync --locked --extra successors
uv run --extra successors pytest -q
uv run plunger-bc demo --output outputs/expert.gif
```

[MirroredPlungerEnv](src/plunger_bc/mirrored.py) implements resets and handoffs. The [expert controller](src/plunger_bc/mirrored_expert.py) accepts a requested side, or samples a full trajectory given a clearance probability and a rightward probability conditional on clearance. A failed demonstration leaves red in the target through the deadline. The [frozen B and C policies](studies/successors/skills) act from the physical state left by A.

### Radial claw

Choose any integer hallway count of three or more. The central target is a regular polygon with one single-file hallway extending from each side. Red starts in the center. Park it completely inside one hallway, then choose a delivery disk and bring it fully inside the target. Red blocks the disk in its hallway. The remaining disks have open routes.

```sh
uv run plunger-bc four-way-play --hallways 5
uv run plunger-bc four-way-demo --hallways 5 --output outputs/five-hallways.gif
```

Hold the left mouse button to steer toward the pointer, or use the arrows to nudge. Hold Space over a disk to pick it up and release Space to drop it. After clearing red, click a delivery disk to select it. R resets the layout.

`FourWayPlungerEnv(hallways=n)` defaults to four. The action is `[vx, vy, grab]`. Each velocity component ranges from −1 to 1. The simulator caps the vector length at 1 and moves up to 0.05 world units per step. A grab value of 0.5 or higher presses the button. A press or release takes effect before movement. The empty claw can travel over disks. While carrying, the claw and disk stop together at the first wall or disk contact along the requested path.

Use `reset(seed=...)` for repeatable starts. For a fixed start, pass `options={"scene": FourWayScene(distance, (x, y), rotation)}`. Rotation counts clockwise hallway increments. Positive y points up. Disk size scales with hallway width to preserve single-file transport. The observation contains the claw and disk centers, two grab/holding flags, one indicator per task and the fraction of the 200-step budget remaining. A successful release earns 1. Read the parked hallway from `info["clear_direction"]` and select a delivery with `begin_handoff(task)` using a label from `env.task_box`. Four hallways retain the cardinal direction names. Other counts use strings numbered clockwise from "1" at the top. The [expert](src/plunger_bc/four_way_expert.py) records replayable velocity demonstrations for each entry in `env.directions`.

## Run the plain and upsampling BC baselines

This example uses expert 05, whose direction preference varies with claw position. Both fits see the same recorded trajectories. The plain fit samples episodes uniformly. The local fit samples successful demonstrations with weights derived from the area closest to each example of the requested side, separately within each blue-position band. It targets a fair direction at a uniform start. A region with few examples can draw on distant demonstrations, and a band missing either side cannot be balanced this way.

```sh
uv run python -m studies.atlas_bc.run collect outputs/ramp.npz --expert 5 --episodes 1000
uv run python -m studies.atlas_bc.run train outputs/ramp.npz outputs/plain.pt --sampling plain
uv run python -m studies.atlas_bc.run train outputs/ramp.npz outputs/balanced.pt --sampling local
uv run python -m studies.atlas_bc.run evaluate outputs/plain.pt outputs/plain --starts 4096
uv run python -m studies.atlas_bc.run evaluate outputs/balanced.pt outputs/balanced --starts 4096
```

Use `--clearance 0.2` or `--clearance gaussian` during collection to include physical failures. The plain fit imitates those failures too. For known expert probabilities, `--sampling propensity` weights each observed successful side by the inverse of its joint probability at that layout. This option requires both sides to have support. Each evaluation saves the held-out starting coordinates and terminal outcomes in `outcomes.npz`, the fitted surfaces in `surfaces.npz`, a heatmap in `rollouts-and-surfaces.png`, and denominators and fitting diagnostics in `summary.json`. Evaluations with the same seed share initial layouts and diffusion noise. The [fitter](studies/atlas_bc/surfaces.py) smooths the two fields separately in each feasible band. Its mesh is for estimating and drawing surfaces over continuous resets.

To fit maps to a saved sample without running the policy again, use the command below. The input arrays are `starts` (one blue/claw pair per rollout) and `outcomes` (−1 for failure, 0 for left, 1 for right). Optionally pass `--expert ID` to display the analytic source map.

```sh
uv run python -m studies.atlas_bc.run fit-maps outputs/plain/outcomes.npz outputs/refit
```

To see the effect of upsampling on two existing checkpoints trained on the 90/10 collection, evaluate the included pair with identical draws.

```sh
uv run python -m studies.atlas_bc.run evaluate models/clearance-right90-plain.pt outputs/right90-plain --expert 2
uv run python -m studies.atlas_bc.run evaluate models/clearance-right90-rebalanced.pt outputs/right90-rebalanced --expert 2
```

The [atlas study](studies/atlas_bc/README.md) specifies the fifteen expert laws, large-scale BC training, checkpoint schedule, and repeated-rollout evaluation. Its million-layout paired demonstration bank is stored with the cluster run. Set `PLUNGER_PAIRED_BANK` to that bank for the full-scale protocol. The archived [upsampling control study](studies/atlas_bc/fair.py) trains width-128 policies from those same selected demonstrations, focuses one quarter of each batch on the first loaded motion, and evaluates both raw and moving-average weights at 200,000 updates. The local commands above collect their own data and use uniform times in both fits to isolate the effect of changing episode weights.

## Reproduce the paper figures

| Paper content | Command from the repository root |
| --- | --- |
| Claw rollouts, layouts and fitted clearance/direction surfaces (Figures 1–3) | `uv run --extra successors python -m manuscript.claw_figures` |
| Fit Figure 3 again from measured rollout counts | `uv run python -m manuscript.refit_clearance` (R with mgcv) |
| Policy maps and four-candidate availability (Figure 4) | `uv run python -m manuscript.theory_figure` |
| Crossed clearance and direction maps with handoff scores | `uv run python -m manuscript.clearance_direction_table` |
| Five diffusion actors, steerer and classifier learning curves, and delivery tables | `uv run python -m manuscript.diffusion_steering_results` |
| Upsampling budget tables, learned direction maps, and fits to expert demonstrations | `uv run python -m manuscript.upsampling_results` |
| Compare four-candidate and mean reciprocal waiting-time rankings | `uv run python -m manuscript.reciprocal_wait` |
| Typeset the paper with its appendices | `tectonic manuscript/steerable-skills.tex --outdir output/pdf` |

The [Skill A checkpoints](models), frozen B/C policies, and [Figure 3 measurements and fitted grids](manuscript/data) are included. Figure 3 uses 256 attempts at each of 512 layouts and a fixed held-out set of 102 layouts. The [LaTeX sections](manuscript/sections) give the assumptions behind the analytic tables.

The [upsampling figure inputs](manuscript/data/upsampling) include results for all 15 experts, the selected EMA direction maps, and fits to the diagonal-wave expert’s original direction labels. To rebuild these inputs from the archived runs, use `uv run python -m manuscript.upsampling_inputs OUTPUTS ATLAS_BANKS PAIRED_SCENE_NPY`. The [budget sweep receipt](experiments/continuous-designs/fair-bc-budget-launch.json) locates the three smaller runs and the [million-demo receipt](experiments/continuous-designs/fair-bc-launch.json) locates their reference.

## Learn a steerer

The paper’s [diffusion steering experiment](studies/handoff_steering/atlas_five.py) uses the width-1,152, one-million-update checkpoints for actors 01, 02, 17, 03 and 04 from the [plain imitation atlas](studies/atlas_bc/README.md#plain-imitation-atlas). Run the driver’s `prepare`, `train` and `evaluate` stages for all five actors in that order, completing each stage across actors before proceeding to the next. The [report](studies/handoff_steering/atlas_five_report.py) produces the delivery and classifier CSVs. The fair actor’s [duration sweep](studies/handoff_steering/fair_duration.py) and [training-bank comparison](studies/handoff_steering/fair_training_size.py) supply the follow-up table. The manuscript figure generator reads these local results under `outputs/atlas-five-steering-1152-1m-local/` and the maps and repeated rollouts under `outputs/atlas-native-bc-20261207a/`. The typeset figure and table inputs are included in the manuscript.

The earlier [eight-expert study](studies/handoff_steering/expert_suite.py) used scripted clearance policies to compare the two supervision methods. To reproduce that experiment, prepare its three matched banks once, then fit the desired arms. For the fair expert, arm 0 uses full-rollout labels and arm 1 uses the classifier.

```sh
for split in train extra test; do
  uv run --extra successors python -m studies.handoff_steering.expert_suite outputs/steering prepare "$split"
done
uv run --extra successors python -m studies.handoff_steering.expert_suite outputs/steering fit 0
uv run --extra successors python -m studies.handoff_steering.expert_suite outputs/steering fit 1
```

The three small [recorded banks](experiments/handoff-steering/expert-eight/banks) are included. To reproduce the measured fits directly, copy their NPZ files into `outputs/steering/` and run the two fit commands above.

[Study results](experiments/handoff-steering/expert-eight) include measured B/C delivery, learning curves, and classifier and steerer checkpoint comparisons. Each arm reports actual delivery and the oracle on the same proposals. The [diffusion comparison](studies/handoff_steering/learned_comparison.py) uses the same trained scorer either once after pickup or at every four-action decision. The [delivery measurements](experiments/handoff-steering/diffusion-fair/delivery.csv) and [simulator oracle measurements](experiments/handoff-steering/diffusion-fair/simulator-benchmarks.csv) give the results by schedule and candidate count.

In an earlier experiment on a separately selected 50/50 diffusion actor, a full-rollout critic delivered 94.57% of 8,192 requested cubes with four action chunks at every replan. That actor’s native J4 was 93.75% on those layouts. [Trained critic, paired comparison and reproduction command](experiments/handoff-steering/diffusion-fair/full-rollout-k4/README.md)

## Compare adaptation of an existing policy

The [adaptation experiment](studies/policy_adaptation/README.md) compares Lucas's online rarity-weighted PPO with a fresh diffusion policy trained by locally upsampling rollouts of the frozen source. It includes the 90%-right clone, the claw-position ramp, and the B specialist, plus matched held-out clearance, handoff availability and executed B/C delivery.
