# Steerable skill handoffs

[Read the working paper](output/pdf/steerable-skills.pdf) · [LaTeX source](manuscript/steerable-skills.tex) · [Continuous expert distributions](experiments/continuous-designs/successful-experts.pdf)

Skill A clears the red block from the target. B delivers blue and C delivers yellow. Red's final position determines which route is open. Each reset samples two continuous coordinates, the blue block's position and the claw's position. Yellow mirrors blue. We measure clearance among all attempts, and rightward placement among clearances. Direction is undefined wherever no attempts clear.

## Run the claw

From the repository root, install the locked Python 3.12 environment. The successors extra loads the two frozen delivery policies.

```sh
uv sync --locked --extra successors
uv run --extra successors pytest -q
uv run plunger-bc demo --output outputs/expert.gif
```

[MirroredPlungerEnv](src/plunger_bc/mirrored.py) implements resets and handoffs. The [expert controller](src/plunger_bc/mirrored_expert.py) accepts a requested side, or samples a full trajectory given a clearance probability and a rightward probability conditional on clearance. A failed demonstration leaves red in the target through the deadline. The [frozen B and C policies](studies/successors/skills) act from the physical state left by A.

## Clone an expert and measure its outcome maps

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

The [atlas study](studies/atlas_bc/README.md) specifies the fifteen expert laws, large-scale BC training, checkpoint schedule, and repeated-rollout evaluation. Its million-layout paired demonstration bank is stored with the cluster run. Set `PLUNGER_PAIRED_BANK` to that bank for the full-scale protocol. The companion [upsampling study](studies/atlas_bc/fair.py) trains width-128 policies from those same selected demonstrations, focuses one quarter of each batch on the first loaded motion, and evaluates both raw and moving-average weights at 200,000 updates. The local commands above collect their own data and use uniform times in both fits to isolate the effect of changing episode weights.

## Reproduce the paper figures

| Paper content | Command from the repository root |
| --- | --- |
| Claw rollouts, layouts and fitted clearance/direction surfaces (Figures 1–3) | `uv run --extra successors python -m manuscript.claw_figures` |
| Fit Figure 3 again from measured rollout counts | `uv run python -m manuscript.refit_clearance` (R with mgcv) |
| Policy maps and four-candidate availability (Figure 4) | `uv run python -m manuscript.theory_figure` |
| Crossed clearance and direction maps with handoff scores | `uv run python -m manuscript.clearance_direction_table` |
| Eight expert maps, steerer learning curves, and checkpoint result tables | `uv run python -m manuscript.steering_results` |
| Upsampling budget tables, learned direction maps, and fits to expert demonstrations | `uv run python -m manuscript.upsampling_results` |
| Compare four-candidate and mean reciprocal waiting-time rankings | `uv run python -m manuscript.reciprocal_wait` |
| Typeset the paper with its appendices | `tectonic manuscript/steerable-skills.tex --outdir output/pdf` |

The [Skill A checkpoints](models), frozen B/C policies, and [Figure 3 measurements and fitted grids](manuscript/data) are included. Figure 3 uses 256 attempts at each of 512 layouts and a fixed held-out set of 102 layouts. The [LaTeX sections](manuscript/sections) give the assumptions behind the analytic tables.

The [upsampling figure inputs](manuscript/data/upsampling) include results for all 15 experts, the selected EMA direction maps, and fits to the diagonal-wave expert’s original direction labels. To rebuild these inputs from the archived runs, use `uv run python -m manuscript.upsampling_inputs OUTPUTS ATLAS_BANKS PAIRED_SCENE_NPY`. The [budget sweep receipt](experiments/continuous-designs/fair-bc-budget-launch.json) locates the three smaller runs and the [million-demo receipt](experiments/continuous-designs/fair-bc-launch.json) locates their reference.

## Learn a steerer

The [eight-expert study](studies/handoff_steering/expert_suite.py) compares a steerer supervised by full A→B/C rollouts with one trained using an endpoint classifier and additional A-only rollouts. Both rank proposed action chunks before executing them. Prepare the three matched banks once, then fit the desired arms. For the fair expert, arm 0 uses full-rollout labels and arm 1 uses the classifier.

```sh
for split in train extra test; do
  uv run --extra successors python -m studies.handoff_steering.expert_suite outputs/steering prepare "$split"
done
uv run --extra successors python -m studies.handoff_steering.expert_suite outputs/steering fit 0
uv run --extra successors python -m studies.handoff_steering.expert_suite outputs/steering fit 1
```

The three small [recorded banks](experiments/handoff-steering/expert-eight/banks) are included. To reproduce the measured fits directly, copy their NPZ files into `outputs/steering/` and run the two fit commands above.

[Study results](experiments/handoff-steering/expert-eight) include measured B/C delivery, learning curves, and classifier and steerer checkpoint comparisons. Each arm reports actual delivery and the oracle on the same proposals. The [diffusion comparison](studies/handoff_steering/learned_comparison.py) uses the same trained scorer either once after pickup or at every four-action decision. The [delivery measurements](experiments/handoff-steering/diffusion-fair/delivery.csv) and [simulator oracle measurements](experiments/handoff-steering/diffusion-fair/simulator-benchmarks.csv) give the results by schedule and candidate count.
