# Plunger behavior cloning

How well does a diffusion policy reproduce an expert’s choice when two placements both solve the task? In this tabletop environment, a suction plunger picks up a red box and clears a central target by placing the box on either side. We measure both **whether the placement succeeds** and **which side the policy chooses from the same starting scene**.

![Expert placing the red box on either side of the target from the same starting scene](figures/environment/expert-placements.gif)

**[Experiment guide and final results](experiments/README.md)** covers the original studies, the denser grid sweep, learning a 50/50 outcome distribution, sparse demonstration coverage and the continuous-start baseline. The [revised mask roster](experiments/sparse-starts/README.md) records which comparisons are complete and which remain open.

The [mirrored handoff environment](docs/environment.md#mirrored-handoff-environment) adds a second cube. Red clears the green target, then the requested successor places blue or yellow on it. [Four starting scenes](figures/environment/mirrored-starts.png)

### Original release benchmarks

| Experiment | Question | Results |
| --- | --- | --- |
| [Balanced and 90%-right demonstrations](experiments/splits/README.md) | Does the clone preserve a constant left/right split as dataset size and training time change? | Six fits, 18 checkpoints, and three evaluation panels. [On-grid results](experiments/splits/figures/on-grid.png) |
| [Scene-dependent demonstrations](experiments/patterns/README.md) | Can a clone follow a direction preference that changes with the starting positions? | Fourteen distributions, three model widths, and five checkpoints per fit. [All paired scene maps (PDF)](experiments/patterns/figures/scene-maps.pdf) |

The wavy boundary illustrates the difference between the two measurements. After 240,000 updates, the smallest and largest policies both placed the box successfully about 99% of the time. Increasing the hidden width from 32 to 384 reduced the scene-level error in the probability of going right from 37.2 to 11.8 percentage points. Each condition used one training seed. [Wavy-boundary figure](experiments/patterns/figures/wavy-boundary.png)

## Run it

From a fresh checkout with [uv](https://docs.astral.sh/uv/) installed, run the following commands. The tests and figures use data already included in Git.

```sh
git clone https://github.com/jsull1313/plunger-behavior-cloning.git
cd plunger-behavior-cloning
uv sync --locked
uv run plunger-bc demo
uv run plunger-bc verify
uv run plunger-bc figures all
```

The demo writes an animated GIF to `outputs/expert-placements.gif`. The figure command writes to `outputs/figures/`. The [v0.1.0 release](https://github.com/jsull1313/plunger-behavior-cloning/releases/tag/v0.1.0) includes the 96,000 expert trajectories and all 228 model checkpoints. See [Reproduction](docs/reproduction.md) to download them, replay a checkpoint, or train a new policy.

## Repository guide

| Path | Contents |
| --- | --- |
| [Environment guide](docs/environment.md) | Geometry, control timing, observations, success conditions, and example rollouts |
| [Environment and policy package](src/plunger_bc) | Gymnasium environment, expert controller, diffusion model, trainer, evaluator, and figure code |
| [Split experiment](experiments/splits) | Exact demonstration selections, grid and held-out coordinates, rollout outcomes, tables, and figures |
| [Pattern experiment](experiments/patterns) | Fourteen target distributions, capacity sweep, rollout outcomes, tables, and figures |
| [Reproduction guide](docs/reproduction.md) | Commands, seed conventions, data formats, and verification |
| [Tests](tests) | Simulator mechanics, archived trajectory replay, training resumption, and checks against the reported results |
