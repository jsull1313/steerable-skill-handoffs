# Steerable skill handoffs

A plunger clears a red block off a green target. Both sides earn the same reward. If the next request is to deliver blue, one side leaves a clear path. If the next request is to deliver yellow, the other side does. Can one policy learn to supply either execution **from the same start**?

**[Read the manuscript from the beginning →](manuscript/README.md)**

![A shared starting state, two successful red clearances and their consequences for the two successors](manuscript/figures/handoffs.png)

## Reading the research

| Section | Question |
| --- | --- |
| [The tabletop and the sampling argument](manuscript/README.md) | Which actions and handoffs are possible? Why can two policies that go right 50% of the time have radically different steering performance? |
| [What to optimize](manuscript/objectives.md) | How do finite-budget availability, Lucas’s useful variance, entropy, mean waiting time and target-to-policy KL value the same policy? What changes with three outcomes or continuously many? |
| [Learning the policy](manuscript/experiments.md) | What did the grid and continuous behavior-cloning studies establish? What can we do if we already have a diffusion policy? |
| [Experiment results and figure index](experiments/README.md) | Where are the final atlases, per-checkpoint scores, exact counts and method comparisons? |
| [Reproduction guide](docs/study-reproduction.md) | How do I run the environment, recreate the figures, download the banks and weights, or reconstruct a training run? |

The physical handoffs in the figure are from the **mirrored environment**. The measured learning curves and policy heatmaps come from the **original one-cube benchmark**. Both share the two reset coordinates and the left/right clearance labels. The [geometry audit](manuscript/mirrored-audit.json) records why adding a physical second cube changes some historical trajectories.

## Run the simulator

From the checkout root, with Python 3.12 managed by uv:

```sh
uv sync --locked
uv run plunger-bc mirrored-starts
uv run plunger-bc demo --mirrored
uv run python manuscript/make_figures.py
uv run plunger-bc verify
```

The first two demos write screenshots and an animated Task A rollout under `outputs/`. The manuscript script replays all four A→B/C cases and renders the analytical heatmaps and sampling curves. The verifier checks the released grid benchmark against the saved measurements. [Watch two clearances from one reset](figures/environment/mirrored-clearing.gif) · [Environment API](docs/environment.md) · [Download research data](https://github.com/jsull1313/steerable-skill-handoffs/releases/tag/v0.1.0)

## Where the evidence ends

The **original sparse study** is complete for two direction laws and eight masks. On the **revised** seven-mask roster, three masks carry forward by exact demonstration identity and four need new fits. The experiment that targets a locally fair policy with both a biased expert and entire regions missing is open. On **continuous starts**, the uniform-density 50%- and 90%-right baselines and their fitted surfaces are complete. The three paired nonuniform-density designs are specified for follow-up. [Sparse follow-up matrix](experiments/sparse-starts/follow-up.csv) · [Continuous results](studies/continuous_uniform/README.md) · [Paired continuous designs](experiments/continuous-designs)

The repository retains the `plunger_bc` Python package and CLI used by the original experiments. The simulator and learning code live in [src](src/plunger_bc), study-specific runners in [studies](studies), and the compact measurement archives in [outputs](outputs). The [release](https://github.com/jsull1313/steerable-skill-handoffs/releases/tag/v0.1.0) hosts the larger downloadable artifacts.
