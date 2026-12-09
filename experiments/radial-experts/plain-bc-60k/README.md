# Three-hallway clearance through 60,000 updates

[Learning curves](clearance.png) · [Clearance counts and rates](clearance.csv)

Each of the four actors followed the original plain BC trajectory for 60,000 updates. Training used the same demonstrations, architecture, seeds, optimizer, episode sampling, and action-chunk loss as the [12,000-update experiment](../plain-bc/README.md). The original checkpoints stored inference weights only, so we replayed training from initialization. All four actors matched the original weights tensor for tensor at update 12,000. Training continued in the same optimizer instance and evaluations ran after all checkpoints had been saved.

We evaluated seven checkpoints on the same 128 uniformly drawn held-out cursor starts, taking 16 stochastic rollouts per start with paired diffusion noise seeds. Each clearance rate is the fraction of all 2,048 attempts that successfully released red fully into any hallway. Error bars show one standard error across the 128 start-level mean clearance rates. They describe evaluation uncertainty for a single trained actor. Each BC condition has one training seed.

The final inference checkpoints use the expert name as their filename. Intermediate filenames include the update count. Each NPZ stores all per-start outcomes, and the JSON summaries include counts by hallway. Final training-state files also include optimizer and random-generator state.

```sh
for expert in uniform nearest keep-nearest-open pooled; do
  uv run python -m studies.radial_bc experiments/radial-experts/paired-50.npz outputs/radial-60k "$expert" --updates 60000 --checkpoints 3000 6000 12000 24000 36000 48000
done
uv run python -m studies.radial_learning_curves outputs/radial-60k
```
