# Reproduce the original 960-start benchmark

For the mirrored simulator, larger grid experiments and continuous-start studies, see the [cross-study reproduction guide](study-reproduction.md).

Run the commands below from the repository root. The lockfile selects Python 3.12 and the project dependencies. The original fits ran on CPU with PyTorch 2.15.0 on macOS. The Linux environment uses the PyTorch 2.14.1 CPU wheel. Numerical results can differ across PyTorch versions, hardware, and thread counts.

## Start with the archived results

```sh
uv sync --locked
uv run pytest -q
uv run plunger-bc verify
uv run plunger-bc figures all
```

The verifier rebuilds the episode selections, checks the outcome categories and coordinates, matches the model identifiers to their hashes, and recalculates the reported core metrics. The figures go in `outputs/figures/splits/` and `outputs/figures/patterns/`. The spatial study has 18 PNGs comprising 14 paired scene maps, an expert overview, a final-capacity summary, and two wavy-boundary detail views. The paired maps also appear in a single PDF.

## Obtain demonstrations and weights

Download the two ZIP assets from the [v0.1.0 release](https://github.com/jsull1313/steerable-skill-handoffs/releases/tag/v0.1.0) into `artifacts/`. With an authenticated GitHub CLI session you can run:

```sh
gh release download v0.1.0 --repo jsull1313/steerable-skill-handoffs \
  --pattern 'expert-trajectories.zip' --pattern 'policy-checkpoints.zip' --dir artifacts
uv run plunger-bc unpack
```

The unpack command verifies both complete downloads against the [release digests](../experiments/release-assets.json). It then checks all 228 weight files against the [checkpoint manifest](../experiments/checkpoints.json) and places them under `artifacts/checkpoints/{splits,patterns}/`. Training reads the expert ZIP directly.

## Replay one model

```sh
uv run plunger-bc evaluate patterns \
  --checkpoint artifacts/checkpoints/patterns/wavy-boundary-w32-u2400.pt \
  --limit 4
uv run plunger-bc demo \
  --checkpoint artifacts/checkpoints/splits/even-n50-u60000.pt \
  --output outputs/cloned-placements.gif
```

The evaluation writes a NumPy file under `outputs/evaluation/patterns/grid-first-4/`. Omit `--limit` for the full grid. Omit `--checkpoint` to evaluate all archived checkpoints in that study. For the split study, `--panel held-out` and `--panel midpoints` select the continuous evaluation panels.

```python
import numpy as np

name = "wavy-boundary-w32-u2400.npz"
with np.load(f"experiments/patterns/outcomes/grid/{name}") as f:
    outcomes = f["outcomes"]                    # purple × plunger × repeat
    right_target = f["target_right"]            # exact expert probabilities
    observed = outcomes[0, 0]                  # the 32 trials from one scene
    success_rate = (observed >= 0).mean()
    n_success = (observed >= 0).sum()
    right_share = (observed == 1).sum() / n_success if n_success else np.nan
```

The outcome encoding is −1 for an unsuccessful episode, 0 for a successful left placement, and 1 for a successful right placement. Off-grid panels store `points` with shape `(scenes, 2)` and `outcomes` with shape `(scenes, repeats)`.

## Train from demonstrations

```sh
uv run plunger-bc train splits --condition right90 --demos 50
uv run plunger-bc train patterns --condition wavy-boundary --width 128
```

Each command follows one continuous training trajectory and saves all planned checkpoints under `outputs/checkpoints/`. For a short functional run, add `--updates 10 20 --output outputs/smoke`. Repeating a command in the same directory resumes from its local optimizer and RNG state. To train every fit, run `uv run plunger-bc train splits` and `uv run plunger-bc train patterns`. The pattern sweep comprises 10,080,000 optimizer updates across 42 fits.

The actor is a two-hidden-layer SiLU network with a cosine noise schedule and an eight-step reverse process. It predicts four consecutive actions; the simulator executes the chunk before querying the actor again. Training samples an expert episode uniformly, samples a time uniformly within that episode, and masks the loss for chunk elements beyond termination. Each update uses 256 samples and Adam with learning rate 0.0003. The model sees the current observation, the initial descriptor, and four fixed zero channels in the checkpoint input format. It receives no requested landing side.

| Random stream | Value or convention |
| --- | --- |
| Model initialization | 633023 |
| Episode sampling | 633024 |
| Diffusion corruption during training | Split study continues the initialization stream. Pattern study resets to 633028 after initialization. |
| Grid rollouts | Base 633026 for the split study and 884579 for the pattern study |
| Continuous split panels | Base 633027 for held-out layouts and 842913 for midpoint layouts |
| Expert collection | Base 723041, keyed by physical scene, side, and replicate |

Each scene/repeat gets its own diffusion noise stream. Comparisons within a panel reuse the streams across checkpoints. Evaluation scores all attempts. The exact held-out and midpoint coordinates are included as NumPy files. The table of physical-coordinate row IDs in the expert manifest preserves the original demonstration and split-grid sampling streams.

## Rebuild the expert data

```sh
uv run plunger-bc views
uv run plunger-bc collect --output outputs/expert-trajectories.zip
uv run plunger-bc train splits --condition even --demos 10 \
  --data outputs/expert-trajectories.zip --output outputs/regenerated
```

The archive contains one compressed NumPy shard per purple coordinate and a JSON manifest with checksums. Within each shard, episodes are ordered by plunger coordinate, then side (left first), then replicate. `offsets[i]:offsets[i+1]` selects an episode's steps in `obs` and `actions`. Other arrays give the initial descriptor, final observation, duration, side, scene index, and replicate. The released archive contains 96,000 complete demonstrations, 50 per side per scene. Both studies select from that same pool, so demonstration sets can overlap.

The split study's `views.npz` maps names such as `right90_20` to global episode IDs. The pattern study's `episode_ids` has shape `(14, 960, 50)`. Its `right_counts` has shape `(14, 30, 32)`. Divide by 50 for the expert probability at each scene. The released trajectories preserve the measured inputs; regenerated ZIP containers can have different metadata or compression bytes.

## Validation

The release was checked against the original runs on the training machine. A sample of 180 expert episodes spanning all 30 purple coordinates reproduced the recorded observations, actions, initial descriptors, and final observations exactly. Replaying two checkpoints reproduced 256 archived policy outcomes. Training one 2,400-update checkpoint from each experiment reproduced all saved network tensors exactly. The [test suite](../tests) also covers pickup support, flush landings, both outcomes at the grid edges, timeouts, and resumed training.
