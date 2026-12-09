# Plain diffusion BC with 500 demonstrations per expert

Three clones train on 500 demonstrations each. The pooled clone trains on all 1,500 without expert IDs. The [trajectory bank](../paired-500.npz) has 500 shared uniformly sampled cursor starts and 38,397 transitions. Its first 100 trajectories per expert reproduce the previous bank. All episodes cleared on replay. The disk layout is fixed across training and evaluation.

| Policy | 100 demos, 120k updates | 500 demos, 120k updates | 500 demos, 600k updates |
|---|---:|---:|---:|
| Uniform | 85.0% | 93.0% | 99.8% |
| Nearest | 93.4% | 97.8% | 100.0% |
| Keep nearest open | 91.4% | 94.6% | 99.5% |
| Pooled | 91.8% | 89.6% | 99.2% |

Evaluations use the same 128 held-out starts and 16 rollout noise seeds per start. The first two columns compare clearance at equal updates. The first and last compare equal expected episode draws per demonstration. Each condition has one training seed. Training used the same width-128 diffusion MLP, four-action chunks, episode-uniform and within-episode time-uniform sampling, and Adam settings as the 100-demo run. Training began from scratch and resumed at 120,000 with saved optimizer and random-generator states.

[Learning curves](clearance-comparison.png) · [Per-checkpoint counts](measurements.csv) · [120k models and rollouts](../plain-bc-500-120k) · [Uniform](uniform.pt) · [Nearest](nearest.pt) · [Keep nearest open](keep-nearest-open.pt) · [Pooled](pooled.pt)

```sh
uv run plunger-bc radial-collect outputs/paired-500.npz --episodes 500 --seed 0
for expert in uniform nearest keep-nearest-open pooled; do
  uv run python -m studies.radial_bc outputs/paired-500.npz outputs/radial-500-120k "$expert" --updates 120000 --checkpoints 6000 12000 24000 60000
  uv run python -m studies.radial_bc outputs/paired-500.npz outputs/radial-500-600k "$expert" --updates 600000 --checkpoints 180000 240000 360000 480000 --resume "outputs/radial-500-120k/$expert.training.pt"
done
```
