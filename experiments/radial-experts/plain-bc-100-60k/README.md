# Plain diffusion BC with 100 demonstrations per expert

[Clearance comparison](comparison.png) · [Paired checkpoint measurements](comparison.csv) · [100-demo rollout counts](clearance.csv) · [Training bank](../paired-100.npz)

Uniform, nearest, and keep-nearest-open each trained on 100 episodes. Pooled trained on all 300, without expert labels. The same 100 uniformly sampled cursor starts appear for each expert, with disk distance 0.74 and rotation zero. The first 50 episodes of each expert reproduce the earlier bank, including the recorded observations and actions. All 300 episodes cleared the target on replay.

All four width-128 diffusion policies trained from scratch for 60,000 plain BC updates with the same hyperparameters and seeds as the [50-demo experiment](../plain-bc-60k/README.md). At seven checkpoints, we measured clearance on the same 128 held-out starts, each with 16 stochastic rollouts and paired diffusion noise seeds. The CSV standard errors use per-start paired differences. Each condition has one training seed.

Reproduce the bank, training, and clearance measurements from the paper checkout:

```sh
uv run plunger-bc radial-collect outputs/paired-100.npz --episodes 100 --seed 0
for expert in uniform nearest keep-nearest-open pooled; do
  uv run python -m studies.radial_bc outputs/paired-100.npz outputs/radial-100 "$expert" --updates 60000 --checkpoints 3000 6000 12000 24000 36000 48000
done
uv run python -m studies.radial_learning_curves outputs/radial-100
```

The final inference checkpoints are [uniform](uniform.pt), [nearest](nearest.pt), [keep-nearest-open](keep-nearest-open.pt), and [pooled](pooled.pt). Each accompanying NPZ contains the held-out start coordinates and the 16 outcomes per start.
