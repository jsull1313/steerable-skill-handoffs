# Extending the 100-demo diffusion BC runs

All four policies resumed from their 60,000-update training states, including Adam, the episode sampler, and the diffusion RNG. The experiment used the same paired expert bank and measured 2,048 rollouts at each checkpoint on the same 128 held-out cursor starts with the same 16 noise seeds per start as the earlier evaluations. The 120,000-update endpoint gives the 100-demo actors the same expected episode draws per demonstration as their 50-demo counterparts at 60,000 updates. The pooled actor uses all three banks. There is one training seed per condition.

| Policy | 50 demos at 60k | 100 demos at 60k | 100 demos at 120k | Extra training gain (pp) | Matched exposure difference (pp) |
|---|---:|---:|---:|---:|---:|
| Uniform | 72.7% | 73.5% | 85.0% | +11.4 | +12.3 |
| Nearest | 89.6% | 93.1% | 93.4% | +0.2 | +3.8 |
| Keep nearest open | 89.9% | 82.0% | 91.4% | +9.4 | +1.5 |
| Pooled | 82.7% | 85.2% | 91.8% | +6.6 | +9.1 |

[Learning curves](clearance.png) · [Checkpoint measurements](clearance.csv)

Each final checkpoint uses the expert name, e.g. [keep-nearest-open.pt](keep-nearest-open.pt). Matching NPZ files contain the individual rollout outcomes. Intermediate filenames include the update count.

```sh
for expert in uniform nearest keep-nearest-open pooled; do
  uv run python -m studies.radial_bc experiments/radial-experts/paired-100.npz outputs/radial-120k "$expert" --updates 120000 --checkpoints 72000 84000 96000 108000 --resume "experiments/radial-experts/plain-bc-100-60k/$expert.training.pt"
done
```
