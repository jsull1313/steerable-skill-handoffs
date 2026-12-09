# Plain diffusion BC through 600,000 updates

The 50-demo policies resumed from 60,000 updates and the 100-demo policies resumed from 120,000 with their saved model, Adam, episode sampler, and diffusion RNG states. Each size includes three expert-specific clones and one pooled clone. A 50-demo pooled clone uses 150 demonstrations; a 100-demo pooled clone uses 300. The 500-demo curves come from the earlier completed run. Every point uses the same 128 held-out cursor starts, 16 paired rollout noise seeds per start, fixed disk layout, and one training seed per condition.

| Expert | 50 at 60k | 50 at 600k | 100 at 120k | 100 at 600k | 500 at 600k |
|---|---:|---:|---:|---:|---:|
| Uniform | 72.66% | 42.53% | 84.96% | 86.96% | 99.80% |
| Nearest | 89.55% | 84.08% | 93.36% | 95.12% | 99.95% |
| Keep nearest open | 89.89% | 67.72% | 91.41% | 94.24% | 99.46% |
| Pooled | 82.67% | 98.88% | 91.80% | 99.66% | 99.17% |

[Failure-halving curves](clearance-failure-halvings.png) · [All checkpoint counts](measurements.csv)

Final model files use the expert name in the [50-demo](../plain-bc-50-600k/) and [100-demo](../plain-bc-100-600k/) folders. Each corresponding NPZ gives all per-start outcomes; −1 is failure and 0, 1 and 2 are blue, yellow and purple. Each .training.pt file includes optimizer and random state.

From the paper checkout:

```sh
for expert in uniform nearest keep-nearest-open pooled; do
  uv run python -m studies.radial_bc experiments/radial-experts/paired-50.npz outputs/radial-50-600k "$expert" --updates 600000 --checkpoints 120000 180000 240000 360000 480000 --resume "experiments/radial-experts/plain-bc-60k/$expert.training.pt"
  uv run python -m studies.radial_bc experiments/radial-experts/paired-100.npz outputs/radial-100-600k "$expert" --updates 600000 --checkpoints 180000 240000 360000 480000 --resume "experiments/radial-experts/plain-bc-100-120k/$expert.training.pt"
done
```
