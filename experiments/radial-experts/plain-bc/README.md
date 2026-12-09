# Plain diffusion BC on three-hallway Skill A

Each specialist used the 50 trajectories from its expert in the paired bank. The pooled actor used all 150 trajectories from the same 50 cursor locations. All actors use the two-outcome baseline’s episode-uniform and within-episode time-uniform sampling, masked action-chunk loss, and Adam optimizer (learning rate 0.0003, batch size 256). Each width-128 MLP received 12,000 updates. It predicts four consecutive velocity/grab actions with eight diffusion steps, conditioning on the current observation and the initial physical descriptor. Expert identity and intended outcome are hidden.

Evaluation used one training seed, a fixed disk layout, and 16 stochastic rollouts at each of 128 new uniformly sampled cursor positions. All models shared positions and noise seeds. Counts below are out of 2,048 attempts per model.

| Model | Blue | Yellow | Purple | Failed | Cleared | Nearest among clears |
|---|---:|---:|---:|---:|---:|---:|
| [uniform](uniform.pt) | 236 | 289 | 310 | 1213 | 40.8% | 31.1% |
| [nearest](nearest.pt) | 680 | 513 | 548 | 307 | 85.0% | 96.4% |
| [keep-nearest-open](keep-nearest-open.pt) | 97 | 467 | 596 | 888 | 56.6% | 3.0% |
| [pooled](pooled.pt) | 189 | 329 | 251 | 1279 | 37.5% | 39.3% |

The accompanying NPZ files contain initial cursor positions and all 16 outcomes per position. Outcome −1 means failure; 0, 1, and 2 denote blue, yellow, and purple. The JSON files give the counts and evaluation seed.

Reproduce the fits and evaluations from the checkout root.

```sh
for expert in uniform nearest keep-nearest-open pooled; do
  uv run python -m studies.radial_bc experiments/radial-experts/paired-50.npz outputs/radial-bc "$expert"
done
```
