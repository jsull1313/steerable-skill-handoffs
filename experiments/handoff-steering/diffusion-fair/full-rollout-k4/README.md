# Four action chunks at every replan

A critic trained on full rollouts delivered the requested cube on **7,747 of 8,192 trials (94.57%)** with the selected 50/50 diffusion actor. The actor's measured native J4 was **93.75%** on the same 4,096 held-out layouts. The paired difference was **+0.81 percentage points** (95% layout-bootstrap interval **+0.32 to +1.29**). The unsteered actor delivered on 50.00%. These estimates describe one critic fit and one frozen actor.

![Executed delivery and the paired difference from J4](handoff-rates.png)

| Held-out measure | B (blue) | C (yellow) | Equal-request mean |
|---|---:|---:|---:|
| Unsteered delivery | 2,017 / 4,096 (49.24%) | 2,079 / 4,096 (50.76%) | 50.00% |
| Four chunks at every replan, executed delivery | 3,861 / 4,096 (94.26%) | 3,886 / 4,096 (94.87%) | 94.57% |
| Native J4, four complete unsteered trajectories | 93.73% | 93.78% | 93.75% |

The 95% interval for steered delivery was 94.08–95.03%. Skill A cleared on 8,170 of 8,192 steered attempts (99.73%). On 3,654 of the 4,096 layouts, the blue request and yellow request both delivered in their respective executions.

## Training and execution

The frozen Skill A is the seed-1 checkpoint at 400,000 updates, selected for per-start balance on the million-demonstration mirrored 50/50 task. Its checksum matches the paper's released fair actor. We collected 4,096 fresh ordinary rollouts. From each of 4,094 successful endpoints we ran both frozen delivery policies on separate copies. Two A timeouts gave zero delivery credit for both requests. The 37,335 visited chunks inherited their episode's observed blue and yellow delivery labels. The two-head critic trained for 650 AdamW updates with equal total sampling weight per episode.

At each live A decision, including the first one, the diffusion actor proposes four four-action chunks from the current state. The critic reads the start, current observation and candidate actions. The requested delivery head ranks the chunks before execution. The actor executes the highest-scoring chunk and replans. Only the selected actions affect the physical state. After A clears, the requested successor attempts delivery from that state.

J4 measures how often at least one of four *complete unsteered trajectories* has a compatible ending. We estimated it from all four-attempt subsets of 32 independent rollouts per test layout, with A failures retained. Live steering drew **38.10 candidate chunks per episode** on average across repeated decisions. Its proposal budget lets it exceed the whole-trajectory reference. The ideal exactly fair actor has J4 of 93.75% as well. The measured benchmark and the ideal agree to two decimal places.

The earlier full-rollout critic, trained on 1,024 trajectories, delivered on 93.36% of its smaller test panel. The training banks and test layouts differ between runs. [Earlier delivery measurements](../delivery.csv)

## Reproduce or use the critic

From the paper checkout with its successors extra installed, this command collects the bank, fits the critic, runs the control and both steered requests, estimates J4 and writes the figure and results to a new run directory.

```sh
.venv/bin/python -m studies.handoff_steering.fair_rollout_critic all outputs/fair-k4
```

The driver also accepts separate `train`, `execute`, `reference` and `report` stages. To use the trained weights with the existing rollout API, load `critic.pt` with `load_critic` from the driver. Pass it to `run_panel` as `scorer`, with `mode="every"`, `k=4`, and `task=0` for B or `task=1` for C. [Trained critic](critic.pt) · [Driver](../../../../studies/handoff_steering/fair_rollout_critic.py)

[Fixed protocol](protocol.md) · [Training record and weight hashes](training.json) · [Counts, paired intervals and source hashes](results.json) · [Training examples](training.npz) · [Unsteered trials](unsteered.npz) · [B executions](steered-B.npz) · [C executions](steered-C.npz) · [Native reference rollouts](native.npz)
