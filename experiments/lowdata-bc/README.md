# Low-data behavior cloning on the continuous claw

[December 8 noon results](checkins/2026-12-08-noon/README.md) cover 8,194 scored checkpoints, including both completed MLP configurations.

This OSCAR suite compares four training methods, three diffusion backbones and two capacities at 20, 50, 100, 300 and 1,000 original expert trajectories. The expert either draws right with constant probability 0.5 or 0.9, favors the B-compatible outcome with probability 0.9 or 1, or follows the continuous claw-position ramp. In every case the expert clears successfully. Expert IDs are 01, 02, 03, 04 and 05, respectively in that definition order. [Source laws](../../studies/atlas_bc/experts.py)

Three disjoint sets of 1,000 layout IDs are drawn from the archived atlas. Each smaller budget uses a nested prefix of its set. The five experts share the starting layouts, with one previously sampled expert trajectory at each layout. Within each replicate, every method and architecture receives the same originals and actor seed. The fair-expert sets and actor seeds reproduce the previous sparse study. The three replicates estimate joint variation across data draws and initialization. [Bank support and verified splice counts](bank-support.csv)

| Method | Training episodes and times | Evaluation target |
|---|---|---|
| Plain BC | Uniform original episode and uniform time | Source expert’s rightward probability at each start |
| Global upsampling | Fair side, uniform original episode with that ending, uniform time | 50% right at every start |
| Starting-state upsampling | Uniform anchor and fair side, nearest observed demonstration of that side within the blue band, uniform time | 50% right at every start |
| Donor-diverse BC | Originals plus simulator-verified splices, donor-diverse ordering, adaptive weights from generic start-state features and unlabeled deployment anchors, learned decision-focused time sampling with importance correction | 50% right at every start |

The local sampler covers all four band-and-direction groups in 56 of 75 banks. In the other 19 cases the strict target is infeasible from the observations. The separately labeled `local-supported-only` control assigns equal total mass to each observed group and evaluates the resulting actor against the original fair target. Fifteen such banks are the B specialist. All 75 banks contain both directions globally. Donor-diverse uses additional simulator replay and 65,536 unlabeled anchor layouts. The number of original expert trajectories is common across all methods. [Paired recipe comparison](../policy-adaptation/claw-round-four/results.md)

| Denoiser | Small width / parameters | Standard width / parameters |
|---|---:|---:|
| Existing two-hidden-layer MLP | 64 / 9,672 | 128 / 27,528 |
| DDPM-ACT, transformer encoder and decoder | 20 / 10,142 | 36 / 29,774 |
| Conditional temporal U-Net, one down/up stage | 12 / 9,014 | 20 / 23,662 |

The DDPM-ACT implementation uses separate initial-state, current-state and diffusion-time tokens, with one noisy token per action step. The U-Net conditions temporal convolutions with FiLM. All six actors share the same start and current observations, four-action chunk, clean-action objective, eight denoising steps and execution schedule. Each fit uses Adam at 0.0003, batches of 256, and bias-corrected exponential weight averaging with a 1,000-update half-life. Each reported checkpoint uses the averaged actor. See the [DDPM-ACT benchmark](https://github.com/ALRhub/d3il) and [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/).

Checkpoints are taken at 250, 1k, 5k, 10k, 25k and 50k updates for all budgets. The 300-demo and 1,000-demo fits also reach 100k. The 1,000-demo fits reach 200k. Intermediate optimizer and RNG state supports restart. [Previous sparse learning curves](../policy-adaptation/fair-sparse/results.md)

Each checkpoint executes 10,240 distinct held-out continuous starts for the distribution maps. The study selects the Gaussian smoothing bandwidth by held-out Brier score, with a constant surface eligible, separately for direction among clearances and clearance among all attempts in each feasible band. It fits on the full panel after selecting the bandwidth. An independent set of 192 starts receives 32 rollouts each for finite-rollout-corrected statewise error and four-candidate availability. All fits share the evaluation layouts and noise streams. Each evaluated checkpoint has 16,384 rollouts and saves raw outcomes, fitted grids, the map image and a JSON record under its fit directory.

The submission covers 1,800 policies and 11,880 scheduled checkpoint evaluations. The final collection job writes `checkpoint-scores.csv` and `completion.json` at the OSCAR run root, checking the expected results and reporting missing files. The [OSCAR receipt](launch.json) contains the exact run directory, worker and report job IDs, capacities and evaluation schedule. [Study code](../../studies/lowdata_bc/fit.py)
