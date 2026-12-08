# Continuous expert imitation on OSCAR

## Current handoff training

The full method (`splice-adaptive`) uses `verified_splices.propose` offline. Its inputs are aligned observation and action arrays, episode boundaries, and one categorical ending per successful expert episode. It searches across all recorded times for alternate endings. The history descriptor, feature scaling and action comparison are shared across environments. The atlas supplies its deployment geometry to the episode sampler separately.

The training focus uses `learned_decisions.learned_anchors`. Two classifiers predict the demonstrated outcome from the initial observation, current observation and preceding action chunk. The second also sees the upcoming recorded actions. Each episode contributes its highest-gain complete chunk, using the earliest tie. Episodes sharing a start or splice lineage stay in the same fold. Each fit uses a native-frequency sample of up to 8,192 episodes plus any otherwise missing training classes. The scorer works with categorical outcomes and distinct histories. The time sampler mixes learned anchors with uniform draws and importance-corrects each loss. Short episodes and outcomes without independent support use uniform time.

`splice_replay` is the claw execution adapter. It accepts the offline ranking, records each attempted join and admits physically verified trajectories into the augmented bank. The learned focus is computed separately on the original and augmented banks. The trial writes under `learned-focus/` in its experiment root. The full method uses adaptive episode weights. The `splice-nearest` and `adaptive` arms respectively test simpler episode weights and omission of splicing.

From the checkout, set `PLUNGER_RUN` to a fresh run directory alongside the archived atlas banks. The trainer reads selected demonstrations from the sibling `atlas-native-bc-20261207a/banks/` and recorded trajectories from `continuous-balance-20261207a/paired/cache/`. Evaluation also reads the matching state-based upsampling panels from `atlas-fair-bc-20261207a/` or `atlas-fair-n10000-20261207a/`. With these inputs, the named expert entry point runs the full method. Expert IDs are 4 (B specialist), 17 (99% right) and 11 (fragmented pockets).

```sh
uv run --extra atlas python -m studies.atlas_bc.verified_trial prepare --expert 17
uv run --extra atlas python -m studies.atlas_bc.verified_trial fit --expert 17
uv run --extra atlas python -m studies.atlas_bc.verified_trial eval --expert 17
```

The [completed learned-focus comparison](../../experiments/continuous-designs/learned-focus-trial/comparison.md) contains the scores, heatmaps and fixed-bank control. The [earlier comparison](../../experiments/continuous-designs/verified-handoff-trial/results.md) records the retired handoff method for provenance.

## Plain imitation atlas

Each of the 15 expert laws in the [success-only atlas](../../experiments/continuous-designs/successful-experts.png) supplies one million successful training trajectories. The verified OSCAR source bank contains a native left and right trajectory at each of one million independently sampled continuous resets. The two blue bands have equal mass, claw position is independent, and yellow mirrors blue. For each expert and reset, draw one Bernoulli outcome using its exact atlas probability and select the corresponding recorded trajectory. Both widths see that same selected bank. The fifteen banks share starts and may share individual demonstrations.

The two fits have one initialization seed per width. They use ordinary diffusion behavior cloning, with the mirrored environment's 33 observed and 30 initial features. Sample episodes uniformly and then a time uniformly within each episode. Train four-action chunks with eight denoising steps, batch size 256, and Adam at 0.0003. Direction labels and probabilities serve bank construction and scoring only. Use raw model weights for both widths. Width 32 saves 1k, 10k and 50k updates. Width 1,152 also saves 250k, 500k and 1M. Restart snapshots include optimizer and both random streams.

Only the final checkpoint at each width is queued for evaluation. Each model executes one stochastic trajectory at each of 131,072 fresh continuous uniform starts. The outcome scatter includes failures. Separately within each band, fit the right share among clearances and clearance among all attempts with Gaussian kernel smoothing on a 128 × 256 mesh. Select each bandwidth by Brier score on a fixed 20% validation subset, with a constant surface also eligible, then refit on all outcomes. The analytic expert surface is plotted alongside. Mesh coordinates, probabilities, validation split, and chosen bandwidths are saved. A second disjoint panel of 512 fresh uniform layouts × 256 independent trajectories measures noise-corrected RMS error to the expert and four-candidate availability directly. All models share both evaluation panels and noise streams. A comparison of the two final models changes both width and training duration.

## Atlas run files

The frozen run contains `source.sha256`, `jobs.json`, `banks/ready.json`, `fits/expert-ID-wWIDTH/` and `evaluation/expert-ID-wWIDTH/uSTEP/`. Within each evaluation directory, `rollouts-and-surfaces.png` shows the comparison, `results.json` reports metrics, and `surfaces.npz` holds both fitted fields. The `surface.zip` and `repeated.zip` archives contain start coordinates, per-rollout outcomes and durations, executed action sequences and terminal observations. Failures are −1, left is 0 and right is 1.

To evaluate another saved checkpoint from the frozen OSCAR run, submit the `evaluate` job for the relevant **array index**, width, and exact step. The array indices 0–14 correspond to atlas IDs 01, 02, 17, 03, 04, 05, 13, 10, 11, 12, 16, 18, 19, 20 and 21. For example, this command evaluates the 250k checkpoint of Fine speckles A at width 1,152.

```sh
sbatch -p batch -c1 --mem=5G -t 10:00:00 --array=11 -o 'logs/manual-%A_%a.log' source/studies/atlas_bc/job.sh evaluate 1152 250000
```

## Historical state-based upsampling control

The paired width-128 study uses the same million selected episodes for each source law. Each update samples a uniform continuous anchor and fair side implicitly through exact clipped Voronoi areas. Within each blue band and direction, an episode receives probability proportional to the area for which its recorded start is nearest, using coordinates scaled to a unit square. It supplies its original observations, actions, and starting state. Each represented band–direction group normally gets 25% of the mass. For the B specialist (#04), only two groups exist. Its separately labeled control conditions on supported requests and assigns 50% to each available group. The fair target is still used for its evaluation.

The historical control trained the continuous nearest-direction BC recipe for 200,000 optimizer updates, using seed 0. In each batch of 256, 192 examples take a uniform time from their sampled episode and 64 use the aligned action chunk containing the first loaded horizontal move. Evaluate raw and EMA weights (1,000-update half-life) from that same final update using identical held-out layouts and diffusion noise. Each variant gets the atlas surface panel and independent repeated panel described above. The primary score is the per-start RMS of rightward frequency among clearances about 0.5, in percentage points, corrected for finite rollout counts. The per-bank support records also report nearest-demonstration transport and effective sample size.

The [OSCAR receipt](../../experiments/continuous-designs/fair-bc-launch.json) gives the exact run root and jobs. The OSCAR driver is `python3 source/studies/atlas_bc/submit.py --fair` inside that run. Each per-expert evaluation contains both maps, saved rollout traces and its model hash. Render the local comparison by running `python -m studies.atlas_bc.fair_report RUN` on the collected summary and evaluation artifacts.

For a fresh cluster run, place a checkout in the run directory as `source/` and install the locked environment there. Set `PLUNGER_PAIRED_BANK` to the paired bank directory containing `cache/`, `sources.json`, and `original-right.npy`. For the fair study, set `PLUNGER_ATLAS_SOURCE` to the plain run directory containing its selected banks. Use separate Slurm submission directories for the plain and fair runs. A frozen run can keep its source manifest alongside the checkout. The launch receipts identify the original jobs and source snapshots.
