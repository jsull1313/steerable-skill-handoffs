# Uniform continuous starts on OSCAR

This run trains one side-masked diffusion behavior-cloning policy for each of the 24 combinations of target right probability (50% or 90%), demonstration count (480, 4,800, 48,000 or 480,000), and hidden width (32, 128 or 384). Within each target distribution, the smaller datasets are nested prefixes of the largest verified demonstration bank. Each fit draws episodes uniformly from its own dataset. The optimizer, batch size and seed settings are shared across fits. Training resumes from the optimizer and random-number states when crossing Slurm stages.

All fits save weights at 1,000, 5,000, 10,000, 20,000, 50,000, 100,000, 150,000 and 200,000 optimizer steps. The OSCAR run directory is `/oscar/scratch/jsulli41/plunger-bc/continuous-uniform-200k-20261206a`. Its `jobs.json` records the Slurm IDs, `fits/` holds the weights, and `evaluation/` holds the trajectories.

## Evaluation design

Every checkpoint sees 65,536 independent continuous starts. The purple-box center is uniform over the two supported bands [−0.95, −0.32] and [0.32, 0.95]. The plunger center is independently uniform over [−0.93, 0.93]. The evaluation rejects duplicates and exact matches with either demonstration bank. Each checkpoint executes one stochastic rollout from each start. All 192 checkpoints share the same ordered starts and the same diffusion noise stream for each corresponding rollout. This pairs comparisons between models and between training steps. The realized left/right split is an output of the policy.

## Using the results

All 24 fits and 192 checkpoint evaluations are complete. This checkout includes the [compact results](../../outputs/continuous-uniform-200k), with 12,582,912 trials. The same files were written under `results/` on OSCAR.

- `checkpoint-scores.csv` contains one row per checkpoint. The counts of left, right and failed rollouts sum to 65,536. The success rate uses all rollouts. The right share uses successful rollouts.
- `continuous-rollout-outcomes.npz` contains the exact continuous starts and the information needed to fit spatial probability surfaces. The columns of `starts` are purple-box and plunger center. The axes of `outcomes` and `durations` are fit, checkpoint, and starting point. Select a fit using the aligned `right_percent`, `demonstrations` and `width` arrays and a checkpoint using `updates`. Outcomes are 0 for left, 1 for right, and −1 for failure. Durations are executed environment steps.
- `complete.json` records artifact hashes and totals after checking every checkpoint and trajectory archive.

Full action traces are in `evaluation/right{rate}-n{demonstrations}-w{width}/u{updates}.zip`. Each archive contains the ordered starts, durations, outcomes, terminal observations and executed actions. Within each batch of up to 512 starts, actions are concatenated in start order and can be split at cumulative durations. Every neighboring JSON receipt records the hashes of the weights, evaluation starts and trajectory archive.

## Fitting the checkpoint direction surfaces

The surface figures estimate the probability of a right placement conditional on success at continuous purple and plunger positions. Each checkpoint uses a reproducible 80/20 split of the same starting positions (52,429 fit, 13,107 held out, before removing failures). The two feasible purple bands have separate binomial tensor-product fits. Each uses cubic regression splines of marginal dimensions 8 and 9 with empirical marginal knots and fREML smoothing from mgcv. If only one direction occurs in a band's fitting sample, its surface is the observed constant. Per-band successful and failed counts and holdout Brier scores are in `fit-scores.csv`.

The figures and fits are under `outputs/continuous-uniform-200k/surface-fits/`. In `checkpoint-surfaces.npz`, the four axes of `p_right_given_success` are checkpoint, purple band (negative then positive), plunger coordinate and purple coordinate. The checkpoint index fields are `right_percent`, `demonstrations`, `width` and `updates`. Values are model predictions on plotting coordinates. All fits use the original continuous rollout coordinates. The six-page PDF shows eight checkpoints for each budget on every page.

The compact R file retains the fitted basis and coefficients for predictions between plotted coordinates. This example evaluates a width-384 checkpoint trained on 480,000 demonstrations from the 50% right target.

```r
models <- readRDS("outputs/continuous-uniform-200k/surface-fits/checkpoint-models.rds")
fit <- models[["right50-n480000-w384-u200000"]][["positive"]]
points <- data.frame(x=c(0.34, 0.61), y=c(0.25, -0.49))
if (!is.null(fit$constant)) {
    rep(fit$constant, nrow(points))
} else {
    plogis(fit$intercept + drop(mgcv::PredictMat(fit$smooth, points) %*% fit$beta))
}
```

To reproduce the fits from the checkout root, run the following with R and mgcv installed. A temporary work directory keeps the original coordinates and intermediate fits together.

```sh
run=outputs/continuous-uniform-200k
out="$run/surface-fits"
work=$(mktemp -d)
mkdir -p "$out"
.venv/bin/python studies/continuous_uniform/prepare_surfaces.py "$run" "$work"
Rscript studies/continuous_uniform/fit_surfaces.R "$work" "$out" 7
.venv/bin/python studies/continuous_uniform/plot_surfaces.py "$work" "$out"
```
