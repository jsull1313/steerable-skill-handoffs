# Balanced diffusion BC on the dense grid

## Decision-focused sampling

In future experiments, *decision-focused sampling* means giving extra training weight to demonstration chunks whose actions help predict the final outcome beyond what was already predictable when the chunk began. Two predictors trained on separate demonstrations from the one being scored estimate the probability of its recorded outcome. One sees the available context, and the other also sees the upcoming expert actions. The chunk score is the increase in log probability of the recorded outcome. The outcome label guides offline sampling. The deployed policy receives its usual observations.

For the balanced claw task, retain ordinary examples in the batch and use the focused portion for same-start left/right pairs, favoring chunks with high learned scores. The scoring rule is independent of the outcome names and the physical events in the task.

## Best result so far

**Decision-focused BC + EMA** is the current reference method for achieving a 50/50 split at each starting state. At 250,000 updates it had the lowest three-seed mean per-start RMS error among the four variants tested, at 1.09 percentage points on the full grid and 0.98 on held-out continuous starts. Ordinary BC scored 3.45 and 3.74 points, respectively. [Three-seed comparison](../../outputs/balanced-bc-ablation/comparison.csv)

The policy runs producing these numbers used the original hand-written chunk selector described below. In a separate offline test, the learned selector picked the same chunk in all 3,840 demonstrations from 192 held-out starts. The [later 18-bank comparison](../../experiments/README.md#learning-a-different-outcome-distribution) includes end-to-end fits with learned selection. [Detector](branch_detection.py) · [Held-out detector results](../../outputs/branch-detection/heldout.json)

## Original ablation protocol

The ordinary and decision-focused fits use the original dense-grid constant-50 view, width 128, Adam at 0.0003, batch size 256, eight denoising steps and four-action chunks. Each of the 3,840 starts contributes the original 500 successful left and 500 successful right demonstrations. The offline training data are identical across fits. Three paired seeds share initialization, corruption draws and ordinary example draws. Seed zero uses the dense study's original seeds. All policies execute the same side-blind stochastic diffusion sampler.

The sampler intervention replaces the last 64 of 256 ordinary examples with 32 same-start left/right pairs. Each example uses the existing demonstration's four-action chunk, aligned to its deployment chunk boundary, containing the first nonzero horizontal action while holding the box. Direction and existence are asserted on every trace. All other training examples are untouched. The ordinary and focused fits each maintain raw weights and an EMA copy, with a 1,000-update half-life, normalized from the first update. Comparisons therefore include ordinary/raw, ordinary/EMA, focused/raw, and focused/EMA.

Each fit runs to 250,000 updates. Checkpoints (thousands) are 2.5, 5, 10, 20, 35, 50, 75, 100, 125, 150, 175, 200, 225, 250. Fixed-budget accuracy is measured at 250k, independently of checkpoint selection. Speed uses the first of two consecutive screened checkpoints attaining both at least 99.9% success and at most 2 percentage points of corrected RMS. Curves include all checkpoints; a missing threshold is reported as unreached.

Screens use 480 stratified grid starts and 128 rollouts per start. Fresh final tests use 256 rollouts at each of 3,840 grid starts and each of 512 uniformly drawn continuous starts, with disjoint random streams for the three panels. Evaluation pairs all four policies and all training seeds using common episode noise. For each cell, squared conditional right-bias is corrected for binomial noise before averaging across starts and taking the square root. Native success and right share are reported separately. Uncertainty from fresh trials is distinct from variability over training seeds.

On OSCAR, place the study scripts in a new scratch folder next to the archived dense run. Submit train.sh with array 0–2, two CPUs and 14 GB per array task. Submit evaluate.sh screen with array 0–41, and evaluate.sh final with array 0–23 once their inputs exist. Each evaluation task uses one CPU. Raw outputs store one terminal outcome per rollout, with −1 denoting failure, 0 left, and 1 right. The four rows follow the variant order above.

Before inspecting any screening results we also selected the fixed 50k and 100k milestones for evaluation on the independent 512-start continuous panel, with the same 256 draws per start. Run intermediate.sh with array 0–23 after the 100k fits are ready. These checks measure earlier progress away from training coordinates without selecting a lucky early checkpoint.
