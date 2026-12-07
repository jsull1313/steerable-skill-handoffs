# Sparse starting-state coverage

## Completed ordinary behavior cloning

The original experiment measured how well ordinary diffusion BC imitates an expert when demonstrations thin out or disappear. It used two full-coverage parent laws on the same 60 × 64 grid. One was 50% right at every start. The other had contiguous clusters of 60%-right and 90%-right starts in equal numbers, for 75% right overall. Each full parent supplied 1,000 episodes per start. A count mask limited how many episodes were retained from each start. Within a cell, both parents used the same seeded candidate ordering and their own eligible episodes. Thinning therefore also changed the realized side ratio at some observed starts. [Original per-side counts](../../figures/steerability/coverage-design/masked-distributions/expert-counts.npz) · [Original episode fingerprints and settings](../../outputs/sparse-bc16/design.json)

Both parents were crossed with masks **B, C, D, E, F, H, K and L**. One seed at widths 32, 128 and 384 produced 48 fits, each evaluated at 20 checkpoints through 500k updates. Every checkpoint received 32 rollouts at each of 3,840 starts. The compact atlas shows seven milestones. The final JSON includes success and noise-corrected error against the full parent law across all, observed and empty starts, as well as error against the empirical retained law where it is defined. [16-page compact atlas](../../outputs/sparse-bc16/scene-maps-compact/scene-maps.pdf) · [Final metrics](../../outputs/sparse-bc16/final-metrics.json)

The [checkpoint count archive](../../outputs/sparse-bc16/checkpoint-counts.npz) contains per-start left and right counts for all 960 checkpoints. Its axes are bank, width, update, purple position and plunger position. Failures equal 32 minus left minus right. The archive keeps the weight and trial-file hashes for each checkpoint. To rebuild it from the original run, use `python -m studies.sparse_bc.export_counts RUN DESTINATION.npz` from the repository root. [Archive exporter](../../studies/sparse_bc/export_counts.py)

For example, original K and L each removed 360 full cells and retained 1,000 demonstrations at every other start. In the width-128, 50/50-parent comparison, RMS error on the missing cells was 3.24 points for isolated holes (K) and 5.16 for square holes (L). Success at those cells was 99.93% and 99.97%. This comparison used a single fit per condition.

## Revised roster and remaining ordinary-BC fits

The active roster has **seven masks per parent**. B and E were retired. F, K and L were replaced by F3, K3 and L3. M adds scattered islands of observed starts. The temporary harder variants were design comparisons along the way. The table counts feasible starts on both purple bands combined. [Active count masks](../../figures/steerability/coverage-design/count-masks/count-masks.npz) · [Active counts by side](../../figures/steerability/coverage-design/masked-distributions/active/expert-counts.npz)

| Mask | Retained coverage | Empty starts / 3,840 | Demonstrations per parent | Ordinary BC |
| --- | --- | ---: | ---: | --- |
| C | Random counts, 10% empty and 10% full | 384 | 1,920,000 | Reuse |
| D | Positive, mostly small counts | 0 | 531,320 | Reuse |
| F3 | Smooth valleys, 60% empty | 2,304 | 960,000 | Open |
| H | Broad valleys, 25% empty | 960 | 1,632,000 | Reuse |
| K3 | Isolated holes, 10 episodes at each observed start | 668 | 31,720 | Open |
| L3 | Enlarged square holes, 10 episodes at each observed start | 668 | 31,720 | Open |
| M | 32 small islands, 1,000 episodes at each of 132 observed starts | 3,708 | 132,000 | Open |

The six parent/mask banks for C, D and H reproduce the original retained **episode IDs** byte for byte. Each has three completed widths, so 18 of the 42 active-roster fits carry forward. F3, K3, L3 and M account for the remaining **24 ordinary fits** across the two parents and three widths. The matrix records a SHA-256 digest of the sorted NumPy episode-ID file for every active bank. [Follow-up matrix](follow-up.csv) · [50/50 parent map](../../figures/steerability/coverage-design/masked-distributions/active/constant-50.png) · [Clustered parent map](../../figures/steerability/coverage-design/masked-distributions/active/mixed-60-90-clumped.png) · [Color key](../../figures/steerability/coverage-design/masked-distributions/active/color-key.png)

To continue the original comparison, use the active per-side archive as the new run’s `expert-counts.npz`. The preparation script verifies the dense cache and rollout noise, then materializes the deterministic retained IDs. Match its hashes above. Preserve the 500k budget, three widths, raw weights, original sampler, 20 evaluation checkpoints and common grid noise. In the active seven-mask order, the new mask indices are **2, 4, 5 and 6** (zero-based). The worker runs both parents and three widths for each selected index. Completed C, D and H measurements can be joined by parent, mask, width and update. [Mask generator](../../studies/imbalanced_bc/count_masks.py) · [Bank construction](../../studies/imbalanced_bc/masked_distributions.py) · [Run preparation](../../studies/sparse_bc/prepare.py) · [Worker](../../studies/sparse_bc/worker.py) · [OSCAR job](../../studies/sparse_bc/job.sh)

## Open experiment combining missing starts with a mismatched expert

The clustered parent already combines biased expert choices with nonuniform coverage. The completed sparse run trained to **imitate that expert**. The open question is whether a policy can instead learn **50/50 at every feasible start**, including the starts with no demonstrations. The 18-bank balancing suite tested locally absent sides with at least one demonstration at every start. These two completed studies provide complementary baselines. [Original sparse metrics](../../outputs/sparse-bc16/final-metrics.json) · [18-bank balancing results](../../outputs/specialist-suite18-teacher-only-seed0-v1/results)

For the combined comparison, keep each retained bank fixed across the ordinary and corrected training arms. Compare native sampling with per-start balancing and the decision-focused, weight-averaged method on demonstrated sides. A training sampler can draw only from observed episodes. Score the resulting policies at **all** feasible starts against the 50/50 target. Report placement success and conditional balance separately for cells with both sides, one side and zero episodes. Measure held-out continuous coordinates as a separate panel. The balanced parent supplies a coverage control and the clustered parent tests the change of target. No trained result is recorded here for that combined comparison.
