# Donor-diverse behavior cloning from sparse fair demonstrations

With 300 original demonstrations, the final unsteered actor reached 93.58% mean four-rollout availability, compared with 93.62% with 1,000. At 100 and 50 demonstrations the timing of the checkpoint mattered. Earlier checkpoints improved J₄ on a fresh panel in all three fits at each of those budgets.

![Original sparse samples, final direction among clears and final clearance probability](final-distributions-bank-1.png)

The figure shows the first preassigned replicate. Blue and red dots are actual expert endpoints, plotted at their starting blue-block and claw positions. The generating expert always cleared and drew its direction with a fair coin at every start. The learned direction is conditional on successful clearance. All attempts enter the clearance surface. The maps use Gaussian smoothing separately in each valid band, with a bandwidth of 6% of each axis span.

## Independent final evaluation

The four-sample ceiling is 93.75%. Each row averages three separately trained actors. The checkpoint duration was chosen per budget by the highest mean J₄ on the training-curve evaluation panel, with earlier updates breaking ties. Both the chosen duration and 200,000 updates were then scored on the same independent final panel.

| Original demonstrations | Final J₄ [range across three fits] | Final clearance | Final statewise balance error, RMS pp | Selected update | Selected J₄ | Selected clearance | Selected balance error, RMS pp |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 93.62% [93.60%, 93.64%] | 99.89% | 2.65 | 200,000 | 93.62% | 99.89% | 2.65 |
| 300 | 93.58% [93.57%, 93.59%] | 99.92% | 3.10 | 100,000 | 93.54% | 99.87% | 3.40 |
| 100 | 92.26% [92.14%, 92.42%] | 99.44% | 9.33 | 50,000 | 93.31% | 99.36% | 4.07 |
| 50 | 90.25% [88.90%, 91.14%] | 97.46% | 13.16 | 25,000 | 92.07% | 96.97% | 6.61 |

The RMS column measures deviation of the rightward share among clears from one half across starting states. Each fit corrects its squared error for finite rollout noise before taking the root. At 50 demonstrations the 200k policy was 48.57% right overall but 13.16 points off the target in statewise RMS. At the selected 25k checkpoint that error was 6.61 points, even though mean clearance was slightly lower. Aggregate balance and clearance alone would hide much of the change. At 300 demonstrations the 100k and 200k validation scores differed by less than 0.01 points, and 200k was 0.04 points ahead on confirmation.

## Checkpoints during training

Mean unsteered J₄ on the common training-curve panel. The independent final-panel numbers above can differ slightly.

| Demonstrations | 250 | 1k | 5k | 25k | 50k | 100k | 200k updates |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 5.34% | 79.00% | 91.85% | 93.56% | 93.58% | 93.57% | 93.60% |
| 300 | 6.37% | 79.42% | 91.71% | 93.57% | 93.58% | 93.60% | 93.60% |
| 100 | 9.66% | 77.33% | 91.29% | 93.18% | 93.37% | 92.88% | 91.97% |
| 50 | 8.14% | 77.22% | 91.35% | 92.15% | 91.61% | 91.67% | 89.71% |

The large initial jump reflects learning to clear the block. Across budgets, clearance rose from 2.9–5.5% at 250 updates to 87.7–90.6% at 1,000 and 98.9–99.3% at 5,000 (rounded). At smaller budgets further updates could still make the policy more directionally uneven.

[Direction through training](training-direction-bank-1.png) · [Clearance through training](training-clearance-bank-1.png) · [All actor weights, per-start counts, original sample locations and nine figure sheets](learned-distribution-checkpoints.zip)

## Sampling, splices and evaluation

The three 1,000-layout banks were sampled without replacement from the archived fair expert. Within each, the 50, 100 and 300 sets were nested prefixes. The replicates used disjoint layouts and different actor seeds (20, 21 and 22). Within a replicate all four budgets used the same actor seed. The 50-demo banks contained 26, 22 and 27 rightward demonstrations. Training used only expert trajectories in the stated subset plus verified recombinations of those trajectories. Splicing used simulator interactions and 65,536 unlabeled deployment starts supplied the generic weighting anchors.

For the 50-demo runs, replay verified an additional opposite ending at 48, 46 and 41 of the original starts. The 100-demo runs accepted 94, 90 and 85 splices. Thus the budget in the table counts original expert trajectories. A comparison with unaugmented BC would be needed to attribute an improvement specifically to splicing.

Every fit used the same width-128 unconditioned diffusion architecture, generic state weights, learned decision focus, donor-diverse ordering and EMA. The replay cap followed the preceding matched-budget protocol. Checkpoints were evaluated on 256 shared uniform starts × 96 unsteered rollouts. Confirmation used 512 different uniform starts × 256 rollouts. The summary averages J₄ across starts within each fit and then across fits. The number of demonstrations and data-dependent splice work both vary across budgets. Three replicates in this environment give an empirical comparison.

[Metrics for all fits](metrics.json) · [OSCAR job receipt](launch-receipt.json)
