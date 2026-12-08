# Which reachable endings does splice search miss?

On six small held-out claw banks with demonstration directions assigned randomly and balanced within each bank, the current matcher found 94 of 96 missing endings at the four-episode replay budget. With the demonstrated direction determined by the starting claw side, the same matcher found 79 of 96 at that budget. It found 31 of the 82 reachable navigation endings at that budget. A search mixing several observation views found 96 and 45. Learning to order that same candidate pool from separately collected replay outcomes found 96 and 58. A separate graph search verified 12 navigation routes that were impossible with any single donor suffix in the tested banks.

## One-switch feasibility

Each bank contains 16 distinct recipient layouts with one successful demonstration per layout. Eight demonstrations finish on each side. For every recipient, enumerate every donor with the opposite recorded ending and independently vary both cuts across **all primitive action boundaries before an action**. Recipient prefixes can be empty and donor suffixes must be nonempty. Execute from the recipient reset until termination, the end of the last donor action, or the task deadline. Count a hit only if the environment returns the requested ending. An observed ending refers to the task outcome (left/right clearance or exit). Differences in final coordinates within an ending are outside this objective.

| Held-out task | Starts | Candidate joins replayed | Joins reaching target | Starts with a reachable target | Replay steps |
|---|---:|---:|---:|---:|---:|
| Mirrored claw | 96 | 825,250 | 57,238 | 96 | 26,896,592 |
| Two-exit navigation | 96 | 37,934 | 3,676 | 82 | 240,764 |

The claw uses 96 distinct layouts in their original order from the archived expert test panel and fresh trajectories from the repository expert. The panel contains repeated layouts, so the generator selects the first occurrence of each layout before making banks. The navigation task uses Gymnasium's deterministic FrozenLake transitions on 7-by-7 grids, two fixed exit cells, six randomly located holes, and a varying start. Demonstrations are randomized shortest paths to the specified exit. Banks include only layouts where both exits are physically accessible in the native environment. The agent observes its row, column, elapsed steps and sorted hole coordinates. The action is one-hot and each exit is absorbing. Each bank has independent layouts and demonstrations.

## Search under a replay budget

Counts below are starts whose alternate ending was actually found. Each recipient has at most six attempts and a replay-step allowance of 1, 2, 4 or 8 times the length of its recorded demonstration. Reset and replay the prefix on each attempt. Stop at the first verified hit. An attempt cut short by budget contributes its consumed steps and earns no hit. All rules receive the same maximum per recipient. Early success can reduce actual spending. Report the random baseline as the mean over 32 random orders per query.

| Rule | Claw 1× | 2× | 4× | 8× | Navigation 1× | 2× | 4× | 8× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Current full-history score | 49 | 92 | 94 | 94 | 9 | 17 | 31 | 39 |
| Current observation with action-difference score | 10 | 26 | 40 | 50 | 8 | 21 | 32 | 35 |
| Multiple views | 49 | 92 | 96 | 96 | 9 | 26 | 45 | 49 |
| Learned ordering of the multiple-view pool | 26 | 96 | 96 | 96 | 13 | 44 | 58 | 65 |
| Uniform random | 3.7 | 10.6 | 23.1 | 35.6 | 3.8 | 12.4 | 24.3 | 32.0 |

The full-history row calls the repository's production proposal function, with every recipient included. The observation row drops the past from the descriptor but retains the 16-neighbor shortlist and the next-action difference score. Both indices scale coordinates by their demonstration standard deviations.

The multiple-view rule interleaves full-history fork scores, plain current-observation distances, and distances in three seeded random half-subsets of varying observation coordinates. Plain-distance views also admit donors with matching immediate actions. It deduplicates proposals and retains up to 128 per recipient. Within this pool, 96 claw and 76 navigation starts have at least one working join. In a follow-up ablation, dropping all three random masks while keeping the two unmasked searches yielded 96 claw and 37 navigation recoveries at 4×, compared with 96 and 45 with the masks. Masks change which candidates are nominated and their order. These numbers do not identify any particular feature as dispensable.

The learned rule orders the same pool by predicted success. A separate small neural classifier per environment uses the recipient observation, observation and history differences, donor displacement and action summaries, and cut times. Training used four separate 16-start banks per task and a mixture of random and retrieval-based attempts. The supervised signal is whether the actual recipient replay attained the alternate ending. Claw training used 3,067 attempts and 92,665 steps. Navigation training used 2,959 attempts and 16,834 steps. These are additional up-front costs. The one-switch search was never given the exhaustive held-out labels. The 1× budget sometimes cannot finish even a correct first guess. In the claw, all 96 first choices of the learned ranker would work if allowed to finish.

The full-history and observation-only rules use separate neighbor trees. Equal-distance ties can produce different candidates, particularly for the discrete navigation observations. Each task uses one source policy, one training fit and six small evaluation banks. This audit measures trajectory acquisition. Policy learning on the verified additions was outside the run.

## When the expert always clears toward the starting claw side

The original one-switch audit shuffled eight left and eight right directions within each 16-layout bank, independently of the starting claw position. For a paired follow-up, each of the same 96 layouts received a successful demonstration that went left when the claw started left of center and right when it started right. Layouts, bank membership, expert random draws, matching procedure, and budget rules were held fixed. Changing the side rule also changes which trajectories can donate an opposite-ending continuation. Each query could draw donors only from its own bank.

| Direction rule | Tested starts | Verified by exhaustive search | Found by matcher at 4× | Found if all six ranked attempts finish |
|---|---:|---:|---:|---:|
| Shuffled directions | 96 | 96 | 94 | 94 |
| Starting claw side | 96 | 96 | 79 | 83 |

The midpoint audit replayed 791,240 eligible joins. In 13 starts all six ranked attempts missed the alternate ending. In four more a successful proposal was on the list but exceeded the cumulative 4× budget. In bank 5, recipient 5 started with the claw at +0.619 and demonstrated a right clearance. There were 727 replay-verified left joins among 12,506 candidates for that recipient. The six ranked joins yielded zero left clearances. All reported best-six attempts and one viable route per start were cross-checked by native scalar replay. This is a comparison on a small mirrored-claw bank with one demonstration per layout. The older midpoint experiment used 3,840 grid starts, 1,000 demonstrations per start, a different splicer and a separate policy evaluation.

[Follow-up results by recipient](midpoint.json) · [Reproduction script](midpoint.py)

## Aligning on completed pickup

On the 96-layout midpoint panel, we cut both demonstrations immediately before the first action for which the red box was held and the pickup cycle was finished. We replayed every opposite-ending donor from the same bank at that cut. All 750 donor–recipient pairs achieved the requested ending in the native simulator. On the 13 starts where all six current proposals failed, all 78 proposed pairs had both cuts before pickup completion. Every one of those same donors worked when both cuts moved to completed pickup. This comparison holds donor identity fixed. [Native replay results](pickup-midpoint.json) · [Script](pickup_midpoint.py)

We also tested all 1,755 targeted layouts where the archived grid experiment accepted zero splices. We used the original plunger simulator and the original grid generator's seeds to reconstruct all eight previously selected recipient demonstrations at each such layout. The donor was always replicate zero at the reflected initial plunger coordinate with the same purple-box position, which is an allowed opposite-side demonstration under the midpoint mask. We replayed the original recipient actions through completed pickup, verified the observation against the regenerated demonstration, and executed the donor's recorded remaining actions. All **14,040 of 14,040** recipient demonstrations reached the opposite ending. This establishes existence for every tested prefix. The grid check changed both the cutting and donor-selection rules. The 96-layout comparison above isolates the cut change for the same shortlisted donors. [Original-grid results](pickup-grid.json) · [Reproduction script](pickup_grid.py)

## Why the six proposals missed pickup

We traced the default matcher on the 13 midpoint starts where its first six proposals all failed. For every start, at least one completed-pickup pair was among the 16-neighbor retrievals and had different next actions. The highest-ranked such pair placed between 7th and 67th after scoring. In every case that pickup pair had a smaller standardized history distance than the first-ranked pair. The first-ranked pair won because its next commands differed more. All 13 first-ranked pairs differed in the pickup command as well as horizontal movement. At the aligned cut the commands agreed on the vertical control and moved horizontally in opposite directions. In bank 5, recipient 5, all six attempts used recipient step 21. Pickup completed at step 25 and the first aligned pair ranked 10th.

The table gives distinct starts reaching the missing ending within six attempts and the 4× step budget. Each panel contains 96 starts. The same set of opposite-ending donors, retrievals, nonzero next-action-difference filter and exact-match preference are available to the first three rules. The distance ranking uses standardized history distance, with the original ranking breaking exact ties. The alternating rule interleaves the two lists, skips duplicate proposals and keeps the original budget. A further diagnostic requiring distinct sixths of the recipient timeline reached 95, 94 and 24 respectively.

| Ranking | Midpoint claw | Shuffled claw | Two-exit navigation |
|---|---:|---:|---:|
| Original score | 79 | 94 | 31 |
| Rank by history distance after filtering | 96 | 78 | 29 |
| Alternate original and distance rankings | 96 | 96 | 32 |
| Several retrieval views, rank by predicted replay success | 96 | 96 | 58 |

These are exploratory comparisons on existing panels. The alternating rule was tried after inspecting the two component rankings. At 8× the navigation step allowance, the alternating rule reached 35 starts versus 39 for the original score. The learned approach requires up-front training replays. On the midpoint panel its classifier was fit on the separate shuffled-claw training banks, with no midpoint pickup labels. Each navigation method used the navigation representation and the learned navigation model was fit separately. Across all time budgets and every query, the first six entries from our full ranking reproduced the production shortlist. [Cut ranks and full budget curves](cut-ranking.json) · [Audit script](cut_ranking.py)

## How graph search changes feasibility

For the 14 navigation starts missing a target-ending one-switch route, the second search follows a recipient prefix, a nonempty contiguous segment of another demonstration, then a suffix of a third demonstration. The middle segment can come from either ending. A graph node contains the current cell in the **recipient's map**. Nodes at the same cell with the same remaining donor choices have identical futures under these deterministic, time-independent dynamics. Candidate actions advance that cell under the exact Gymnasium transition table. Each reported witness also passes step-by-step native replay from the original reset.

| Allowed construction | Navigation starts with verified routes out of 96 |
|---|---:|
| One switch, donor recorded the desired ending | 82 |
| One switch, final donor may have either recorded ending | 83 |
| Up to two switches, final donor recorded the desired ending | 94 |
| Up to two switches, final donor may have either recorded ending | 95 |

All 12 additional witnesses in the target-ending two-switch search used nonempty original prefixes. None of those 12 starts had a working one-switch route even if the donor-ending filter was removed. In 8 of the 12 saved witnesses the middle demonstration originally ended on the recipient's original side. One other start became solvable by using a single donor that originally ended on the opposite side from the requested target. One start remained unresolved even with three distinct trajectories and either ending allowed for the final donor. The navigator's two-switch calculation is a feasibility diagnostic with exact transition access and a separate search budget. These counts do not measure how many routes a learned graph search would find under the six-attempt allowance.

![Recorded and composed paths on the same navigation layout](verified-route.png)

In this example the recorded route reaches the right exit. After the first action, a middle segment from a second right-exit demonstration and a final segment from a left-exit demonstration reach the left exit. The gray cells are terminal holes. Bank 3, recipient 1.

## Reproduce and inspect

From the paper checkout, using its existing Python environment:

```sh
uv run --no-sync python experiments/splice-search-audit/run.py
uv run --no-sync python experiments/splice-search-audit/midpoint.py
uv run --no-sync python experiments/splice-search-audit/pickup_midpoint.py
uv run --no-sync python experiments/splice-search-audit/cut_ranking.py
uv run --no-sync python experiments/splice-search-audit/two_switch.py
uv run --no-sync python experiments/splice-search-audit/diagnostics.py
```

For the original-grid pickup check, run `experiments/splice-search-audit/pickup_grid.py` with the original `plunger-behavior-cloning` checkout's interpreter and supply that checkout's path as its argument.

[Aggregate budgets and results](summary.json) · [Claw query results](claw-queries.json) · [Navigation query results](lake-queries.json) · [Two-switch witnesses](two-switch.json) · [Mask ablation](unmasked.json)

Each task's six compressed bank files retain its observations, actions, layouts, episode bounds, labels, ordered proposals, and the outcome and cost of every attempted join. For a given recipient, candidate ID equals recipient cut times the number of eligible donor frames plus the index among those frames in original bank order. Outcome values are −1 for no successful ending, 0 for left and 1 for right. As a parity check, 288 claw and 274 navigation outcome-and-cost entries were independently replayed in their native scalar environments. All agreed.
