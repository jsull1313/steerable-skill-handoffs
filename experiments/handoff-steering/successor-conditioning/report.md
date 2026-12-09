# Adapting a pretrained clearance policy to its successor

Each percentage is an actual successful chain. Both requests ran at each of 1,024 new uniform layouts with matched diffusion noise. Full-budget results average five training seeds on one fixed bank. The lower budgets use the first training seed.

| Pretrained actor | Native | Direct steerer | Classifier steerer | Goal-conditioned A | Two specialists |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fair expert | 49.51% | 92.29% | 92.33% | 49.84% | 87.33% |
| 90% right | 48.58% | 62.02% | 60.81% | 48.68% | 64.51% |
| 99% right | 48.83% | 49.65% | 49.31% | 49.20% | 49.20% |
| 90% B-compatible | 49.32% | 63.00% | 62.62% | 61.55% | 93.25% |
| B specialist | 49.07% | 48.76% | 48.66% | 49.36% | 49.35% |

With the fair checkpoint and 16 labeled A episodes, the direct steerer delivered 89.2% of requests and two specialists delivered 56.6%. Both used the same 16 B and 16 C executions. At the largest budget, the two steerers reached nearly identical delivery rates on this actor.

With the 90% B-compatible checkpoint, specialists gained 30.3 percentage points over the direct steerer at full budget. The C specialist learned from 73 successful C examples. The B-specialist checkpoint's entire training bank contained zero successful C examples, and every method remained near zero on C.

Each cell below gives **B / C delivery (%)** at 1,024 labeled rollouts. Both denominators include all requested executions.

| Pretrained actor | Direct steerer | Classifier steerer | Goal-conditioned A | Two specialists |
| --- | ---: | ---: | ---: | ---: |
| Fair expert | 92.2 / 92.4 | 92.7 / 91.9 | 50.9 / 48.8 | 86.2 / 88.4 |
| 90% right | 63.4 / 60.6 | 61.9 / 59.7 | 48.8 / 48.5 | 61.8 / 67.2 |
| 99% right | 50.5 / 48.8 | 50.3 / 48.3 | 50.1 / 48.3 | 50.4 / 48.0 |
| 90% B-compatible | 96.5 / 29.5 | 96.7 / 28.5 | 68.0 / 55.1 | 96.9 / 89.6 |
| B specialist | 97.5 / 0.0 | 97.3 / 0.0 | 98.7 / 0.0 | 98.7 / 0.0 |

![Executed delivery against labeled rollout budget](delivery-curves.png)

The dotted line shows the frozen policy on the same layouts. The final error bars show one standard deviation over fits on the same bank.

## Training experience

| Actor | Labeled A | Additional A for classifier | B runs | C runs | B successes | C successes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fair expert | 1,024 | 2,048 | 1,011 | 1,011 | 474 | 537 |
| 90% right | 1,024 | 2,048 | 994 | 994 | 514 | 480 |
| 99% right | 1,024 | 2,048 | 1,001 | 1,001 | 537 | 464 |
| 90% B-compatible | 1,024 | 2,048 | 1,015 | 1,015 | 942 | 73 |
| B specialist | 1,024 | 2,048 | 1,012 | 1,012 | 1,012 | 0 |

Every method shares the same labeled prefix for its checkpoint. After each successful clearance both successors run from copies of its endpoint. Failed A episodes receive two zero outcomes without a successor execution. The paired specialists share the bank. Offline fits, repeated seeds and nested budgets reuse episodes. Figures in the table describe the experience needed for one method. This experiment reused the paper’s saved banks, so it incurred zero new training rollouts. The 1M pretraining demonstrations per actor are common sunk costs.

For per-rollout prices cA, cB and cC, acquisition cost is A × cA + B × cB + C × cC. At each labeled budget the classifier-assisted method costs an additional 2,048 × cA. Both successor counts happen to coincide because each successful endpoint was branched twice. Their durations can differ substantially, so the CSV also records environment steps.

## Protocol

Both steerers use the paper’s 650-update recipe, with four candidates at each four-action decision. The classifier has its own 650 updates. Fine-tuning uses Adam at 0.0001, batches of 128, and 650 updates per trained model. It imitates executed chunks from successful chains, samples observed requests uniformly, then samples a successful episode and decision uniformly. Padding after a terminal action is masked. The shared actor uses two initially neutral request inputs. Each specialist starts from the same pretrained actor. A specialist with zero positive labels retains its original weights. The shared actor is still queried for both requests. Both fine-tuned methods draw one proposal per decision.

The training recipe and evaluation panel were fixed before launch. The experiment compares these offline training recipes on one recorded data collection per actor. Performance with online exploration, other fine-tuning schedules, and fresh training collections remains an open question.

## Measurements

The summary contains B and C delivery, clearance, rollout and step counts, proposal draws per request, and training wall time. For layouts where both requests cleared, it also gives the fraction whose red parking side changed with the request. The fit-level file also separates evaluation episodes and steps by skill. Training seconds exclude loading the existing banks and writing checkpoints. OSCAR CPU nodes may differ.

[Summary by actor and budget](summary.csv) · [Individual fits](by-fit.csv) · [Paired delivery differences](paired-differences.csv) · [Native control](unsteered.csv)

Pairwise intervals resample physical layouts with both requests together, after averaging the fits at that layout. They are pointwise 95% intervals conditional on these fits and banks. The spread across fits is reported separately.

[Run provenance](launch.json) · [Training and evaluation driver](../../../studies/successor_conditioning/compare.py)
