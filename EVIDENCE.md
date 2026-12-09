# Working with the paper’s evidence

The [paper](output/pdf/steerable-skills.pdf) uses three different groups of actors. Section 3 freezes the actor and scores **actual delivery** after a successor executes. Section 4 trains new actors from demonstrations and measures **native availability**. Section 5 follows a pretrained actor through adaptation. For native availability, four independent clearances from the same layout form the pool. A failed clearance misses both routes. A single layout can therefore contribute two different request outcomes.

## Frozen actors and their selectors

The [native actor archive](outputs/atlas-native-bc-20261207a) contains the five width-1,152 checkpoints, their JSON hashes, fitted surfaces, and the repeated-layout outcomes used for the native references. Training expert IDs 01, 02, 17, 03 and 04 correspond to fair, 90% right, 99% right, 90% blue-compatible and blue specialist. Their [delivery policies](studies/successors/skills) are shared.

For Table 3, each actor directory contains `labeled.npz`, `extra.npz`, `curve.npz`, and `final.npz`. These correspond to the labeled training bank, the extra classifier-assisted bank, the 384-layout curve panel and the 1,024-layout final panel. The [fair actor directory](outputs/atlas-five-steering-1152-1m-local/actor-01) includes scorer weights and the executed trials under each steering condition. To recover the first two delivery entries in Table 3, run this from the repository root after activating the environment in the [README](README.md).

```python
from pathlib import Path
import numpy as np

actor = Path("outputs/atlas-five-steering-1152-1m-local/actor-01")
for path in (actor / "final.npz", actor / "trials/final-n1024-direct-u650.npz"):
    with np.load(path) as trial:
        delivered = trial["delivered"]  # 1,024 layouts × two requested cubes
        print(f"{delivered.sum()}/{delivered.size} = {100 * delivered.mean():.2f}%")
```

This gives 49.41% and 91.41%. Figure 5 averages five scorer fits on fixed banks. Table 3 uses the original fit. The [per-seed rows](outputs/atlas-five-steering-1152-1m-local/training-seeds/per-seed.csv) retain that distinction. The [scorer driver](studies/handoff_steering/atlas_five.py) implements the training and execution rules. Use the [experiment guide](EXPERIMENTS.md#learn-a-steerer) to run other fits.

For Figure 6, [mean-delivery.csv](experiments/handoff-steering/successor-conditioning/dense-budgets/mean-delivery.csv) gives integer B/C counts for every actor, label budget and method. In the same directory, each `actor-XX-trials.npz` retains every per-request field from the corresponding cluster trials. Index `delivered`, `ending`, `a_steps`, `successor_steps` and `motor_draws` by method, budget, layout and request. The `method`, `labeled_A` and `requested_cube` arrays label the axes. For example, `delivered[0, 15].mean()` is direct steering with 16 labeled rollouts, averaged over 1,024 layouts and both requests. The `starts` array is shared across both methods and all budgets. [Original launch and evaluation seeds](experiments/handoff-steering/successor-conditioning/dense-budgets/run.json)

The [original comparison source](experiments/handoff-steering/successor-conditioning/study-source.tar.gz) contains the study code pinned by the input manifest. The [dense-budget source](experiments/handoff-steering/successor-conditioning/dense-budgets/study-source.tar.gz) records the subsequent changes for the 256-budget sweep.

The [radial experiment](experiments/radial-experts/full-rollout-steering/README.md) includes its selected actor, training bank, critic and two paired evaluation files. Sum the `actual` array in `k1.npz` or `k4.npz` to count successful requested deliveries out of 3,072. A successful clearance can leave two of the three delivery routes open.

## Learning from 50 demonstrations

Figure 7 uses five expert families, three bank/initialization pairs, and four training methods. All 60 fits are width-128 MLPs at 25,000 updates. The [low-data study](experiments/lowdata-bc/README.md) describes the other budgets and architectures. The [December 8 snapshot](experiments/lowdata-bc/checkins/2026-12-08-noon/README.md) explains how to join its scores, grids and individual rollout outcomes by evaluation path.

To inspect or reuse the exact inputs and weights for Figure 7, unpack the [50-demonstration archive](experiments/lowdata-bc/fifty-demo-banks-and-actors.tar.gz) into a scratch run directory.

```sh
mkdir -p outputs/fifty-demo
tar -xzf experiments/lowdata-bc/fifty-demo-banks-and-actors.tar.gz -C outputs/fifty-demo
```

For example, `outputs/fifty-demo/e04/banks/n50/b0/` is the first blue-specialist bank. Its `original/` arrays store observations, actions, initial descriptors, durations, sides, coordinates and source IDs. The cumulative durations delimit trajectories. `sampling.npz` gives baseline episode weights. `diverse/ledger.npz` records replay attempts. `diverse/full/` holds the accepted joins, augmented trajectories, learned focus and sampling weights. The four `fits/*/mlp-standard/ema-25000.pt` files are the actors scored for that bank. Their SHA-256 values are in [checkpoint-scores.csv](experiments/lowdata-bc/checkins/2026-12-08-noon/checkpoint-scores.csv).

To repeat training and evaluate the width-128 fits on this bank, extract the training inputs into a fresh run directory with the project environment active. Index 9 selects expert 04, 50 original demonstrations and replicate 0 in the [bank ordering](studies/lowdata_bc/design.py). The driver also fits the other scheduled checkpoints through 50,000 updates.

```sh
mkdir -p outputs/fifty-demo-refit
tar -xzf experiments/lowdata-bc/fifty-demo-banks-and-actors.tar.gz --exclude='*/fits/*' -C outputs/fifty-demo-refit
PLUNGER_RUN="$PWD/outputs/fifty-demo-refit" python -m studies.lowdata_bc.fit 9 mlp standard
```

The [bank-preparation snapshot](experiments/lowdata-bc/preparation-source.tar.gz) and the [training and reporting snapshot](experiments/lowdata-bc/training-source.tar.gz) preserve the original cluster code.

## Adapting an existing actor

The [width sweep](outputs/width-donor-curves-20261208) is the run that Appendix C locates in the companion checkout. This repo includes the design, the bank and fit receipts, and the starting and 30,000-update evaluation records for every row of [the paper’s snapshot](manuscript/data/full-draft-adaptation.csv). The snapshot contains 52 evaluations covering eight families at widths 32, 128 and 384, plus the two width-3,456 examples reported in the text. The run design also describes other configurations in the broader cluster sweep.

Each `eval-STEP-outcomes.npz` contains `xy` and `outcomes` for 24,576 distinct map starts and `repeated_xy` and `repeated_outcomes` for 256 layouts × 128 native trials. Outcomes are −1 for failure, 0 for left and 1 for right. Pair the rows within a family and width across steps to estimate the gain. The [figure generator](manuscript/full_draft_figures.py) shows the finite-rollout correction and paired layout bootstrap. For each width-32 actor in Figure 8, `source.pt`, `ema-30000.pt` and `bank.npz` also give the exact original actor, adapted actor and training bank. The fit receipts identify the other weights in the cluster run.

The [warm-start pilot](experiments/policy-adaptation/initialization-pilot) uses the mirrored claw and measures delivery as well as availability. Regenerate its summaries from the included per-seed evaluation arrays in a scratch directory.

```sh
python -m experiments.policy-adaptation.initialization_report --dest outputs/warm-start-report
```

The [continued-training study](experiments/policy-adaptation/claw-round-three/results.md) records the existing-bank and recollection arms. The [atlas training guide](studies/atlas_bc/README.md) and launch receipts describe the original million-demonstration runs for full-scale retraining. The large pretraining banks and the wider cluster sweeps remain on OSCAR. Reading the paper, checking the reported panels and rebuilding all eight figures use the files in this repository.
