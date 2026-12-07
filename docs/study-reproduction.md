# Reproduce the studies

Start in a fresh checkout. The tests, manuscript figures, final atlases and compact rollout measurements work directly from Git. The release adds training demonstrations and model weights. The cluster studies used much larger working directories for caches, restart states and full action histories.

```sh
git clone https://github.com/jsull1313/steerable-skill-handoffs.git
cd steerable-skill-handoffs
uv sync --locked
uv run pytest -q
uv run plunger-bc verify
uv run python studies/verify_archives.py
uv run python manuscript/make_figures.py
```

## Run the environment or inspect a result

| What to reproduce | Entry point |
| --- | --- |
| Mirrored resets and two red clearances | `uv run plunger-bc mirrored-starts` and `uv run plunger-bc demo --mirrored`. Use `begin_handoff("B")` or `begin_handoff("C")` after A succeeds. [Environment API](environment.md) |
| Shared-start handoff matrix and analytical plots | `uv run python manuscript/make_figures.py`. The script checks pickup, collision and successor success and renders PNGs into the manuscript. [Source](../manuscript/make_figures.py) |
| Original split/pattern figures | `uv run plunger-bc figures all`. Exact benchmark data selections, training commands and replay commands are in the [original benchmark guide](reproduction.md). |
| Dense-grid atlas from compact counts | `uv run python studies/dense_grid/scene_maps.py outputs/dense-grid/final-snapshot outputs/recreated/dense`. The renderer uses Poppler. [Finished atlas](../outputs/dense-grid/final-figures/scene-maps.pdf) |
| Continuous policy surfaces from the 12.58M archived trials | Fit the separate bands in R with mgcv and render with Python. The [three commands and prediction example](../studies/continuous_uniform/README.md#fitting-the-checkpoint-direction-surfaces) start from the NPZ in Git. |
| Soft rings 256-repeat confirmation | After unpacking the original weights, run `uv run python experiments/surface-checks/soft-rings-precision/evaluate.py --check-only` to check the original stream. Omit the flag to regenerate all 245,760 fresh outcomes. The [analysis directory](../experiments/surface-checks/soft-rings-precision) includes the frozen count table, fitted surfaces, R fit and final plot code. |
| Local adaptation of existing weights | Download and unpack the original checkpoints. `uv run python studies/local_balance/sweep.py --which factorial --end 512 --mode rarity` runs the 210 spatial-pattern checkpoints and grid evaluations. The [adaptation report](../studies/local_balance/RESULTS.md) describes the distinct interventions, selectors and confirmation panels. |
| Analytical continuous mask designs | `uv run python experiments/continuous-designs/paired_designs.py` audits the three paired designs and draws the figures. [Source and diagrams](../experiments/continuous-designs) |

## Download demonstrations and checkpoints

Sign in to GitHub with an account that can read this private repository. The following commands fetch only the assets needed for the original 960-start grid. The unpacker checks their hashes and extracts the 228 weights. The last command repeats the red/yellow overlap audit directly on the released demonstrations.

```sh
repo=jsull1313/steerable-skill-handoffs
gh release download v0.1.0 -R "$repo" -D artifacts \
  -p expert-trajectories.zip -p policy-checkpoints.zip
uv run plunger-bc unpack
uv run python studies/mirrored_audit.py artifacts/expert-trajectories.zip
```

The larger continuous-start banks and weights are separate assets:

```sh
gh release download v0.1.0 -R "$repo" -D artifacts/continuous-uniform-v1 -p 'right*.zip'
gh release download v0.1.0 -R "$repo" -D artifacts -p continuous-checkpoints.tar.gz
tar -xzf artifacts/continuous-checkpoints.tar.gz
```

The tar archive restores `outputs/continuous-uniform-200k/fits/<fit>/u<step>.pt` and neighboring JSON receipts. Each bank has its own episode count, sampling law and SHA-256 in the [bank manifest](../artifacts/continuous-uniform-v1/verification.json). The [score table](../outputs/continuous-uniform-200k/checkpoint-scores.csv) ties each of the 192 weight digests to its evaluation.

For the larger grid studies, the [final-weight inventory](../experiments/final-checkpoints.csv) maps each weight path and digest to a release asset. The dense release covers **every distribution and width at one million updates**. The sparse release covers all 48 original fits at 500k. The precision-inputs bundle supplies the intermediate checkpoints used in the balanced and rare-placement confirmations. The balancing bundle contains raw and EMA final weights from the balanced and imbalanced ablations, available 18-bank methods, specialists and their students. Equivalent 18-bank methods and reused controls share weights across runs. Their mapping is in the [training matrix](../studies/coverage_suite/run-matrix.csv).

Grid weight archives unpack into the original sibling run directories. For example, from the repository root:

```sh
gh release download v0.1.0 -R "$repo" -D artifacts -p sparse-finals.tar.gz
mkdir -p outputs/oscar
tar -xzf artifacts/sparse-finals.tar.gz -C outputs/oscar
```

Each grid archive also contains a per-weight JSON digest list at its root. To retain multiple such lists, extract each list into an asset-specific folder, or use the consolidated CSV above. To verify an entire release in a single download directory, run `gh release download v0.1.0 -R "$repo" -D downloads` followed by `(cd downloads && shasum -a 256 -c SHA256SUMS)`. The [same digests are versioned here](../experiments/download-checksums.sha256).

## Reconstruct the cluster studies

The readable current sources are grouped by study under [studies](../studies). We also included the [frozen cluster sources and layout](../studies/frozen-cluster-source.tar.gz). This small tarball restores the worker scripts, versions of shared modules used by particular runs, bank/count definitions and source receipts in their original relative paths. The dense run supplies several other runs’ training cache. Keep the extracted directories next to each other. Use a fresh project environment on the compute machine.

```sh
mkdir -p outputs/oscar
tar -xzf studies/frozen-cluster-source.tar.gz -C outputs/oscar
export PLUNGER_RUN="$PWD/outputs/oscar/dense-20261206a"
export PYTHONPATH="$PLUNGER_RUN/source/src:$PLUNGER_RUN/source/studies/dense_grid"
(cd "$PLUNGER_RUN/source" && uv sync --locked)
(cd "$PLUNGER_RUN" && shasum -a 256 -c source.sha256)
```

The archived Slurm wrappers contain OSCAR’s partition names and, in some cases, absolute scratch or CUDA-interpreter paths. Set those to your cluster’s equivalents before submission, or invoke their Python workers directly. Preserve the historical simulator in the frozen source tree when recreating historical fits. For the wide CUDA jobs the original worker needs a CUDA-enabled PyTorch environment. The locked benchmark environment uses CPU PyTorch on Linux.

| Study | Inputs and execution order |
| --- | --- |
| **Dense 60 × 64 baseline** | From the dense run, use its Python and `source/studies/dense_grid/data_stage.py pilot`, then `collect ROW` for rows 0–59, then `merge`. Run `worker.py noise`, then `worker.py stage NODE_DIR` before `worker.py cpu NPROCS NODE_DIR` and the wide GPU shards. The control script coordinates jobs and completion. `report.py` verifies checkpoint/outcome pairs and builds the result tables. [Design and scheduling](../studies/dense_grid/README.md) |
| **High-precision confirmation** | The balanced 250k checkpoint uses the dense [precision worker](../studies/dense_grid/balance_precision.py) and [summary](../studies/dense_grid/balance_precision_summary.py). For the two completed 960-start rare-placement runs, restore or regenerate the nine required checkpoints at width 128 or 384. Run the eight `small_grid.sh` shards per width and `small_grid_report.py`. [Seeds, repeats and staging](../studies/rare_placements/README.md) |
| **Balanced control** | In `bc-ema-decision-v1`, run `train.py CACHE fits prepare 0` to index decision chunks, then `train.py CACHE fits METHOD SEED` for ordinary/focus and seeds 0–2. The evaluation wrappers define the final and intermediate panels. [Protocol and budgets](../studies/balanced_bc/PROTOCOL.md) |
| **60/40, 90/10 and 99/1** | The sibling runs reuse the dense cache. The [job script](../studies/imbalanced_bc/job.sh) dispatches anchors, fits, evaluation and summary. For 60/40 and 90/10, build four anchor tasks and run all 15 method/seed fit indices. For 99/1, use its `rare` argument and the [rare-bank driver](../studies/imbalanced_bc/rare_bank.py). |
| **18-bank suite and splicing** | Restore or regenerate the preceding control checkpoints. From `coverage-suite18-splice-seed0-v2`, `python launch.py` prints the stage dependency graph and `python launch.py --submit` launches it. The run includes exact counts, archived-fit references, verified splices and evaluation shards. [Method definitions and worklist](../studies/coverage_suite/suite.py) |
| **Specialists and teacher-only students** | Use the finished coverage panels and teacher coverage maps. From `specialist-suite18-teacher-only-seed0-v1`, `python launch.py --submit` schedules left/right teachers, simulator-filtered rollouts, students, evaluation and report. [Study driver](../studies/specialist_suite/experiment.py) · [Earlier specialist pilot code](../studies/specialist_pilot) |
| **Sparse ordinary BC** | In the sparse run, set `PLUNGER_RUN` to that run, put its `code`, the dense `source/src` and dense `source/studies/dense_grid` on `PYTHONPATH`. Run `python code/prepare.py` after the dense cache and noise exist. The **original** eight masks need all array indices 0–7 with eight worker slots each. The current checkout’s preparation code also supports the revised seven-mask roster. [Preparation and pending-fit instructions](../experiments/sparse-starts/README.md) |
| **Mode discovery** | The [plunger audit](../studies/imbalanced_bc/audit_dense_modes.py) and [trajectory feature extraction](../studies/imbalanced_bc/discover_modes.py) use the generated dense demonstrations. The separate D3IL exploratory audit expects external D3IL demonstration files, SciPy and scikit-learn. [Recorded results](../outputs/trajectory-mode-discovery) |

The release contains end-state weights and the repository contains compact evaluations across training milestones. Optimizer restart states, most intermediate dense weights, the multi-million-episode dense working cache and full per-timestep cluster action traces reside in the original run storage. The count archives preserve per-start successes and directions needed for the reported heatmaps. To reconstruct action traces or other training milestones, use the workers with the corresponding banks and seeds. [Source run names and archive coverage](../experiments/README.md#artifact-coverage)

## Reproduce the continuous baseline independently

To prepare and train outside Slurm, use a fresh run directory and the eight downloaded archives above. The following starts the width-32, 480-example, 50%-right fit. The preparation stage for each rate unpacks the largest bank into memory-mapped arrays, so allocate disk for both full uncompressed caches. The training sampler restricts itself to the requested nested prefix.

```sh
export PLUNGER_RUN="$PWD/outputs/recreated/continuous"
export PYTHONPATH="$PWD/src:$PWD/studies/dense_grid"
mkdir -p "$PLUNGER_RUN"
ln -s "$PWD/artifacts/continuous-uniform-v1" "$PLUNGER_RUN/banks"
uv run python studies/continuous_uniform/experiment.py prepare 0
uv run python studies/continuous_uniform/experiment.py prepare 1
uv run python studies/continuous_uniform/experiment.py train 0 20000
uv run python studies/continuous_uniform/evaluate.py eval 0 20000
```

Task indices 0–23 enumerate (right rate, budget, width), with width changing fastest. Training can continue with stop values 100000 and 200000. To recreate the full panel, evaluate every task at each of the eight saved steps and run `evaluate.py report 0`. The [launcher](../studies/continuous_uniform/launch.py) encodes the full dependency graph. The [collector and verification scripts](../artifacts/continuous-uniform-v1) regenerate expert banks. The [surface-fitting guide](../studies/continuous_uniform/README.md) starts from the compact rollout NPZ and uses R with mgcv. Exact stochastic replay depends on the recorded library versions, backend and random streams.
