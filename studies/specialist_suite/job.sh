#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
dense=../dense-20261206a/source
export PYTHONPATH="$PWD:$PWD/pilot_src:$PWD/shared:$PWD/balanced_bc:$dense/src:$dense/studies/dense_grid"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg
"$dense/.venv/bin/python" -u experiment.py "$1" "${2:-}" "${SLURM_ARRAY_TASK_ID:-0}"
