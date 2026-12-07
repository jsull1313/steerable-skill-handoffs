#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
base=/oscar/scratch/jsulli41/plunger-bc/dense-20261206a
export PYTHONPATH="$base/source/src:$base/source/studies/dense_grid"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$base/source/.venv/bin/python" -u evaluate.py "$PWD" "$1" "$SLURM_ARRAY_TASK_ID"
