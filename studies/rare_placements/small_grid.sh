#!/bin/bash
set -euo pipefail
cd "$RARE_RUN"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$RARE_RUN/code:$PLUNGER_RUN/source/studies/dense_grid:$PLUNGER_RUN/source/src"
exec "$PLUNGER_RUN/source/.venv/bin/python" -u code/small_grid.py "$SLURM_ARRAY_TASK_ID"
