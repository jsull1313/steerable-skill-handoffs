#!/bin/bash
set -euo pipefail
cd "$RARE_RUN"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$RARE_RUN/code:$PLUNGER_RUN/source/studies/dense_grid:$PLUNGER_RUN/source/src"
py="$PLUNGER_RUN/source/.venv/bin/python"
if [[ $1 == gpu ]]; then py="$HOME/projects/steerable-skills/.venv/bin/python"; fi
exec "$py" -u code/evaluate.py "$1" "${SLURM_ARRAY_TASK_ID:-0}" "${@:2}"
