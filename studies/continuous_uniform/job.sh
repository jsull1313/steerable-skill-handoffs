#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PLUNGER_RUN="$PWD"
export PYTHONPATH="$PWD/source/src:$PWD/source/studies/dense_grid"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" NUMEXPR_NUM_THREADS=1
python=../dense-20261206a/source/.venv/bin/python
kind=$1
shift
case "$kind" in
 prepare|train) exec "$python" -u driver/experiment.py "$kind" "${SLURM_ARRAY_TASK_ID:-0}" "$@";;
 eval|report) exec "$python" -u driver/evaluate.py "$kind" "${SLURM_ARRAY_TASK_ID:-0}" "$@";;
esac
exit 2
