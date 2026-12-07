#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
base=/oscar/scratch/jsulli41/plunger-bc/dense-20261206a
export PYTHONPATH="$base/source/src:$base/source/studies/dense_grid"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py="$base/source/.venv/bin/python"
stage=$(mktemp -d "${TMPDIR:-/tmp}/claw-study.${SLURM_JOB_ID}.XXXXXX")
trap 'rm -rf "$stage"' EXIT
cp "$base"/cache/*.npy "$stage/"
"$py" -u train.py "$stage" "$PWD/fits" prepare "$SLURM_ARRAY_TASK_ID"
"$py" -u train.py "$stage" "$PWD/fits" ordinary "$SLURM_ARRAY_TASK_ID" &
ordinary_pid=$!
"$py" -u train.py "$stage" "$PWD/fits" focus "$SLURM_ARRAY_TASK_ID" &
focused_pid=$!
result=0
wait "$ordinary_pid" || result=1
wait "$focused_pid" || result=1
exit "$result"
