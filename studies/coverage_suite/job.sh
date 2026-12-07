#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
dense=../dense-20261206a
export PYTHONPATH="$PWD:$PWD/shared:$PWD/balanced_bc:$dense/source/src:$dense/source/studies/dense_grid"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
args=("$1" --task "${SLURM_ARRAY_TASK_ID:-0}")
case "$1" in
  anchors|base|enhanced|splice-gen|splice-fit)
    # Workers memory-map the same read-only files so the node can share cached pages.
    args+=(--cache "$dense/cache")
    ;;
esac
worker=worker.py
if [[ "$1" == splice-* ]]; then worker=splice_worker.py; fi
"$dense/source/.venv/bin/python" -u "$worker" "${args[@]}"
