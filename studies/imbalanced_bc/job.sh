#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
base=/oscar/scratch/jsulli41/plunger-bc/dense-20261206a
export PYTHONPATH="$PWD:$PWD/balanced_bc:$base/source/src:$base/source/studies/dense_grid"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py="$base/source/.venv/bin/python"
case "$1" in
  anchors|fit)
    stage=$(mktemp -d "${TMPDIR:-/tmp}/imbalanced-bc.${SLURM_JOB_ID}.XXXXXX")
    trap 'rm -rf "$stage"' EXIT
    cp "$base"/cache/*.npy "$stage/"
    if [[ "${2:-}" == rare ]]; then
      "$py" -u rare_bank.py "$1" "$PWD" --cache "$stage" --task "$SLURM_ARRAY_TASK_ID"
    elif [[ "$1" == anchors ]]; then
      "$py" -u anchors.py "$stage" "$PWD/indices" "$SLURM_ARRAY_TASK_ID"
    else
      "$py" -u fit_imbalance.py "$stage" "$PWD" "$SLURM_ARRAY_TASK_ID"
    fi
    ;;
  eval|summarize)
    if [[ "${2:-}" == rare ]]; then
      "$py" -u rare_bank.py "$1" "$PWD" --task "${SLURM_ARRAY_TASK_ID:-0}"
    elif [[ "$1" == eval ]]; then
      "$py" -u evaluate_imbalance.py "$PWD" "$SLURM_ARRAY_TASK_ID"
    else
      "$py" -u summarize.py "$PWD"
    fi
    ;;
  *) exit 2 ;;
esac
