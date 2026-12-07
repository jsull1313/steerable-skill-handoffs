#!/bin/bash
set -euo pipefail
: "${PLUNGER_RUN:?missing run directory}"
cd "$PLUNGER_RUN"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/source/src"
kind=$1
py="$PWD/source/.venv/bin/python"
if [[ $kind == gpu || $kind == audit-cuda ]]; then py="$HOME/projects/steerable-skills/.venv/bin/python"; fi
driver="$PWD/source/studies/dense_grid/worker.py"
sha256sum --quiet -c source.sha256
localdir=${TMPDIR:-/tmp}
if [[ -w /dev/shm ]] && [[ $(df -Pk /dev/shm | awk 'NR==2 {print $4}') -ge 11534336 ]]; then
    localdir=/dev/shm
fi
stage=$(mktemp -d "$localdir/plunger-dense.${SLURM_JOB_ID}.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
echo "Staging verified arrays on $(hostname) in $localdir at $(date -Is)"
"$py" -u "$driver" stage "$stage"
echo "Local arrays ready at $(date -Is)"
if [[ $kind == audit-* ]]; then
    "$py" -u "$PWD/source/studies/dense_grid/audit_node.py" "${kind#audit-}" "$stage"
    exit 0
fi
if [[ $kind == gpu ]]; then
    "$py" -u "$driver" gpu "$SLURM_ARRAY_TASK_ID" "$stage"
else
    "$py" -u "$driver" cpu "$SLURM_CPUS_PER_TASK" "$stage"
fi
