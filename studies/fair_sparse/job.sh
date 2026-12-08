#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export CLAW_ROUND="$PWD" PLUNGER_RUN="$PWD/../commute-20261207-9Rh3Tq"
export PYTHONPATH="$PWD/source:$PWD/source/src:$PLUNGER_RUN/source/stable-runtime:$PWD/../atlas-learned-focus-20261207-Te5ORm/deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="${TMPDIR:-/tmp}/fair-sparse-$SLURM_JOB_ID"
module=study
if [[ "$1" == confirm ]]; then
    module=confirm
    shift
fi
exec ../dense-20261206a/source/.venv/bin/python -u -m "studies.fair_sparse.$module" "$@"
