#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PLUNGER_RUN="$PWD" PYTHONPATH="$PWD/source:$PWD/source/src:$PWD/../atlas-learned-focus-20261207-Te5ORm/deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="${TMPDIR:-/tmp}/commute-mpl-$SLURM_JOB_ID"
exec ../dense-20261206a/source/.venv/bin/python -u -m "studies.commute.$1" "${@:2}"
