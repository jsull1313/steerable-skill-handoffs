#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PLUNGER_RUN="$PWD" MPLBACKEND=Agg
export PYTHONPATH="$PWD/source:$PWD/source/src:$PWD/../commute-20261207-9Rh3Tq/source/stable-runtime:$PWD/../atlas-learned-focus-20261207-Te5ORm/deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/claw-bc-mpl-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID:-0}"
python=../dense-20261206a/source/.venv/bin/python
stage=$1
shift
exec "$python" -u -m "studies.lowdata_bc.$stage" "${SLURM_ARRAY_TASK_ID:-0}" "$@"
