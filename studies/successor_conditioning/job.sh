#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD:$PWD/src:$PWD/../commute-20261207-9Rh3Tq/source/stable-runtime:$PWD/../atlas-learned-focus-20261207-Te5ORm/deps"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/successor-conditioning-${SLURM_JOB_ID}"
exec ../dense-20261206a/source/.venv/bin/python -u -m studies.successor_conditioning.compare "${SLURM_ARRAY_TASK_ID:?}"
