#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PLUNGER_RUN="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/deps:$PWD/source:$PWD/source/src"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/verified-mpl-${SLURM_JOB_ID}"
sha256sum --quiet -c source.sha256
exec ../dense-20261206a/source/.venv/bin/python -u -m studies.atlas_bc.verified_trial "$@"
