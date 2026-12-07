#!/bin/bash
set -euo pipefail
cd "$PLUNGER_RUN"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD/source/src"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/pbc-mpl-$SLURM_JOB_ID"
sha256sum --quiet -c source.sha256
exec source/.venv/bin/python -u source/studies/dense_grid/report.py
