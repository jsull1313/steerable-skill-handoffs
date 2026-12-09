#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/width-donor-mpl-${SLURM_JOB_ID}" PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/source:$PWD/source/src"
exec "$HOME/projects/steerable-skills/.venv/bin/python" -m studies.width_donor.run design.json "$SLURM_ARRAY_TASK_ID" "${2:-all}" --device "$1"
