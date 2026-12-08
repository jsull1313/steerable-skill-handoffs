#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PLUNGER_RUN="$PWD" PRIOR_RUN=/oscar/scratch/jsulli41/plunger-bc/atlas-verified-handoff-20261207-IpPdSx OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD/deps:$PWD/source:$PWD/source/src" MPLCONFIGDIR="/tmp/lf-mpl-$SLURM_JOB_ID"
sha256sum --quiet -c source.sha256
sha256sum --quiet -c fixed-bank.sha256
exec ../dense-20261206a/source/.venv/bin/python -u fixed_bank_control.py
