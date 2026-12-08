#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PLUNGER_RUN="$PWD" PRIOR_RUN=/oscar/scratch/jsulli41/plunger-bc/atlas-verified-handoff-20261207-IpPdSx OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/deps:$PWD/source:$PWD/source/src"
exec ../dense-20261206a/source/.venv/bin/python -u audit_training_data.py
