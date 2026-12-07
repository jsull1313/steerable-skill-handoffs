#!/bin/bash
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=36G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-6
#SBATCH --job-name=sparse-bc
#SBATCH --output=logs/%x-%A_%a.log
#SBATCH --requeue
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PLUNGER_RUN="$PWD"
dense="$PWD/../dense-20261206a/source"
export PYTHONPATH="$PWD/code:$dense/src:$dense/studies/dense_grid"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
sha256sum --quiet -c source.sha256
srun --kill-on-bad-exit=1 --cpu-bind=threads "$dense/.venv/bin/python" -u code/worker.py
