#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module load ngc-pytorch-container/25.08-py3-ayk4
export OMP_NUM_THREADS=1
apptainer exec --nv "$NGC_PYTORCH_CONTAINER" python source/studies/commute/gpu_parity.py
