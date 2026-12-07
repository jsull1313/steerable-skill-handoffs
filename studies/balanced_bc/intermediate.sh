#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
base=/oscar/scratch/jsulli41/plunger-bc/dense-20261206a
export PYTHONPATH="$PWD:$base/source/src:$base/source/studies/dense_grid"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$base/source/.venv/bin/python" - <<'PY'
import os
from pathlib import Path
import torch
from evaluate import evaluate, SHARDS
torch.set_num_threads(1)
seed, shard = divmod(int(os.environ["SLURM_ARRAY_TASK_ID"]), SHARDS)
for step in (50000,100000):
    evaluate(Path.cwd(),"heldout",step,seed,shard)
PY
