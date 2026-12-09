#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD:$PWD/src:$PWD/../atlas-learned-focus-20261207-Te5ORm/deps"
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/radial-balanced-mpl-${SLURM_JOB_ID:-preflight}"
python=../dense-20261206a/source/.venv/bin/python

case "$1" in
    fit)
        experts=(uniform nearest keep-nearest-open)
        methods=(global local donor-diverse)
        index=${SLURM_ARRAY_TASK_ID:?}
        expert=${experts[$((index / 3))]}
        method=${methods[$((index % 3))]}
        printf '%s / %s\n' "$expert" "$method"
        exec "$python" -u -m studies.radial_bc \
            "banks/$expert/$method.npz" "fits/$method" "$expert" \
            --updates 600000 --checkpoints 120000 240000 360000 480000
        ;;
    report)
        exec "$python" -u -m studies.radial_balanced report . plain
        ;;
    preflight)
        "$python" - <<'PY'
import numpy as np
import torch

from plunger_bc.files import digest, read
from studies.radial_balanced import METHODS
from studies.radial_bc import train
from plunger_bc.radial_collection import DEFAULT_EXPERTS
from pathlib import Path

torch.set_num_threads(1)
design = read(Path("banks/design.json"))
for expert in DEFAULT_EXPERTS:
    for method in METHODS:
        bank = Path("banks") / expert / f"{method}.npz"
        assert digest(bank) == design["experts"][expert][method]["sha256"], bank
        with np.load(bank) as data:
            np.testing.assert_allclose(
                np.bincount(data["outcome"], weights=data["episode_weights"]), [1/3]*3
            )
    with np.load(Path("plain") / f"{expert}.npz") as data:
        assert data["outcomes"].shape == (128, 16)
train(Path("banks/uniform/donor-diverse.npz"), "uniform", Path("preflight/actor.pt"), 2)
print(f"OSCAR preflight passed with torch {torch.__version__}")
PY
        ;;
    *) exit 2 ;;
esac
