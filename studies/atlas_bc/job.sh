#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PLUNGER_RUN="$PWD"
src="$PWD/source"
export PYTHONPATH="$src:$src/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/atlas-mpl-${SLURM_JOB_ID}"
python="${PLUNGER_PYTHON:-$src/.venv/bin/python}"
i=${SLURM_ARRAY_TASK_ID:-0}
if [[ -f source.sha256 ]]; then sha256sum --quiet -c source.sha256; fi
case "$1" in
    fair-report) exec "$python" -u "$src/studies/atlas_bc/fair.py" report ;;
    fair-*) exec "$python" -u "$src/studies/atlas_bc/fair.py" "${1#fair-}" "$i" ;;
    prepare) exec "$python" -u "$src/studies/atlas_bc/study.py" prepare ;;
    train) exec "$python" -u "$src/studies/atlas_bc/study.py" train "$i" "$2" ;;
    evaluate) exec "$python" -u "$src/studies/atlas_bc/measure.py" "$i" "${@:2}" ;;
    *) exit 2 ;;
esac
