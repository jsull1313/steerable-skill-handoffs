#!/bin/bash
set -euo pipefail
cd "$PLUNGER_RUN"
exec /usr/bin/python3 -u source/studies/dense_grid/control.py watch
