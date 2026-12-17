#!/usr/bin/env bash
# Explicit controls only. Run from the repository root with Python on PATH.
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/studies/sd-g1"
export G1_RUN=yes G1_CONTROLS_ONLY=yes
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
unset PYTHONOPTIMIZE
python -m pytest -s -q -Werror --no-cov studies/sd-g1/tests/g1_test.py
