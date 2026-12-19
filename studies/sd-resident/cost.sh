#!/usr/bin/env bash
# One foreground evaluation. Never resume an interrupted directory.
set -euo pipefail
umask 077
[[ $# == 1 && "$0" -ef studies/sd-resident/cost.sh ]] || exit 2
out=$1
mkdir -- "$out"
SECONDS=0
trap 'rc=$?; echo "$SECONDS" > "$out/seconds"; echo "$rc" > "$out/exit"' EXIT
printf '%q ' "$0" "$@" > "$out/command"
export PYTHONPATH="$PWD:$PWD/studies/sd-g2:$PWD/studies/sd-g6:$PWD/studies/sd-resident"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=1 CUDA_CACHE_DISABLE=1
timeout -k 5s 600s dev-run heavy --wait 60 -- bash -ec '
    export WARP_CACHE_PATH="$TMPDIR/warp" PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
    python -B -Werror studies/sd-resident/dry_cost.py "$1"
    cd -- "$1"
    sha256sum audit.jsonl *.npz *.json costs.csv > sha256
    sha256sum -c sha256 --quiet
' cost "$out" > "$out/log" 2>&1
grep -q "_super_droplet_resident .* (compiled)" "$out/log"
