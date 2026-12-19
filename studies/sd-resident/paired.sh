#!/usr/bin/env bash
# Run once from the repository root. Preserve partial journals on failure.
set -euo pipefail
umask 077
[[ $# == 1 && "$0" -ef studies/sd-resident/paired.sh ]] || exit 2
out=$1
mkdir -- "$out"
SECONDS=0
trap 'rc=$?; echo "$SECONDS" > "$out/seconds"; echo "$rc" > "$out/exit"' EXIT
printf '%q ' "$0" "$@" > "$out/command"
export PYTHONPATH="$PWD:$PWD/studies/sd-g2:$PWD/studies/sd-g6:$PWD/studies/sd-resident"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 CUDA_CACHE_DISABLE=1
timeout -k 5s 420s dev-run heavy --wait 60 -- bash -ec '
    export WARP_CACHE_PATH="$TMPDIR/warp" PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
    exec python -B -Werror studies/sd-resident/paired.py "$1"
' paired "$out" > "$out/log" 2>&1
(cd -- "$out" && sha256sum -c sha256)
