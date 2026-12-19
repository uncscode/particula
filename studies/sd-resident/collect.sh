#!/usr/bin/env bash
# Run from the checkout root, outside any other resource wrapper.
set -euo pipefail
umask 077
if [[ $# != 2 || ( $1 != smoke && $1 != replay ) ]]; then
    echo "usage: $0 smoke|replay NEW_DIRECTORY" >&2
    exit 2
fi
if [[ ! "$0" -ef studies/sd-resident/collect.sh ]]; then
    echo "Run the checkout's collect.sh from its repository root" >&2
    exit 2
fi
mode=$1
out=$2
mkdir -- "$out"
trap 'rc=$?; rm -f -- "$out/pending"; echo "$rc" > "$out/exit"' EXIT
printf '%q ' "$0" "$@" > "$out/command"
export PYTHONPATH="$PWD:$PWD/studies/sd-g2:$PWD/studies/sd-g6:$PWD/studies/sd-resident"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 CUDA_CACHE_DISABLE=1
timeout -k 5s 420s dev-run heavy --wait 60 -- bash -ec '
    export WARP_CACHE_PATH="$TMPDIR/warp" PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
    exec python -B -Werror studies/sd-resident/dry_collect.py "$@"
' collect "$mode" "$out" > "$out/log" 2>&1
# Publish only after the worker and resource wrapper both exited cleanly.
ln -T -- "$out/pending" "$out/$mode.jsonl"
