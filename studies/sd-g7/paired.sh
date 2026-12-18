#!/usr/bin/env bash
# Opt-in on the G3 host, using the active Python and a fresh output folder.
set -euo pipefail
base=853f7929e8f4e27f32b4af6ce566d4268522fcfb
study="$PWD/studies"
mkdir -- "${1:?choose a new results directory}"
dest=$(cd -- "$1" && pwd)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
git archive "$base" particula | tar -xf - -C "$scratch"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export WARP_CACHE_PATH="$scratch/warp"
for i in 0 1; do
    if [[ $i == 0 ]]; then
        order=(original candidate)
    else
        order=(candidate original)
    fi
    for impl in "${order[@]}"; do
        (
            if [[ $impl == original ]]; then cd "$scratch"; fi
            echo "$impl" "$i"
            export PYTHONPATH="$PWD:$study/sd-g3"
            python -B -Werror "$study/sd-g7/check_paths.py" "$i" "$dest/$impl-$i.json"
        )
    done
done
python -I -B "$study/sd-g7/reduce_cost.py" "$dest" > "$dest/paired.csv"
