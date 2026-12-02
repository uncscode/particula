#!/usr/bin/env bash
# Run inside the development image, using a fresh output directory.
set -euo pipefail
root=${1:?supply a fresh output directory}
mkdir "$root"
run=(python /src/particula/scripts/eamxx/run_case.py dp)
for seed in 11 29 47 83; do
    "${run[@]}" split "$root/mix-$seed" --exchange "$root/state-mix-$seed" \
        --vertical-mixing-seed "$seed" --steps 31 --rate 0 --feedback off --refinement 4 --grid-mean-cloud
done
"${run[@]}" split "$root/dense" --exchange "$root/state-dense" --steps 31 \
    --rate 0 --feedback off --refinement 4 --grid-mean-cloud
"${run[@]}" plane "$root/native-mixed" --exchange "$root/state-native-mixed" --steps 31 \
    --rate 0 --pulse --transport-probes --grid-mean-cloud \
    --split-reference "$root/state-dense/split-2000-07-24-61200.npz"
"${run[@]}" split "$root/active" --exchange "$root/state-active" --steps 31 \
    --vertical-mixing-seed 11 --checkpoint-every 14 --grid-mean-cloud
"${run[@]}" split "$root/restart" --exchange "$root/state-restart" --steps 17 \
    --vertical-mixing-seed 11 --restart-step 14 --restart-from "$root/active" --grid-mean-cloud
"${run[@]}" split "$root/uptake" --exchange "$root/state-uptake" --steps 31 \
    --vertical-mixing-seed 11 --feedback off --grid-mean-cloud
PYTHONPATH=/src/particula OPENBLAS_NUM_THREADS=1 python /src/particula/scripts/eamxx/measure_dispersion.py \
    "$root" > "$root/dispersion-results.partial"
mv "$root/dispersion-results.partial" "$root/dispersion-results.json"
