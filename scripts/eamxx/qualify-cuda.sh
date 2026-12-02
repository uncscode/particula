#!/usr/bin/env bash
# Run on the physical GPU with the CUDA build and the same pinned coefficients.
set -euo pipefail
root=${1:?supply a new output directory}
mkdir "$root"
run=(python /src/particula/scripts/eamxx/run_case.py)
for fixture in column dp; do
    steps=2
    if [[ $fixture == dp ]]; then steps=7; fi
    for mode in active device; do
        "${run[@]}" "$fixture" "$mode" "$root/$fixture-$mode" --exchange "$root/control" --ranks 1 --steps "$steps"
    done
done
"${run[@]}" dp plane "$root/fine" --exchange "$root/state-fine" --steps 7 --pulse --ranks 1
for mode in active device; do
    "${run[@]}" dp "$mode" "$root/dp-$mode-repeat" --exchange "$root/control" --ranks 1 --steps 7
    "${run[@]}" dp "$mode" "$root/dp-$mode-gridmean" --exchange "$root/control" --ranks 1 --steps 7 --grid-mean-cloud
done
