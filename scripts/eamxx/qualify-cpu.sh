#!/usr/bin/env bash
# Run in the development image. Use a fresh destination to retain provenance.
set -euo pipefail
root=${1:?supply a new output directory}
mkdir "$root"
run=(python /src/particula/scripts/eamxx/run_case.py)
for mode in stock record replay active; do
    "${run[@]}" column "$mode" "$root/column-$mode" --exchange "$root/recorded"
done
for variant in clear both ccn optics sw lw; do
    args=(--feedback "$variant")
    if [[ $variant == clear ]]; then args=(--number 0); fi
    "${run[@]}" dp active "$root/$variant" --exchange "$root/controls" --steps 7 "${args[@]}"
done
for variant in aligned fine rank1; do
    args=()
    if [[ $variant == aligned ]]; then args=(--refinement 1 --offset 0); fi
    if [[ $variant == rank1 ]]; then args=(--ranks 1); fi
    "${run[@]}" dp plane "$root/$variant" --exchange "$root/state-$variant" \
        --steps 7 --pulse --checkpoint-every 2 "${args[@]}"
done
"${run[@]}" dp plane "$root/resumed" --exchange "$root/state-resumed" --steps 5 --pulse \
    --restart-from "$root/fine" --restart-exchange "$root/state-fine" --restart-step 2
"${run[@]}" dp plane "$root/crossing" --exchange "$root/state-crossing" --steps 31 --pulse --checkpoint-every 14
"${run[@]}" dp plane "$root/dynamics-only" --exchange "$root/state-dynamics-only" --steps 7 --pulse --dynamics-only
for variant in seeded empty; do
    args=()
    if [[ $variant == empty ]]; then args=(--number 0); fi
    "${run[@]}" dp active "$root/trace-$variant" --exchange "$root/controls" --steps 3 --trace "${args[@]}"
done
"${run[@]}" dp plane "$root/repartitioned" --exchange "$root/state-repartitioned" --steps 17 --pulse \
    --ranks 1 --restart-from "$root/crossing" --restart-exchange "$root/state-crossing" --restart-step 14
