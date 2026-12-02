#!/usr/bin/env bash
# Inside the CPU development image, use a new directory under /work/results.
set -euo pipefail
root=${1:?supply a fresh output directory}
mkdir "$root"
run=(python /src/particula/scripts/eamxx/run_case.py dp split)
for variant in active uptake passive dense uptake-dense restart restart-same occupied occupied-dense; do
    args=(--steps 31)
    case "$variant" in
        active) args+=(--checkpoint-every 14) ;;
        uptake) args+=(--feedback off) ;;
        passive) args+=(--rate 0 --feedback off) ;;
        dense) args+=(--rate 0 --feedback off --refinement 4) ;;
        uptake-dense) args+=(--refinement 4 --feedback off) ;;
        occupied) args+=(--split-uptake occupied --feedback off) ;;
        occupied-dense) args+=(--split-uptake occupied --feedback off --refinement 4) ;;
        restart-same) args=(--steps 17 --restart-step 14 --restart-from "$root/active") ;;
        restart) args=(--steps 17 --ranks 1 --restart-step 14 --restart-from "$root/active") ;;
    esac
    "${run[@]}" "$root/$variant" --exchange "$root/state-$variant" --grid-mean-cloud "${args[@]}"
done
for variant in native native-mixed; do
    args=()
    if [[ $variant == native ]]; then args+=(--dynamics-only); fi
    python /src/particula/scripts/eamxx/run_case.py dp plane "$root/$variant" \
        --exchange "$root/state-$variant" --steps 31 --rate 0 --pulse --transport-probes \
        --split-reference "$root/state-passive/split-2000-07-24-61200.npz" --grid-mean-cloud "${args[@]}"
done
PYTHONPATH=/src/particula OPENBLAS_NUM_THREADS=1 python /src/particula/scripts/eamxx/measure_split.py "$root" > "$root/split-results.partial"
mv "$root/split-results.partial" "$root/split-results.json"
