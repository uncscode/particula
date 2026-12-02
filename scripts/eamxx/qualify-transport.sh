#!/usr/bin/env bash
# Run inside the local CPU development image with a fresh destination.
set -euo pipefail
root=${1:?supply a new output directory}
mkdir "$root"
run=(python /src/particula/scripts/eamxx/run_case.py dp plane)
for variant in dynamics shoc reactive nested; do
    args=(--rate 0)
    case "$variant" in
        dynamics) args+=(--dynamics-only) ;;
        reactive) args=(--rate 0.0002) ;;
        nested) args=(--rate 0.0002 --nested-probe --offset 0) ;;
    esac
    "${run[@]}" "$root/$variant" --exchange "$root/trace-$variant" \
        --steps 31 --ranks 2 --pulse --transport-probes --grid-mean-cloud "${args[@]}"
done
PYTHONPATH=/src/particula OPENBLAS_NUM_THREADS=1 \
    python /src/particula/scripts/eamxx/transport_accuracy.py "$root" > "$root/transport-results.json"
