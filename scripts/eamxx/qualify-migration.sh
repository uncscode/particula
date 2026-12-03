#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=/src/particula OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=${1:?supply completed live capability directory}
out=${2:-$root/mpi-pending}
for pair in '2 continuous' '1 resume' '3 resume'; do
    read -r ranks mode <<< "$pair"
    mpirun --allow-run-as-root --oversubscribe -n "$ranks" python -m mpi4py \
        /src/particula/scripts/eamxx/capability_migration.py "$root" "$mode" --output "$out"
done
