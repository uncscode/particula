#!/usr/bin/env bash
# Inside the local CPU container. Use a fresh directory under /work/results.
set -euo pipefail
root=${1:?supply a fresh output directory}
mkdir "$root"
run() {
    local name=$1 mode=$2
    shift 2
    python /src/particula/scripts/eamxx/run_case.py dp "$mode" "$root/$name" \
        --exchange "$root/state-$name" --grid-mean-cloud "$@"
}
# Independent controls and water variants can run on separate CPU cores.
controls() {
    run spa stock --steps 61
    run dry split --steps 61 --vertical-mixing-seed 11
    run zero split --exchange-physics chemistry --feedback off --rate 0 --steps 6
    run chem split --exchange-physics chemistry --feedback off --steps 6
    run prescribed split --exchange-physics prescribed --steps 5 --checkpoint-every 3
    run prescribed-restart split --exchange-physics prescribed --steps 2 \
        --restart-step 3 --restart-from "$root/prescribed"
}
controls & controls_pid=$!
run water split --exchange-physics water --vertical-mixing-seed 11 --steps 61 & water_pid=$!
run wet split --exchange-physics wet-optics --vertical-mixing-seed 11 --steps 61 --checkpoint-every 14
run wet-restart split --exchange-physics wet-optics --vertical-mixing-seed 11 \
    --steps 47 --restart-step 14 --restart-from "$root/wet"
wait "$water_pid"
wait "$controls_pid"
export PYTHONPATH=/src/particula OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for ranks in 1 3; do
    mpirun --allow-run-as-root --oversubscribe -n "$ranks" python -m mpi4py \
        /src/particula/scripts/eamxx/replay_wet.py "$root"
done
python /src/particula/scripts/eamxx/measure_wet.py "$root" > "$root/wet-results.partial"
mv "$root/wet-results.partial" "$root/wet-results.json"
