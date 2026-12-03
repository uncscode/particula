#!/usr/bin/env bash
# Run inside the CPU EAMxx development image. Use a fresh result directory.
set -euo pipefail
root=${1:?supply fresh directory}
mkdir "$root"
run=(python /src/particula/scripts/eamxx/run_case.py dp split)
common=(--vertical-mixing-seed 11 --grid-mean-cloud --trace)
"${run[@]}" "$root/active" --exchange "$root/state-active" --steps 61 --checkpoint-every 14 "${common[@]}"
"${run[@]}" "$root/no-ccn" --exchange "$root/state-no-ccn" --steps 61 --zero-split-ccn "${common[@]}"
for ranks in 2 1; do
    "${run[@]}" "$root/resume-$ranks" --exchange "$root/state-resume-$ranks" \
        --restart-step 14 --restart-from "$root/active" --steps 47 --ranks "$ranks" "${common[@]}"
done
