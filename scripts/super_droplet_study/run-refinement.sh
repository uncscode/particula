#!/usr/bin/env bash
# From the pinned checkout root, under an external 1750 s hard timeout.
set -euo pipefail
set -C
ulimit -v 2097152
ulimit -f 65536
ulimit -c 0
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
dir=scripts/super_droplet_study
out=${1:?new output directory required}
manifest="$dir/refinement.sha256"
digest=${2:?published manifest digest required}
mkdir "$out"
exec > "$out/run.log" 2>&1
trap 'echo "exit=$? elapsed_seconds=$SECONDS"' EXIT
printf '%s  %s\n' "$digest" "$manifest" | sha256sum --check -
sha256sum --check "$manifest"
sha256sum --check "$dir/freeze.sha256"
git diff --exit-code --quiet 7af2bab8e29e195ca34908c927687a78e7657bfe -- particula
python -Werror -m pytest -q --no-cov -p no:cacheprovider \
    scripts/tests/super_droplet_study_test.py \
    -k "continuum_and_overflow or observer_retains_overflow or split_same_inventory or frozen_loss_and_hidden_pairs or seven_three or work_cap or composition_swap"
python -Werror -m pytest -q --no-cov -p no:cacheprovider \
    scripts/tests/super_droplet_refinement_test.py
python -Werror -m scripts.super_droplet_study.refinement "$out/data"
sha256sum "$out"/data/{trajectories.jsonl,results.json}
