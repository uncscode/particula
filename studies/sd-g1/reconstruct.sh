#!/usr/bin/env bash
# Restore one historical Python source set without running it. Use a new path.
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^job-[234]$ || -z $2 ]]; then
    echo "Usage: bash studies/sd-g1/reconstruct.sh job-{2,3,4} NEW_DIRECTORY" >&2
    exit 2
fi
base=6f74ddc4a6c31846da9e0580dcdc091d62753972
pkg=10f5676823cca5cb751ac8ea6212f0989c45e499
study=studies/sd-g1
[[ $(git rev-parse --verify "$base:particula") == "$pkg" ]]
(cd "$study" && sha256sum -c SHA256SUMS)
mkdir -- "$2"
git archive "$base" particula conftest.py pyproject.toml | tar -x -C "$2"
target="$2/$study"
mkdir -p "$target/tests"
cp "$study"/*.py "$target/"
cp "$study/tests/g1_test.py" "$target/tests/"
for job in job-4 job-3 job-2; do
    patch --batch --fuzz=0 -p1 -d "$target" < "$study/history/$job.patch"
    (cd "$target" && sha256sum -c -) < "$study/history/$job.sha256"
    if [[ $job == "$1" ]]; then
        echo "Verified $job in $2. No execution requested."
        break
    fi
done
