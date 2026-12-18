#!/usr/bin/env bash
# Run from the repository root. The receipt survives the worker timeout.
set -euo pipefail
if (( $# != 1 )); then
    echo "usage: bash studies/sd-g6/measure.sh NEW_DIRECTORY" >&2
    exit 2
fi
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
echo "Measurement directory: $out"
export LC_NUMERIC=C TZ=UTC
TIMEFORMAT='elapsed_s=%3R'
{
    printf 'start_utc=%(%FT%TZ)T\n' -1
    printf 'limit_s=176\nkill_grace_s=2\n'
    status=0
    time timeout --verbose --kill-after=2s 176s \
        python -B -Werror studies/sd-g6/cost.py --measure "$out/records" \
        >"$out/summary.csv" 2>"$out/diagnostics.log" || status=$?
    printf 'exit_status=%s\n' "$status"
} >"$out/receipt.log" 2>&1
cat "$out/receipt.log"
exit "$status"
