#!/usr/bin/env bash
# Use the same native target and wheel identity to save and restore kernels.
set -euo pipefail

cpu=$(sed -n '1,/^$/p' /proc/cpuinfo | grep -E '^(vendor_id|cpu family|model[[:space:]]*:|stepping|flags)' | sha256sum | cut -d' ' -f1)
version=$(python -c 'from importlib.metadata import version; print(version("warp-lang"))')
echo "WARP_CACHE_PATH=$RUNNER_TEMP/warp-cache" >> "$GITHUB_ENV"
echo "target=$ImageOS-$ImageVersion-$cpu-$version" >> "$GITHUB_OUTPUT"
build=$(python scripts/warp_cache.py)
echo "build=$build" >> "$GITHUB_OUTPUT"
