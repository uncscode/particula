#!/usr/bin/env bash
# Run locally built EAMxx fixtures with persistent sources, builds and results.
set -euo pipefail
backend=${1:?expected cpu or cuda}
shift
checkout=$(cd "$(dirname "$0")/../.." && pwd)
gpu=()
case "$backend" in
    cpu) ;;
    cuda)
        if [[ ${EAMXX_GPU_DEVICES:-auto} == explicit ]]; then
            # Workstation Docker without CDI. Only the compute device and its
            # matching NVIDIA driver libraries are exposed to the container.
            driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
            gpu+=(--device=/dev/nvidia0 --device=/dev/nvidiactl --device=/dev/nvidia-uvm)
            for lib in cuda nvidia-ptxjitcompiler nvidia-gpucomp; do
                soname=1
                if [[ $lib == nvidia-gpucomp ]]; then soname=$driver; fi
                gpu+=(-v "/usr/lib/lib$lib.so.$driver:/usr/local/nvidia/lib64/lib$lib.so.$soname:ro")
            done
            gpu+=(-e LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/cuda/lib64)
        else
            gpu+=(--gpus all)
        fi
        ;;
    *) echo "expected cpu or cuda" >&2; exit 2 ;;
esac
exec docker run --rm --user "$(id -u):$(id -g)" "${gpu[@]}" \
    -e "EAMXX_BUILD=/work/build-$backend" -e HOME=/tmp \
    -v "${EAMXX_SOURCE:-$HOME/Code/E3SM}:/src/e3sm" -v "$checkout:/src/particula:ro" \
    -v "${EAMXX_WORK:-$HOME/Code/eamxx-local}:/work" "particula-eamxx:$backend" "$@"
