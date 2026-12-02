#!/usr/bin/env bash
# Inside the development image. /src/e3sm and /src/particula are host checkouts.
set -euo pipefail
src=/src/e3sm/components/eamxx
backend=${1:-cpu}
build=/work/build-$backend
flags=()
case "$backend" in
    cpu) ;;
    cuda)
        export OMPI_CXX=/src/e3sm/externals/ekat/extern/kokkos/bin/nvcc_wrapper
        flags+=(-DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_BLACKWELL120=ON
                -DKokkos_ENABLE_OPENMP=OFF -DKokkos_ENABLE_CUDA_LAMBDA=ON
                -DSCREAM_MPI_ON_DEVICE=OFF -DSCREAM_SMALL_KERNELS=ON
                -DHOMMEXX_CUDA_MAX_WARP_PER_TEAM=8)
        ;;
    *) echo "expected cpu or cuda" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=1
export HOME=/tmp
export PYTHONPATH=/src/particula
cmake -S "$src" -B "$build" -C "$src/cmake/machine-files/copilot-testing.cmake" \
    "${flags[@]}" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" \
    -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_Fortran_COMPILER=mpifort \
    -DCMAKE_Fortran_FLAGS=-fallow-argument-mismatch -DEAMXX_ENABLE_PYTHON=ON \
    -DPython_EXECUTABLE=/opt/particula-env/bin/python -DSCREAM_ENABLE_BASELINE_TESTS=OFF \
    -DEAMXX_DP_TRACER_CAPACITY=13 -DSCREAM_DYNAMICS_DYCORE=HOMME -DSCREAM_ENABLE_MAM=OFF -DSCREAM_TEST_SIZE=SHORT -DSCREAM_TEST_MAX_THREADS=1 \
    -DSCREAM_TEST_MAX_RANKS=2 -DNetCDF_C_PATH=/usr -DNetCDF_Fortran_PATH=/usr
for fixture in physics_only/shoc_cld_spa_p3_rrtmgp dynamics_physics/homme_shoc_cld_spa_p3_rrtmgp_pg2_dp; do
    cmake --build "$build/tests/multi-process/$fixture" --parallel 6
    if [[ ${EAMXX_BUILD_ONLY:-0} == 1 ]]; then continue; fi
    ctest --test-dir "$build/tests/multi-process/$fixture" --output-on-failure
done
