#!/usr/bin/env bash
# Compiles the block sweep's HIP kernel, rocm/sweep.hip.cpp, to rocm/libjaxdd_sweep.so, where
# jaxdd finds it with JAXDD_ROCM=1. Inside the ROCm JAX container (rocm/mi50.sh), for the JAX
# installed there: its XLA headers. ARCH=gfx90a rocm/build.sh for another card.
set -euo pipefail
cd "$(dirname "$0")"
XLA=$("${PY:-python3}" -c 'import jaxlib, os; print(os.path.join(os.path.dirname(jaxlib.__file__), "include"))')
"${ROCM_PATH:-/opt/rocm}/bin/hipcc" -std=c++17 -O3 -ffp-contract=fast --offload-arch="${ARCH:-gfx906}" \
    -fPIC -shared -isystem "$XLA" sweep.hip.cpp -o libjaxdd_sweep.so
echo "rocm/libjaxdd_sweep.so for ${ARCH:-gfx906}"
