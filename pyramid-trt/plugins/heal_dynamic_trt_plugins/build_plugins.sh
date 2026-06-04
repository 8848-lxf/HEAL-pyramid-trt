#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

TRT_ROOT="${TRT_ROOT:-/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118}"
CUDA_ARCHS="${CUDA_ARCHS:-${CMAKE_CUDA_ARCHITECTURES:-89;90}}"

if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDACXX="${CUDACXX:-${CONDA_PREFIX}/bin/nvcc}"
  export CC="${CC:-${CONDA_PREFIX}/bin/gcc}"
  export CXX="${CXX:-${CONDA_PREFIX}/bin/g++}"
fi

mkdir -p "${BUILD_DIR}"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
  -DTRT_ROOT="${TRT_ROOT}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
  -DCMAKE_BUILD_TYPE=Release

cmake --build "${BUILD_DIR}" -j"$(nproc)"

SO_PATH="${BUILD_DIR}/libheal_dynamic_trt_plugins.so"
echo "[build_plugins] built ${SO_PATH}"
if command -v nm >/dev/null 2>&1; then
  nm -D "${SO_PATH}" | grep -E "getCreators|setLoggerFinder" || true
fi
