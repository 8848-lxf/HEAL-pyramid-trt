#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TRT_ROOT="${TRT_ROOT:-/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118}"
ONNX_PATH="${ONNX_PATH:-${SCRIPT_DIR}/pruned_heal_dynamic_plugin.onnx}"
ENGINE_PATH="${ENGINE_PATH:-${SCRIPT_DIR}/pruned_heal_dynamic_plugin_fp16.engine}"
PLUGIN_SO="${PLUGIN_SO:-${SCRIPT_DIR}/plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so}"
SHAPE_PROFILE="${SHAPE_PROFILE:-${SCRIPT_DIR}/shape_profile_dynamic_agent.json}"
SERIALIZE_PLUGINS="${SERIALIZE_PLUGINS:-0}"
SKIP_INFERENCE="${SKIP_INFERENCE:-0}"
TRT_DEVICE="${TRT_DEVICE:-}"
BUILD_LOG="${BUILD_LOG:-${ENGINE_PATH}.build.log}"

TRT_LIB_PATHS=()
for candidate in \
  "${TRT_ROOT}/lib" \
  "${TRT_ROOT}/lib64" \
  "${TRT_ROOT}/targets/x86_64-linux-gnu/lib"; do
  if [[ -d "${candidate}" ]]; then
    TRT_LIB_PATHS+=("${candidate}")
  fi
done
if [[ "${#TRT_LIB_PATHS[@]}" -eq 0 ]]; then
  echo "[build] TensorRT library directory not found under TRT_ROOT=${TRT_ROOT}" >&2
  exit 1
fi
TRT_LD_PATH="$(IFS=:; echo "${TRT_LIB_PATHS[*]}")"
export LD_LIBRARY_PATH="${TRT_LD_PATH}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

if [[ "${ONNX_PATH}" != /* ]]; then ONNX_PATH="${SCRIPT_DIR}/${ONNX_PATH}"; fi
if [[ "${ENGINE_PATH}" != /* ]]; then ENGINE_PATH="${SCRIPT_DIR}/${ENGINE_PATH}"; fi
if [[ "${PLUGIN_SO}" != /* ]]; then PLUGIN_SO="${SCRIPT_DIR}/${PLUGIN_SO}"; fi
if [[ "${SHAPE_PROFILE}" != /* ]]; then SHAPE_PROFILE="${SCRIPT_DIR}/${SHAPE_PROFILE}"; fi

TRTEXEC="${TRTEXEC:-${TRT_ROOT}/bin/trtexec}"
if [[ ! -x "${TRTEXEC}" ]]; then
  TRTEXEC="$(command -v trtexec)"
fi

if [[ ! -f "${ONNX_PATH}" ]]; then echo "[build] ONNX not found: ${ONNX_PATH}" >&2; exit 1; fi
if [[ ! -f "${PLUGIN_SO}" ]]; then echo "[build] plugin .so not found: ${PLUGIN_SO}" >&2; exit 1; fi
if [[ ! -f "${SHAPE_PROFILE}" ]]; then echo "[build] shape profile not found: ${SHAPE_PROFILE}" >&2; exit 1; fi

MIN_SHAPES="imgs:1x1x3x288x512,rots:1x1x3x3,trans:1x1x3,intrins:1x1x3x3,post_rots:1x1x3x3,post_trans:1x1x3,pairwise_t_matrix:1x1x1x4x4"
OPT_SHAPES="imgs:2x1x3x288x512,rots:2x1x3x3,trans:2x1x3,intrins:2x1x3x3,post_rots:2x1x3x3,post_trans:2x1x3,pairwise_t_matrix:1x2x2x4x4"
MAX_SHAPES="imgs:2x1x3x288x512,rots:2x1x3x3,trans:2x1x3,intrins:2x1x3x3,post_rots:2x1x3x3,post_trans:2x1x3,pairwise_t_matrix:1x2x2x4x4"

CMD=(
  "${TRTEXEC}"
  "--onnx=${ONNX_PATH}"
  "--saveEngine=${ENGINE_PATH}"
  "--fp16"
  "--staticPlugins=${PLUGIN_SO}"
  "--minShapes=${MIN_SHAPES}"
  "--optShapes=${OPT_SHAPES}"
  "--maxShapes=${MAX_SHAPES}"
  "--verbose"
  "--profilingVerbosity=detailed"
  "--separateProfileRun"
)

if [[ -n "${TRT_DEVICE}" ]]; then
  CMD+=("--device=${TRT_DEVICE}")
fi
if [[ "${SERIALIZE_PLUGINS}" == "1" ]]; then
  CMD+=("--setPluginsToSerialize=${PLUGIN_SO}")
fi
if [[ "${SKIP_INFERENCE}" == "1" ]]; then
  CMD+=("--skipInference")
fi

mkdir -p "$(dirname "${ENGINE_PATH}")"
echo "[build] shape profile: ${SHAPE_PROFILE}"
echo "[build] TensorRT library path: ${TRT_LD_PATH}"
echo "[build] ${CMD[*]}"
"${CMD[@]}" 2>&1 | tee "${BUILD_LOG}"
echo "[build] engine: ${ENGINE_PATH}"
echo "[build] log: ${BUILD_LOG}"
