#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TRT_ROOT="${TRT_ROOT:-/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
MODEL_NAME="${MODEL_NAME:-original}"
ENGINE_RUN_NAME="${ENGINE_RUN_NAME:-}"
PLUGIN_SO="${PLUGIN_SO:-${SCRIPT_DIR}/plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so}"
SHAPE_PROFILE="${SHAPE_PROFILE:-${SCRIPT_DIR}/shape_profile_dynamic_agent.json}"
SERIALIZE_PLUGINS="${SERIALIZE_PLUGINS:-0}"
SKIP_INFERENCE="${SKIP_INFERENCE:-0}"
TRT_DEVICE="${TRT_DEVICE:-}"
EXTRA_TRT_ARGS="${EXTRA_TRT_ARGS:-}"
PROFILE_AFTER_BUILD="${PROFILE_AFTER_BUILD:-0}"
OVERWRITE="${OVERWRITE:-0}"

if [[ "${OUTPUT_ROOT}" != /* ]]; then OUTPUT_ROOT="${SCRIPT_DIR}/${OUTPUT_ROOT}"; fi
if [[ "${PLUGIN_SO}" != /* ]]; then PLUGIN_SO="${SCRIPT_DIR}/${PLUGIN_SO}"; fi
if [[ "${SHAPE_PROFILE}" != /* ]]; then SHAPE_PROFILE="${SCRIPT_DIR}/${SHAPE_PROFILE}"; fi

timestamp() { date +"%Y%m%d_%H%M%S"; }

safe_token() {
  local value="$1"
  value="$(echo "${value}" | sed -E 's/[^0-9A-Za-z_.-]+/_/g; s/_+/_/g; s/^[_\.-]+//; s/[_\.-]+$//')"
  if [[ -z "${value}" ]]; then echo "run"; else echo "${value}"; fi
}

resolve_path() {
  local value="$1"
  if [[ "${value}" == /* ]]; then echo "${value}"; else echo "${SCRIPT_DIR}/${value}"; fi
}

latest_int8_onnx() {
  local root="${OUTPUT_ROOT}/onnx/${MODEL_NAME}/int8_qdq"
  if [[ -d "${root}" ]]; then
    find "${root}" -type f -name "*_heal_dynamic_plugin_int8_qdq.onnx" -printf '%T@ %p\n' | sort -nr | awk 'NR==1 {sub(/^[^ ]+ /, ""); print; exit}'
  fi
}

if [[ -z "${ONNX_PATH+x}" || -z "${ONNX_PATH}" ]]; then
  inferred="$(latest_int8_onnx || true)"
  if [[ -n "${inferred}" ]]; then
    ONNX_PATH="${inferred}"
    echo "[build-int8] inferred ONNX_PATH=${ONNX_PATH}"
  else
    ONNX_PATH="${SCRIPT_DIR}/${MODEL_NAME}_heal_dynamic_plugin_int8_qdq.onnx"
    echo "[build-int8][warning] ONNX_PATH not set and no organized QDQ ONNX found; trying legacy path ${ONNX_PATH}"
  fi
else
  ONNX_PATH="$(resolve_path "${ONNX_PATH}")"
fi

ENGINE_PATH_EXPLICIT=0
if [[ -n "${ENGINE_PATH+x}" && -n "${ENGINE_PATH}" ]]; then
  ENGINE_PATH_EXPLICIT=1
  ENGINE_PATH="$(resolve_path "${ENGINE_PATH}")"
  RUN_DIR="$(dirname "${ENGINE_PATH}")"
  echo "[build-int8][warning] ENGINE_PATH is explicit legacy output; consider OUTPUT_ROOT=outputs MODEL_NAME=... ENGINE_RUN_NAME=..."
else
  if [[ -z "${ENGINE_RUN_NAME}" ]]; then
    ENGINE_RUN_NAME="$(safe_token "${MODEL_NAME}_int8_$(timestamp)")"
  else
    ENGINE_RUN_NAME="$(safe_token "${ENGINE_RUN_NAME}")"
  fi
  RUN_PARENT="${OUTPUT_ROOT}/engines/$(safe_token "${MODEL_NAME}")/int8"
  RUN_DIR="${RUN_PARENT}/${ENGINE_RUN_NAME}"
  if [[ -e "${RUN_DIR}" && "${OVERWRITE}" != "1" ]]; then
    base="${ENGINE_RUN_NAME}"
    for idx in $(seq -w 1 999); do
      candidate="${RUN_PARENT}/${base}_${idx}"
      if [[ ! -e "${candidate}" ]]; then
        RUN_DIR="${candidate}"
        ENGINE_RUN_NAME="${base}_${idx}"
        break
      fi
    done
  fi
  ENGINE_PATH="${RUN_DIR}/${MODEL_NAME}_heal_dynamic_plugin_int8.engine"
fi

BUILD_LOG_EXPLICIT=0
if [[ -n "${BUILD_LOG+x}" && -n "${BUILD_LOG}" ]]; then
  BUILD_LOG_EXPLICIT=1
  BUILD_LOG="$(resolve_path "${BUILD_LOG}")"
else
  BUILD_LOG="${RUN_DIR}/build_dynamic_int8.log"
fi

PROFILE_LOG_EXPLICIT=0
if [[ -n "${PROFILE_LOG+x}" && -n "${PROFILE_LOG}" ]]; then
  PROFILE_LOG_EXPLICIT=1
  PROFILE_LOG="$(resolve_path "${PROFILE_LOG}")"
else
  PROFILE_LOG="${RUN_DIR}/profile_${MODEL_NAME}_dynamic_int8.txt"
fi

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
  echo "[build-int8] TensorRT library directory not found under TRT_ROOT=${TRT_ROOT}" >&2
  exit 1
fi
TRT_LD_PATH="$(IFS=:; echo "${TRT_LIB_PATHS[*]}")"
export LD_LIBRARY_PATH="${TRT_LD_PATH}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

TRTEXEC="${TRTEXEC:-${TRT_ROOT}/bin/trtexec}"
if [[ ! -x "${TRTEXEC}" ]]; then
  TRTEXEC="$(command -v trtexec)"
fi

if [[ ! -f "${ONNX_PATH}" ]]; then echo "[build-int8] ONNX not found: ${ONNX_PATH}" >&2; exit 1; fi
if [[ ! -f "${PLUGIN_SO}" ]]; then echo "[build-int8] plugin .so not found: ${PLUGIN_SO}" >&2; exit 1; fi
if [[ ! -f "${SHAPE_PROFILE}" ]]; then echo "[build-int8] shape profile not found: ${SHAPE_PROFILE}" >&2; exit 1; fi
if [[ -e "${ENGINE_PATH}" && "${OVERWRITE}" != "1" ]]; then echo "[build-int8] engine exists and OVERWRITE=1 was not set: ${ENGINE_PATH}" >&2; exit 1; fi

MIN_SHAPES="imgs:1x1x3x288x512,rots:1x1x3x3,trans:1x1x3,intrins:1x1x3x3,post_rots:1x1x3x3,post_trans:1x1x3,pairwise_t_matrix:1x1x1x4x4"
OPT_SHAPES="imgs:2x1x3x288x512,rots:2x1x3x3,trans:2x1x3,intrins:2x1x3x3,post_rots:2x1x3x3,post_trans:2x1x3,pairwise_t_matrix:1x2x2x4x4"
MAX_SHAPES="imgs:2x1x3x288x512,rots:2x1x3x3,trans:2x1x3,intrins:2x1x3x3,post_rots:2x1x3x3,post_trans:2x1x3,pairwise_t_matrix:1x2x2x4x4"

CMD=(
  "${TRTEXEC}"
  "--onnx=${ONNX_PATH}"
  "--saveEngine=${ENGINE_PATH}"
  "--int8"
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
if [[ -n "${EXTRA_TRT_ARGS}" ]]; then
  read -r -a EXTRA_ARGS_ARRAY <<< "${EXTRA_TRT_ARGS}"
  CMD+=("${EXTRA_ARGS_ARRAY[@]}")
fi

mkdir -p "${RUN_DIR}" "$(dirname "${ENGINE_PATH}")" "$(dirname "${BUILD_LOG}")"
printf '%q ' "${CMD[@]}" > "${RUN_DIR}/trtexec_command.txt"
echo >> "${RUN_DIR}/trtexec_command.txt"

TRTEXEC_VERSION="$("${TRTEXEC}" --version 2>&1 | head -n 5 || true)"
TRTEXEC_VERSION_JSON="$(TRTEXEC_VERSION_TEXT="${TRTEXEC_VERSION}" python3 -c 'import json, os; print(json.dumps(os.environ.get("TRTEXEC_VERSION_TEXT", "")))')"
cat > "${RUN_DIR}/engine_meta.json" <<EOF
{
  "timestamp": "$(timestamp)",
  "model_name": "${MODEL_NAME}",
  "onnx_path": "${ONNX_PATH}",
  "engine_path": "${ENGINE_PATH}",
  "plugin_so": "${PLUGIN_SO}",
  "shape_profile": "${SHAPE_PROFILE}",
  "trt_root": "${TRT_ROOT}",
  "serialize_plugins": "${SERIALIZE_PLUGINS}",
  "skip_inference": "${SKIP_INFERENCE}",
  "trt_device": "${TRT_DEVICE}",
  "cuda_visible_devices": "${CUDA_VISIBLE_DEVICES:-}",
  "min_shapes": "${MIN_SHAPES}",
  "opt_shapes": "${OPT_SHAPES}",
  "max_shapes": "${MAX_SHAPES}",
  "build_log": "${BUILD_LOG}",
  "profile_log": "${PROFILE_LOG}",
  "trtexec_version": ${TRTEXEC_VERSION_JSON},
  "engine_path_explicit": ${ENGINE_PATH_EXPLICIT},
  "build_log_explicit": ${BUILD_LOG_EXPLICIT},
  "profile_log_explicit": ${PROFILE_LOG_EXPLICIT}
}
EOF

echo "[build-int8] run dir: ${RUN_DIR}"
echo "[build-int8] shape profile: ${SHAPE_PROFILE}"
echo "[build-int8] TensorRT library path: ${TRT_LD_PATH}"
echo "[build-int8] ${CMD[*]}"
"${CMD[@]}" 2>&1 | tee "${BUILD_LOG}"
echo "[build-int8] engine: ${ENGINE_PATH}"
echo "[build-int8] log: ${BUILD_LOG}"
echo "[build-int8] meta: ${RUN_DIR}/engine_meta.json"
echo "[build-int8] command: ${RUN_DIR}/trtexec_command.txt"

if [[ "${PROFILE_AFTER_BUILD}" == "1" ]]; then
  PROFILE_CMD=(
    "${TRTEXEC}"
    "--loadEngine=${ENGINE_PATH}"
    "--staticPlugins=${PLUGIN_SO}"
    "--dumpProfile"
    "--profilingVerbosity=detailed"
    "--separateProfileRun"
    "--minShapes=${MIN_SHAPES}"
    "--optShapes=${OPT_SHAPES}"
    "--maxShapes=${MAX_SHAPES}"
  )
  if [[ -n "${TRT_DEVICE}" ]]; then
    PROFILE_CMD+=("--device=${TRT_DEVICE}")
  fi
  echo "[build-int8] profile: ${PROFILE_CMD[*]}"
  "${PROFILE_CMD[@]}" > "${PROFILE_LOG}" 2>&1
  echo "[build-int8] profile log: ${PROFILE_LOG}"
fi
