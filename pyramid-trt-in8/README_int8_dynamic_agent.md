# HEAL/Pyramid Dynamic-Agent INT8 TensorRT

This is an additive INT8 path on top of the existing dynamic-agent FP16 deployment. It does not change the FP16 scripts or the original HEAL source tree.

For the organized `outputs/` layout, run naming, and legacy file archiving, see `README_outputs.md`.

The first INT8 version is **INT8 explicit quantization + FP16 fallback**, not a pure full-INT8 engine. Normal Conv/weighted layers can use Q/DQ INT8. The custom plugins stay FP16/FP32 in this version:

- `Inverse3x3TRT`
- `SE3InverseTRT`
- `BEVPoolDynamicTRT`
- `BEVWarpDynamicTRT`

Geometry inputs stay high precision:

- `rots`
- `trans`
- `intrins`
- `post_rots`
- `post_trans`
- `pairwise_t_matrix`

## 1. Environment

Use the same TensorRT 10.9 and dynamic plugin library as the FP16 dynamic path.

```bash
cd /home/lixingfeng/UniAD_examine/HEAL/prune_model/pyramid-trt-in8

export TRT_ROOT=/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118
export PLUGIN_SO=$PWD/plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so

export NVIDIA_PIP_LIBS=$(python - <<'PY'
import site, glob, os
paths = []
for sp in site.getsitepackages():
    paths += glob.glob(os.path.join(sp, "nvidia", "*", "lib"))
print(":".join(paths))
PY
)

export TORCH_LIB=$(python - <<'PY'
import torch, os
print(os.path.join(os.path.dirname(torch.__file__), "lib"))
PY
)

export LD_LIBRARY_PATH=$NVIDIA_PIP_LIBS:$TRT_ROOT/lib:$TRT_ROOT/targets/x86_64-linux-gnu/lib:$(dirname $PLUGIN_SO):$TORCH_LIB:$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:$LD_LIBRARY_PATH
export ORT_TENSORRT_EXTRA_PLUGIN_LIB_PATHS=$PLUGIN_SO

export TRT_ROOT=/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118
export LD_LIBRARY_PATH=${TRT_ROOT}/targets/x86_64-linux-gnu/lib:${TRT_ROOT}/lib:${PWD}/plugins/heal_dynamic_trt_plugins/build:${LD_LIBRARY_PATH:-}
export MODEL_OPT_ROOT=/home/lixingfeng/UniAD_examine/Model-Optimizer-0.29.0
```

Expected tools:

- TensorRT 10.9
- NVIDIA ModelOpt 0.29.0 or compatible `modelopt.onnx.quantization`
- `onnxruntime-gpu` 1.21.0 is recommended
- `plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so`

FP16 engines do not need calibration data. INT8 PTQ / explicit quantization does.

## 2. Prepare Calibration Data

The calibration data must come from real dynamic-agent inputs. Random inputs are not used.

```bash
python prepare_int8_calib_data.py \
  --input-dir deploy_inputs_dynamic_val \
  --out calib_data_dynamic_agent_mixed.npz \
  --max-samples 256 \
  --require-num-agents 0 \
  --prefer-balanced
```

The script writes:

- `calib_data_dynamic_agent_mixed.npz`
- `calib_data_dynamic_agent_mixed_n1.npz`
- `calib_data_dynamic_agent_mixed_n2.npz`
- `calib_data_dynamic_agent_mixed_meta.json`
- `calib_meta.json`

ModelOpt ONNX PTQ calibrates one static input shape per run. Therefore the primary `mixed.npz` is a ModelOpt-readable homogeneous pack, using the opt-shape `N=2` samples when available. The script also writes a true `N=1` calibration pack. It does **not** pad 1-agent samples to 2-agent.

## 3. Export FP32 Dynamic ONNX For INT8

ModelOpt INT8 should start from a FP32 source ONNX. If the source ONNX has already been converted to FP16, ModelOpt may fail with:

```text
ValueError: The model is already converted to float16
```

Export original FP32 ONNX:

```bash
CUDA_VISIBLE_DEVICES=7 python export_dynamic_onnx_fp32.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --checkpoint /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/net_epoch_bestval_at21.pth \
  --out original_heal_dynamic_plugin_fp32.onnx \
  --device cuda:0 \
  --example-npz deploy_inputs_dynamic_val/frame_000000.npz
```

Export pruned FP32 ONNX:

```bash
CUDA_VISIBLE_DEVICES=7 python export_dynamic_onnx_fp32.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --checkpoint /home/lixingfeng/UniAD_examine/HEAL/prune_model/pyramid/ga_prune_layer_quant/out/HeterBaseline_DAIR_camera_pyramid_bops40pct_run14/top_rerank_exports/rank030_bops36p59pct_rerank0p697345_cand5814/rank030_bops36p59pct_rerank0p697345_cand5814_pruned_model.pth \
  --out pruned_heal_dynamic_plugin_fp32.onnx \
  --device cuda:0 \
  --example-npz deploy_inputs_dynamic_val/frame_000000.npz
```

The script writes `*.int8_fp32_export_meta.json` and fails if the exported graph still contains FP16 tensors/casts, unless `--allow-fp16-in-onnx` is passed.

## 4. Quantize Original ONNX

```bash
TRT_ROOT=/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118 \
LD_LIBRARY_PATH=$TRT_ROOT/lib:$PWD/plugins/heal_dynamic_trt_plugins/build:$LD_LIBRARY_PATH \
python quantize_dynamic_onnx_modelopt.py \
  --onnx original_heal_dynamic_plugin_fp32.onnx \
  --output original_heal_dynamic_plugin_int8_qdq.onnx \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --calib-data calib_data_dynamic_agent_mixed.npz \
  --shape-profile shape_profile_dynamic_agent.json \
  --op-types-to-exclude MatMul \
  --dq-only \
  --simplify
```

`MatMul` is excluded by default as a conservative geometry-safety choice; the flag is shown explicitly so the run log records the policy. Use `--quantize-matmul` only after raw-output and AP checks. The quantization script defaults `--high-precision-dtype fp32`; TensorRT still gets FP16 fallback later through `--fp16` during engine build.

## 5. Quantize Pruned ONNX

```bash
TRT_ROOT=/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118 \
LD_LIBRARY_PATH=$TRT_ROOT/lib:$PWD/plugins/heal_dynamic_trt_plugins/build:$LD_LIBRARY_PATH \
python quantize_dynamic_onnx_modelopt.py \
  --onnx pruned_heal_dynamic_plugin_fp32.onnx \
  --output pruned_heal_dynamic_plugin_int8_qdq.onnx \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --calib-data calib_data_dynamic_agent_mixed.npz \
  --shape-profile shape_profile_dynamic_agent.json \
  --op-types-to-exclude MatMul \
  --dq-only \
  --simplify
```

The quantization script saves `*_quantization_meta.json` and runs `inspect_quantized_onnx.py` after ModelOpt finishes.

## 6. Inspect Quantized ONNX

```bash
python inspect_quantized_onnx.py \
  --onnx original_heal_dynamic_plugin_int8_qdq.onnx \
  --check \
  --fail-on-forbidden \
  --allow-dq-only
```

Check that:

- `DequantizeLinear` exists.
- `QuantizeLinear` exists unless `--dq-only` was used.
- dynamic `num_agents` axes are still present.
- custom plugin nodes are still present.
- forbidden ops such as `GridSample`, `AffineGrid`, `aten::`, `org.pytorch`, and inverse/linalg ops are absent.

## 7. Build Original INT8 Dynamic Engine

```bash
CUDA_VISIBLE_DEVICES=6 \
TRT_ROOT=/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118 \
ONNX_PATH=original_heal_dynamic_plugin_int8_qdq.onnx \
ENGINE_PATH=original_heal_dynamic_plugin_int8.engine \
PLUGIN_SO=plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
SHAPE_PROFILE=shape_profile_dynamic_agent.json \
SERIALIZE_PLUGINS=0 \
SKIP_INFERENCE=1 \
./build_engine_dynamic_int8.sh
```

## 8. Build Pruned INT8 Dynamic Engine

```bash
CUDA_VISIBLE_DEVICES=7 \
TRT_ROOT=/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118 \
ONNX_PATH=pruned_heal_dynamic_plugin_int8_qdq.onnx \
ENGINE_PATH=pruned_heal_dynamic_plugin_int8.engine \
PLUGIN_SO=plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
SHAPE_PROFILE=shape_profile_dynamic_agent.json \
SERIALIZE_PLUGINS=0 \
SKIP_INFERENCE=1 \
./build_engine_dynamic_int8.sh
```

The build script uses dynamic profile:

- min `N=1`
- opt `N=2`
- max `N=2`

For explicit Q/DQ ONNX it passes `--int8 --fp16` without an old-style calibrator.

## 9. Benchmark Original INT8

```bash
python run_dynamic_trt_int8_benchmark.py \
  --engine original_heal_dynamic_plugin_int8.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --input-dir deploy_inputs_dynamic_val \
  --warmup 20 \
  --repeat 1 \
  --require-num-agents 0 \
  --summary benchmark_original_dynamic_int8.json
```

## 10. Benchmark Pruned INT8

```bash
python run_dynamic_trt_int8_benchmark.py \
  --engine pruned_heal_dynamic_plugin_int8.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --input-dir deploy_inputs_dynamic_val \
  --warmup 20 \
  --repeat 100 \
  --require-num-agents 0 \
  --summary benchmark_pruned_dynamic_int8.json
```

Use `--require-num-agents 1` or `--require-num-agents 2` to isolate one dynamic profile point.

## 11. AP Evaluation

Original INT8 vs original PyTorch, with optional FP16 TRT reference:

```bash
CUDA_VISIBLE_DEVICES=7 python eval_dynamic_int8_trt_pytorch_compare.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --checkpoint /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/net_epoch_bestval_at21.pth \
  --engine original_heal_dynamic_plugin_int8.engine \
  --fp16-engine original_heal_dynamic_plugin_fp16.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --split val \
  --max-frames 0 \
  --require-num-agents 0 \
  --gpu 0 \
  --warmup 5 \
  --repeat 1 \
  --compare-raw-outputs \
  --engine-name trt_original_dynamic_int8 \
  --fp16-engine-name trt_original_dynamic_fp16 \
  --torch-name torch_original \
  --eval-output-root eval_outputs_int8 \
  --out original_dynamic_int8_eval.json
```

Pruned INT8 vs pruned PyTorch, with optional FP16 TRT reference:

```bash
CUDA_VISIBLE_DEVICES=7 python eval_dynamic_int8_trt_pytorch_compare.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --checkpoint /home/lixingfeng/UniAD_examine/HEAL/prune_model/pyramid/ga_prune_layer_quant/out/HeterBaseline_DAIR_camera_pyramid_bops40pct_run14/top_rerank_exports/rank030_bops36p59pct_rerank0p697345_cand5814/rank030_bops36p59pct_rerank0p697345_cand5814_pruned_model.pth \
  --engine pruned_heal_dynamic_plugin_int8.engine \
  --fp16-engine pruned_heal_dynamic_plugin_fp16.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --split val \
  --max-frames 0 \
  --require-num-agents 0 \
  --gpu 0 \
  --warmup 5 \
  --repeat 1 \
  --compare-raw-outputs \
  --engine-name trt_pruned_dynamic_int8 \
  --fp16-engine-name trt_pruned_dynamic_fp16 \
  --torch-name torch_pruned \
  --eval-output-root eval_outputs_int8 \
  --out pruned_dynamic_int8_eval.json
```

`CUDA_VISIBLE_DEVICES=7` makes the selected GPU appear as `cuda:0` inside the process, so `--gpu 0` is intentional.

## 12. Profile Analysis

Generate a TensorRT profile log:

```bash
TRT_ROOT=/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118 \
LD_LIBRARY_PATH=$TRT_ROOT/lib:$PWD/plugins/heal_dynamic_trt_plugins/build:$LD_LIBRARY_PATH \
$TRT_ROOT/bin/trtexec \
  --loadEngine=original_heal_dynamic_plugin_int8.engine \
  --staticPlugins=plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --dumpProfile \
  --profilingVerbosity=detailed \
  --separateProfileRun \
  > profile_original_dynamic_int8.txt 2>&1
```

Analyze it:

```bash
python analyze_int8_profile.py \
  --profile profile_original_dynamic_int8.txt \
  --out profile_original_dynamic_int8_summary.json
```

The parser estimates time/count by category:

- INT8 layers
- FP16 layers
- FP32/TF32 layers
- Reformatting CopyNode
- QuantizeLinear / DequantizeLinear
- BEVPoolDynamicTRT
- BEVWarpDynamicTRT

If Q/DQ/Reformat time is high, the next step is scale-aware INT8 plugin support.

## 13. Future Plugin INT8 Support

Do not claim plugin INT8 support by only adding `kINT8` to `supportsFormatCombination`.

Real plugin INT8 support requires:

- `BEVPoolDynamicTRT` supports `kINT8` feature input/output.
- `BEVWarpDynamicTRT` supports `kINT8` feature input/output.
- geometry inputs remain FP32/FP16.
- plugin fields carry input/output feature scales.
- bilinear interpolation and scatter/add use FP32 or FP16 accumulation.
- plugin output is requantized to INT8 with the correct output scale.
- ONNX Q/DQ marks the plugin boundary scales.
- raw output and AP are validated against FP16 TRT and PyTorch.

## 14. Common Errors

- `ModelOpt 找不到 plugin`: check `--plugins`, `LD_LIBRARY_PATH`, and that the plugin version in ONNX is `2`.
- `The model is already converted to float16`: use `export_dynamic_onnx_fp32.py` and quantize `*_fp32.onnx`, or rely on the quantization script's FP16-source guard, which switches `high_precision_dtype` to `fp32`.
- `No module named onnx.reference.custom_element_types`: `quantize_dynamic_onnx_modelopt.py` installs an in-process compatibility shim for the INT8 path. If you still see this error, confirm you are running the script from this directory and not calling `python -m modelopt.onnx.quantization` directly.
- `libnvinfer.so.10 not found`: export `TRT_ROOT` and prepend `${TRT_ROOT}/targets/x86_64-linux-gnu/lib` or `${TRT_ROOT}/lib`.
- `calibration shape 和 dynamic profile 不一致`: use `shape_profile_dynamic_agent.json`; the primary calibration pack should match `N=2` opt shape unless explicitly calibrating N=1.
- `Q/DQ ONNX 里 custom plugin 被错误量化`: check `*_quantization_meta.json` and `inspect_quantized_onnx.py`; plugin op types are excluded by default.
- `plugin 边界 Reformat 过多`: inspect `profile_dynamic_int8_summary.json`; plugin INT8 support is the next optimization step.
- `INT8 AP 大幅下降`: compare raw outputs against FP16 TRT first, then PyTorch, and consider excluding more geometry-sensitive ops.
- `dynamic N=1/N=2 某一类输入失败`: run benchmark separately with `--require-num-agents 1` and `--require-num-agents 2`.

## 15. Notes

This path is intentionally conservative. It prioritizes correctness and diagnosability over forcing every node to INT8. The expected validation order is:

1. FP16 dynamic TRT vs PyTorch.
2. INT8 dynamic TRT raw outputs vs FP16 dynamic TRT.
3. INT8 dynamic TRT AP vs FP16 dynamic TRT and PyTorch.
4. Profile analysis for Q/DQ/Reformat/plugin boundary overhead.
