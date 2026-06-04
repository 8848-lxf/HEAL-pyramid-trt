# Organized Outputs For Dynamic-Agent INT8

This directory now writes new artifacts under:

```text
outputs/
```

Legacy flat paths are still accepted when you explicitly pass flags such as `--out`, `--output`, `--summary`, `ENGINE_PATH`, or `BUILD_LOG`.

## Directory Layout

```text
outputs/
  calib/<run_name>/
  onnx/original/fp32/<run_name>/
  onnx/original/int8_qdq/<run_name>/
  onnx/pruned/fp32/<run_name>/
  onnx/pruned/int8_qdq/<run_name>/
  engines/original/int8/<run_name>/
  engines/pruned/int8/<run_name>/
  benchmark/original/int8/<run_name>/
  benchmark/pruned/int8/<run_name>/
  eval/original/<run_name>/
  eval/pruned/<run_name>/
  profiles/original/int8/<run_name>/
  profiles/pruned/int8/<run_name>/
  archive/legacy_root_files_<timestamp>/
```

Each run directory stores a `run_config.json` where practical. It records the command, working directory, Python executable, timestamp, environment hints, and output files.

## Calibration

Default output:

```text
outputs/calib/<run_name>/
  calib_data_dynamic_agent_mixed.npz
  calib_data_dynamic_agent_mixed_n1.npz
  calib_data_dynamic_agent_mixed_n2.npz
  calib_data_dynamic_agent_mixed_meta.json
  calib_meta.json
  run_config.json
```

Command:

```bash
python prepare_int8_calib_data.py \
  --input-dir deploy_inputs_dynamic_val \
  --output-root outputs \
  --run-name scene_or_default_calib_256 \
  --max-samples 256 \
  --require-num-agents 0 \
  --prefer-balanced
```

If you pass `--out some_file.npz`, that explicit path is respected and a legacy warning is printed.

## FP32 ONNX

Default output:

```text
outputs/onnx/<model_name>/fp32/<run_name>/
  <model_name>_heal_dynamic_plugin_fp32.onnx
  <model_name>_heal_dynamic_plugin_fp32.export_meta.json
  <model_name>_heal_dynamic_plugin_fp32.int8_fp32_export_meta.json
  run_config.json
  export.log
```

Example original export:

```bash
CUDA_VISIBLE_DEVICES=7 python export_dynamic_onnx_fp32.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --checkpoint /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/net_epoch_bestval_at21.pth \
  --output-root outputs \
  --model-name original \
  --run-name original_fp32_default \
  --device cuda:0 \
  --example-npz deploy_inputs_dynamic_val/frame_000000.npz
```

## INT8 QDQ ONNX

Default output:

```text
outputs/onnx/<model_name>/int8_qdq/<run_name>/
  <model_name>_heal_dynamic_plugin_int8_qdq.onnx
  <model_name>_heal_dynamic_plugin_int8_qdq_inspect.json
  <model_name>_heal_dynamic_plugin_int8_qdq_quantization_meta.json
  quantization_meta.json
  run_config.json
  quantize.log
  intermediate/    # only when --keep-intermediate is used
```

Quantize original:

```bash
python quantize_dynamic_onnx_modelopt.py \
  --onnx outputs/onnx/original/fp32/<run>/original_heal_dynamic_plugin_fp32.onnx \
  --output-root outputs \
  --model-name original \
  --run-name original_int8_qdq_default \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --calib-data outputs/calib/scene_or_default_calib_256/calib_data_dynamic_agent_mixed.npz \
  --shape-profile shape_profile_dynamic_agent.json \
  --op-types-to-exclude MatMul \
  --simplify
```

If you pass `--output some_model.onnx`, that explicit output path is respected.

## INT8 Engine

Default output when `ENGINE_PATH` is not set:

```text
outputs/engines/<model_name>/int8/<engine_run_name>/
  <model_name>_heal_dynamic_plugin_int8.engine
  build_dynamic_int8.log
  engine_meta.json
  trtexec_command.txt
  profile_<model_name>_dynamic_int8.txt    # if PROFILE_AFTER_BUILD=1
```

Build original INT8 engine:

```bash
CUDA_VISIBLE_DEVICES=6 \
TRT_ROOT=/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118 \
ONNX_PATH=outputs/onnx/original/int8_qdq/original_int8_qdq_default/original_heal_dynamic_plugin_int8_qdq.onnx \
PLUGIN_SO=plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
SHAPE_PROFILE=shape_profile_dynamic_agent.json \
OUTPUT_ROOT=outputs \
MODEL_NAME=original \
ENGINE_RUN_NAME=original_int8_default \
SERIALIZE_PLUGINS=1 \
SKIP_INFERENCE=1 \
./build_engine_dynamic_int8.sh
```

If `ENGINE_PATH` is set, the script uses that path and prints a legacy-output warning.

## Benchmark

Default output:

```text
outputs/benchmark/<model_name>/<precision>/<run_name>/
  benchmark_summary.json
  run_config.json
  benchmark.log
  saved_outputs/    # when --save-outputs is used
```

Command:

```bash
python run_dynamic_trt_int8_benchmark.py \
  --engine outputs/engines/original/int8/original_int8_default/original_heal_dynamic_plugin_int8.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --input-dir deploy_inputs_dynamic_val \
  --output-root outputs \
  --model-name original \
  --precision int8 \
  --run-name original_int8_benchmark_full \
  --warmup 20 \
  --repeat 100 \
  --require-num-agents 0
```

If you pass `--summary benchmark.json`, that explicit summary path is respected.

## Evaluation

Default output:

```text
outputs/eval/<model_name>/<run_name>/
  summary.json
  raw_output_compare.json
  trt_int8_engine_metrics.json
  trt_fp16_engine_metrics.json
  torch_model_metrics.json
  run_config.json
  eval.log
```

Command:

```bash
CUDA_VISIBLE_DEVICES=6 python eval_dynamic_int8_trt_pytorch_compare.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --checkpoint /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/net_epoch_bestval_at21.pth \
  --engine outputs/engines/original/int8/original_int8_default/original_heal_dynamic_plugin_int8.engine \
  --fp16-engine ../pyramid-trt/original_heal_dynamic_plugin_fp16.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --split val \
  --max-frames 0 \
  --require-num-agents 0 \
  --gpu 0 \
  --warmup 5 \
  --repeat 1 \
  --compare-raw-outputs \
  --output-root outputs \
  --model-name original \
  --run-name original_int8_vs_fp16_vs_torch_fullval
```

If `--eval-output-root` or `--out` is explicitly passed, those paths are respected, but metrics are still written inside a single run directory.

## Profile Analysis

Default output:

```text
outputs/profiles/<model_name>/int8/<run_name>/
  profile_summary.json
  <copied_profile_log>.txt
  run_config.json
```

Command:

```bash
python analyze_int8_profile.py \
  --profile outputs/engines/original/int8/original_int8_default/profile_original_dynamic_int8.txt \
  --output-root outputs \
  --model-name original \
  --run-name original_int8_profile_default
```

## Run Names And Overwrite

All organized scripts accept:

```text
--output-root outputs
--run-name <name>
--model-name original|pruned|auto
--overwrite
```

When `--run-name` is omitted, a timestamped name is created. If the target run directory already exists and `--overwrite` is not set, a numeric suffix is appended instead of overwriting.

## Archive Legacy Root Files

Preview:

```bash
python organize_existing_outputs.py --dry-run
```

Move files:

```bash
python organize_existing_outputs.py --apply
```

The archive goes to:

```text
outputs/archive/legacy_root_files_<timestamp>/
  manifest.json
```

The script does not move source scripts, `plugins/`, `deploy_inputs_dynamic_val/`, README files, `outputs/`, or `__pycache__/`.
