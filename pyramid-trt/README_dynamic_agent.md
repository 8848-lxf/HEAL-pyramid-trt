# HEAL/Pyramid Dynamic-Agent TensorRT

This directory is an isolated TensorRT deployment path for HEAL/Pyramid. It does not modify `deploy_trt`, `opencood`, `prune_model/pyramid`, or `ckpts`.

The goal is a fixed image-size, true dynamic-agent engine:

- Fixed image: `288x512`, one camera.
- Dynamic agents: `N in [1, 2]`.
- Engine inputs use real `N`, not fixed-2 padding:
  `imgs`, `rots`, `trans`, `intrins`, `post_rots`, `post_trans`, `pairwise_t_matrix`.
- `pairwise_t_matrix` profile is `[1,N,N,4,4]`.
- Occupancy outputs keep dynamic `N`; detection heads remain ego-only `[1,C,128,256]`.

Compared with the old `deploy_trt` flow, this path removes the fixed `record_len=[2]` wrapper and does not require `agent_mask=[1,0]` for 1-agent samples. Fusion is exported as a dynamic tensor path: warp all real agents to ego, softmax along the agent dimension, then reduce over that dimension.

## 1. Compile Dynamic Plugins

```bash
cd /home/lixingfeng/UniAD_examine/HEAL/prune_model/pyramid-trt/plugins/heal_dynamic_trt_plugins
TRT_ROOT=/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118 CUDA_ARCHS="89;90" ./build_plugins.sh
```

The plugin library is:

```text
plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so
```

Plugin ops use empty namespace and version `2`:

- `Inverse3x3TRT`
- `SE3InverseTRT`
- `BEVPoolDynamicTRT`
- `BEVWarpDynamicTRT`

## 2. Prepare Dynamic Inputs

```bash
cd /home/lixingfeng/UniAD_examine/HEAL/prune_model/pyramid-trt
python prepare_dynamic_inputs.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --split val \
  --out-dir deploy_inputs_dynamic_val \
  --max-frames 128 \
  --require-num-agents 0
```

This writes mixed 1-agent and 2-agent `.npz` files without padding, plus `shape_profile_dynamic_agent.json`.
For 1-agent samples, dataloader-padded `pairwise_t_matrix` is sliced offline to
`[1,1,1,4,4]`; skipped frames and reasons are written to
`deploy_inputs_dynamic_val_skipped.json`.

## 3. Export Original Dynamic ONNX

```bash
CUDA_VISIBLE_DEVICES=7 python export_dynamic_onnx.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --checkpoint /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/net_epoch_bestval_at21.pth \
  --out original_heal_dynamic_plugin.onnx \
  --device cuda:0 \
  --example-npz deploy_inputs_dynamic_val/frame_000000.npz
```

## 4. Export Pruned Dynamic ONNX

```bash
CUDA_VISIBLE_DEVICES=7 python export_dynamic_onnx.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --checkpoint /home/lixingfeng/UniAD_examine/HEAL/prune_model/pyramid/ga_prune_layer_quant/out/HeterBaseline_DAIR_camera_pyramid_bops40pct_run14/top_rerank_exports/rank030_bops36p59pct_rerank0p697345_cand5814/rank030_bops36p59pct_rerank0p697345_cand5814_pruned_model.pth \
  --out pruned_heal_dynamic_plugin.onnx \
  --device cuda:0 \
  --example-npz deploy_inputs_dynamic_val/frame_000000.npz
```

Use a 2-agent example if possible. The exported axes still allow `N=1`.
If `frame_000000.npz` is a 1-agent sample after regenerating dynamic inputs,
the exporter now scans sibling `.npz` files and automatically switches to a
real 2-agent example unless `--prefer-num-agents 0` or `--require-num-agents 1`
is set. This does not pad inputs and does not make the ONNX fixed-2; it only
chooses a better tracing sample while keeping dynamic axes.

## 5. Inspect ONNX

```bash
python inspect_dynamic_onnx.py --onnx original_heal_dynamic_plugin.onnx --check --fail-on-forbidden
```

The forbidden op count should be zero for `GridSample`, `AffineGrid`, `Sequence*`, `Loop`, `aten::`, `org.pytorch`, and inverse/linalg ops other than the allowed plugins.

## 6. Build Dynamic Engines

Original:

```bash
CUDA_VISIBLE_DEVICES=7 \
TRT_ROOT=/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118 \
ONNX_PATH=original_heal_dynamic_plugin.onnx \
ENGINE_PATH=original_heal_dynamic_plugin_fp16.engine \
PLUGIN_SO=plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
SHAPE_PROFILE=shape_profile_dynamic_agent.json \
./build_engine_dynamic_fp16.sh
```

Pruned:

```bash
CUDA_VISIBLE_DEVICES=7 \
TRT_ROOT=/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118 \
ONNX_PATH=pruned_heal_dynamic_plugin.onnx \
ENGINE_PATH=pruned_heal_dynamic_plugin_fp16.engine \
PLUGIN_SO=plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
SHAPE_PROFILE=shape_profile_dynamic_agent.json \
./build_engine_dynamic_fp16.sh
```

Set `SERIALIZE_PLUGINS=1` only when you want TensorRT to serialize the plugin library into the plan. The plugin library exports `getCreators` and `setLoggerFinder`; the default path still uses `--staticPlugins`.

## 7. Benchmark

Before importing Python TensorRT, make the TensorRT shared libraries visible:

```bash
export TRT_ROOT=/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118
export LD_LIBRARY_PATH=${TRT_ROOT}/targets/x86_64-linux-gnu/lib:${TRT_ROOT}/lib:${LD_LIBRARY_PATH:-}
```

Mixed 1-agent and 2-agent:

```bash
python run_dynamic_trt_benchmark.py \
  --engine original_heal_dynamic_plugin_fp16.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --input-dir deploy_inputs_dynamic_val \
  --warmup 20 \
  --repeat 1 \
  --require-num-agents 0 \
  --summary benchmark_original_dynamic.json
```

Only 1-agent:

```bash
python run_dynamic_trt_benchmark.py \
  --engine original_heal_dynamic_plugin_fp16.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --input-dir deploy_inputs_dynamic_val \
  --warmup 20 \
  --repeat 100 \
  --require-num-agents 1 \
  --summary benchmark_original_dynamic_1agent.json
```

Only 2-agent:

```bash
python run_dynamic_trt_benchmark.py \
  --engine original_heal_dynamic_plugin_fp16.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --input-dir deploy_inputs_dynamic_val \
  --warmup 20 \
  --repeat 100 \
  --require-num-agents 2 \
  --summary benchmark_original_dynamic_2agent.json
```

## 8. Raw Output Alignment

Original engine vs original PyTorch wrapper:

```bash
python eval_dynamic_trt_pytorch_compare.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --checkpoint /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/net_epoch_bestval_at21.pth \
  --engine original_heal_dynamic_plugin_fp16.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --split val \
  --max-frames 128 \
  --require-num-agents 0 \
  --compare-raw-outputs \
  --engine-name trt_original_dynamic \
  --torch-name torch_original_wrapper \
  --out dynamic_original_raw_compare.json
```

This compares `cls_preds`, `reg_preds`, `dir_preds`, and `occ_single_0/1/2` with max/mean absolute differences.

## 9. AP Evaluation

Pruned engine vs pruned PyTorch wrapper:

```bash
python eval_dynamic_trt_pytorch_compare.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --checkpoint /home/lixingfeng/UniAD_examine/HEAL/prune_model/pyramid/ga_prune_layer_quant/out/HeterBaseline_DAIR_camera_pyramid_bops40pct_run14/top_rerank_exports/rank030_bops36p59pct_rerank0p697345_cand5814/rank030_bops36p59pct_rerank0p697345_cand5814_pruned_model.pth \
  --engine pruned_heal_dynamic_plugin_fp16.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --split val \
  --max-frames 0 \
  --require-num-agents 0 \
  --engine-name trt_pruned_dynamic \
  --torch-name torch_pruned_wrapper \
  --eval-output-root eval_outputs \
  --out dynamic_pruned_eval.json
```

Use `--require-num-agents 1` or `--require-num-agents 2` to evaluate one subset only.

## 10. Common Errors

- `libnvinfer.so.10` or `libnvinfer_plugin.so.10 not found`: run the `export TRT_ROOT=...` and `export LD_LIBRARY_PATH=...` commands above before Python benchmark/eval. The Python scripts also try to preload these libraries from `--trt-root`, but setting `LD_LIBRARY_PATH` is the most reliable path for the TensorRT Python package import.
- `plugin creator not found`: rebuild `plugins/heal_dynamic_trt_plugins`, load the matching `.so`, and confirm the ONNX uses plugin version `2`.
- Engine/plugin version mismatch: do not reuse old `deploy_trt` plugin libraries with dynamic ONNX.
- CUDA OOM or wrong GPU: set `CUDA_VISIBLE_DEVICES` before export/build/benchmark and pass `--device cuda:0` for export.
- Dynamic profile shape mismatch: check that `.npz` uses real `[N,...]` and `pairwise_t_matrix` is `[1,N,N,4,4]`.
- Python `int` fixed N in wrapper: run `inspect_dynamic_onnx.py` and confirm `imgs` has `num_agents` on axis 0 and `pairwise_t_matrix` has `num_agents` on axes 1 and 2.

## Notes

The first correctness target is original dynamic TRT vs original PyTorch wrapper. After raw outputs are close, use the same flow for the pruned checkpoint. The scripts intentionally fail rather than silently padding 1-agent samples to 2 agents.
