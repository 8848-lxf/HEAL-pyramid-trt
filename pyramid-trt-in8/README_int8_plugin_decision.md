# Dynamic INT8 Plugin Decision Tool

这个工具用于判断当前 HEAL/Pyramid dynamic-agent INT8 engine 是否值得继续开发真正的 INT8 plugin，尤其是 `BEVPoolDynamicTRT` 和 `BEVWarpDynamicTRT`。

它不会修改 ONNX、engine 或 plugin，只会调用已有 benchmark/eval 脚本和 `trtexec` profile，生成分析报告。

## 输出目录

默认输出：

```text
outputs/int8_plugin_decision/<run_name>/
  run_config.json
  decision_summary.json
  decision_report.md
  benchmark/
  profile/
  eval/
  commands/
```

`decision_summary.json` 给机器读，`decision_report.md` 给人读。所有子进程命令都会保存到 `commands/`，stdout/stderr 会保存到对应 log。

## 运行示例

```bash
cd /home/lixingfeng/UniAD_examine/HEAL/prune_model/pyramid-trt-in8
source env_int8.sh

CUDA_VISIBLE_DEVICES=6 python validate_int8_plugin_need.py \
  --fp16-engine ../pyramid-trt/original_heal_dynamic_plugin_fp16.engine \
  --int8-engine original_heal_dynamic_plugin_int8.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --input-dir deploy_inputs_dynamic_val \
  --shape-profile shape_profile_dynamic_agent.json \
  --trt-root /home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118 \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --checkpoint /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/net_epoch_bestval_at21.pth \
  --gpu 0 \
  --max-eval-frames 100 \
  --warmup 20 \
  --repeat 100 \
  --profile-iterations 500 \
  --output-root outputs \
  --run-name original_int8_plugin_decision_debug100
```

先只生成命令、不实际运行：

```bash
python validate_int8_plugin_need.py \
  --fp16-engine ../pyramid-trt/original_heal_dynamic_plugin_fp16.engine \
  --int8-engine original_heal_dynamic_plugin_int8.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --input-dir deploy_inputs_dynamic_val \
  --shape-profile shape_profile_dynamic_agent.json \
  --trt-root /home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118 \
  --dry-run
```

## 默认执行内容

- benchmark：分别跑 FP16/INT8 的 N=1、N=2、mixed。
- profile：分别跑 FP16/INT8 的 N=1、N=2。
- eval：如果提供 `--config` 和 `--checkpoint`，默认只跑 100 帧 mixed，并启用 raw output 对齐。

不会默认跑完整 1248 帧验证集。需要更大评估时手动调高 `--max-eval-frames`。

## 决策逻辑

报告会输出：

```json
{
  "should_implement_int8_plugin": true,
  "confidence": "medium",
  "primary_bottleneck": "plugin_boundary_reformat",
  "next_action": "..."
}
```

主要判断规则：

- 如果 INT8 AP 或 raw output 已经明显劣化，优先做敏感层排除、head 保持 FP16、插件边界保持 FP16，不建议先写 INT8 plugin。
- 如果 INT8 精度接近 FP16，且 plugin 前后 Q/DQ/Reformat/Cast 占比超过 10%，才建议开发 scale-aware INT8 plugin。
- 如果 plugin 本体耗时高但边界转换不高，优先优化 plugin CUDA kernel/memory access。
- 如果 wall time 远大于 engine time，优先优化 Python/H2D/D2H/postprocess。

## 常见问题

- `libnvinfer.so.10 not found`：确认 `source env_int8.sh`，或设置 `LD_LIBRARY_PATH=$TRT_ROOT/lib:$PWD/plugins/heal_dynamic_trt_plugins/build:$LD_LIBRARY_PATH`。
- profile 失败：脚本会记录错误并继续生成报告，除非使用 `--strict-profile`。
- 没有 AP/raw diff：需要传 `--config` 和 `--checkpoint`，否则 eval 阶段会跳过。
- trtexec 随机输入导致 plugin 失败：报告仍会基于 benchmark 和 eval 给出低置信度判断。
