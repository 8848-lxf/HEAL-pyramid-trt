#!/usr/bin/env python3
"""Benchmark a dynamic-agent INT8(EQ)+FP16 TensorRT engine.

The runner is identical to the FP16 dynamic runner because explicit Q/DQ INT8
engines expose the same input/output bindings.

Example:
python run_dynamic_trt_int8_benchmark.py \
  --engine original_heal_dynamic_plugin_int8.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --input-dir deploy_inputs_dynamic_val \
  --warmup 20 \
  --repeat 100 \
  --require-num-agents 0 \
  --summary benchmark_original_dynamic_int8.json
"""

from run_dynamic_trt_benchmark import main


if __name__ == "__main__":
    main()
