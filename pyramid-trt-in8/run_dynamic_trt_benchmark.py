#!/usr/bin/env python3
"""Benchmark a true dynamic-agent HEAL/Pyramid TensorRT engine.

Example:
python run_dynamic_trt_benchmark.py \
  --engine original_heal_dynamic_plugin_fp16.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --input-dir deploy_inputs_dynamic_val \
  --warmup 20 \
  --repeat 100 \
  --require-num-agents 0 \
  --summary benchmark_original_dynamic.json
"""

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from path_utils import (
    default_run_name,
    explicit_flag,
    infer_precision,
    make_run_dir,
    normalize_model_name,
    run_config,
    tee_stdout_stderr,
    timestamp,
    write_json,
)


TRT_DIR = Path(__file__).resolve().parent
DEFAULT_TRT_ROOT = Path("/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118")
INPUT_NAMES = ("imgs", "rots", "trans", "intrins", "post_rots", "post_trans", "pairwise_t_matrix")


def _trt_lib_dirs(trt_root):
    trt_root = Path(trt_root).expanduser()
    return [
        trt_root / "lib",
        trt_root / "lib64",
        trt_root / "targets" / "x86_64-linux-gnu" / "lib",
    ]


def preload_trt_libraries(trt_root=None):
    trt_root = Path(trt_root or os.environ.get("TRT_ROOT") or DEFAULT_TRT_ROOT).expanduser()
    lib_dirs = [
        lib_dir for lib_dir in _trt_lib_dirs(trt_root)
        if lib_dir.is_dir()
    ]
    if lib_dirs:
        old_ld = os.environ.get("LD_LIBRARY_PATH", "")
        prefix = ":".join(str(path) for path in lib_dirs)
        os.environ["LD_LIBRARY_PATH"] = prefix + (":" + old_ld if old_ld else "")
    loaded = []
    mode = ctypes.RTLD_GLOBAL | getattr(os, "RTLD_NOW", 0)
    for soname in ("libnvinfer.so.10", "libnvinfer_plugin.so.10"):
        for lib_dir in lib_dirs:
            path = lib_dir / soname
            if path.is_file():
                ctypes.CDLL(str(path), mode=mode)
                loaded.append(str(path))
                break
    return loaded


def import_trt_cuda(trt_root=None):
    loaded = preload_trt_libraries(trt_root)
    old_flags = sys.getdlopenflags()
    sys.setdlopenflags(old_flags | ctypes.RTLD_GLOBAL | getattr(os, "RTLD_NOW", 0))
    try:
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401
    except Exception as exc:
        hint_root = Path(trt_root or os.environ.get("TRT_ROOT") or DEFAULT_TRT_ROOT)
        hint_lib = hint_root / "targets" / "x86_64-linux-gnu" / "lib"
        raise RuntimeError(
            "TensorRT and pycuda are required on the deployment host: {}. "
            "Try: export TRT_ROOT={} && export LD_LIBRARY_PATH={}:$LD_LIBRARY_PATH. "
            "Preloaded TRT libs: {}".format(exc, hint_root, hint_lib, loaded)
        )
    finally:
        sys.setdlopenflags(old_flags)
    return trt, cuda


def split_plugins(value):
    if not value:
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def resolve_path(path, base=TRT_DIR):
    path = Path(path).expanduser()
    return path if path.is_absolute() else base / path


def load_plugins(trt, logger, plugins):
    for plugin in split_plugins(plugins):
        plugin_path = resolve_path(plugin)
        if not plugin_path.is_file():
            raise FileNotFoundError("TensorRT plugin library not found: {}".format(plugin_path))
        ctypes.CDLL(str(plugin_path), mode=ctypes.RTLD_GLOBAL)
        trt.init_libnvinfer_plugins(logger, "")
        registry = trt.get_plugin_registry()
        if hasattr(registry, "load_library"):
            registry.load_library(str(plugin_path))
        print("[benchmark] loaded plugin:", plugin_path)


def trt_dtype_to_np(trt, dtype):
    if dtype == trt.float32:
        return np.float32
    if dtype == trt.float16:
        return np.float16
    if dtype == trt.int32:
        return np.int32
    if dtype == trt.bool:
        return np.bool_
    raise TypeError("Unsupported TensorRT dtype: {}".format(dtype))


def load_engine(trt, logger, engine_path):
    engine_path = resolve_path(engine_path)
    with engine_path.open("rb") as f, trt.Runtime(logger) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError("Failed to deserialize TensorRT engine: {}".format(engine_path))
    return engine


def io_names(trt, engine):
    inputs, outputs = [], []
    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            inputs.append(name)
        else:
            outputs.append(name)
    return inputs, outputs


def load_samples(input_dir, limit):
    paths = sorted(resolve_path(input_dir).glob("*.npz"))
    if limit and limit > 0:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError("No .npz files found under {}".format(input_dir))
    return paths


def infer_num_agents(npz):
    if "imgs" in npz:
        return int(np.asarray(npz["imgs"]).shape[0])
    raise KeyError("npz does not contain imgs")


def prepare_input_array(name, npz, dtype, num_agents):
    if name in npz:
        arr = np.asarray(npz[name])
    elif name == "agent_mask":
        arr = np.ones((num_agents,), dtype=np.float32)
    else:
        raise KeyError("TensorRT input '{}' not found in npz keys {}".format(name, sorted(npz.keys())))
    return np.ascontiguousarray(arr.astype(dtype, copy=False))


def percentile_summary(values):
    if not values:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p90_ms": 0.0, "p99_ms": 0.0, "fps": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    return {
        "mean_ms": mean,
        "median_ms": float(np.percentile(arr, 50)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "fps": 1000.0 / mean if mean > 0 else 0.0,
    }


class DynamicTrtRunner:
    def __init__(self, args):
        self.trt, self.cuda = import_trt_cuda(args.trt_root)
        self.logger = self.trt.Logger(self.trt.Logger.INFO)
        load_plugins(self.trt, self.logger, args.plugins)
        self.engine = load_engine(self.trt, self.logger, args.engine)
        self.context = self.engine.create_execution_context()
        self.input_names, self.output_names = io_names(self.trt, self.engine)
        self.stream = self.cuda.Stream()
        print("[benchmark] inputs:", self.input_names)
        print("[benchmark] outputs:", self.output_names)

    def run(self, sample_path):
        wall_start = time.perf_counter()
        prepare_start = time.perf_counter()
        with np.load(str(sample_path)) as data:
            npz = {key: data[key] for key in data.files}
        num_agents = infer_num_agents(npz)
        host_inputs = {}
        for name in self.input_names:
            dtype = trt_dtype_to_np(self.trt, self.engine.get_tensor_dtype(name))
            host_inputs[name] = prepare_input_array(name, npz, dtype, num_agents)
        input_prepare_ms = (time.perf_counter() - prepare_start) * 1000.0

        device_buffers = {}
        host_outputs = {}

        h2d_start = self.cuda.Event()
        h2d_end = self.cuda.Event()
        infer_start = self.cuda.Event()
        infer_end = self.cuda.Event()
        d2h_start = self.cuda.Event()
        d2h_end = self.cuda.Event()

        host_execute_start = time.perf_counter()
        h2d_start.record(self.stream)
        for name, arr in host_inputs.items():
            self.context.set_input_shape(name, arr.shape)
            device_buffers[name] = self.cuda.mem_alloc(arr.nbytes)
            self.cuda.memcpy_htod_async(device_buffers[name], arr, self.stream)
            self.context.set_tensor_address(name, int(device_buffers[name]))
        h2d_end.record(self.stream)

        for name in self.output_names:
            dtype = trt_dtype_to_np(self.trt, self.engine.get_tensor_dtype(name))
            shape = tuple(int(dim) for dim in self.context.get_tensor_shape(name))
            if any(dim < 0 for dim in shape):
                raise RuntimeError("Output '{}' still has unresolved shape {}".format(name, shape))
            arr = np.empty(shape, dtype=dtype)
            host_outputs[name] = arr
            device_buffers[name] = self.cuda.mem_alloc(arr.nbytes)
            self.context.set_tensor_address(name, int(device_buffers[name]))

        infer_start.record(self.stream)
        ok = self.context.execute_async_v3(stream_handle=self.stream.handle)
        infer_end.record(self.stream)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed for {}".format(sample_path))

        d2h_start.record(self.stream)
        for name in self.output_names:
            self.cuda.memcpy_dtoh_async(host_outputs[name], device_buffers[name], self.stream)
        d2h_end.record(self.stream)
        self.stream.synchronize()

        host_total_ms = (time.perf_counter() - host_execute_start) * 1000.0
        wall_total_ms = (time.perf_counter() - wall_start) * 1000.0
        timings = {
            "input_prepare": input_prepare_ms,
            "h2d": float(h2d_start.time_till(h2d_end)),
            "engine_infer": float(infer_start.time_till(infer_end)),
            "d2h": float(d2h_start.time_till(d2h_end)),
            "host_h2d_execute_d2h": host_total_ms,
            "wall_total_no_dataloader": wall_total_ms,
        }
        return num_agents, host_outputs, timings


def run_benchmark(args):
    samples = load_samples(args.input_dir, args.limit)
    require_num_agents = int(args.require_num_agents or 0)
    if require_num_agents:
        filtered = []
        for path in samples:
            with np.load(str(path)) as data:
                n = infer_num_agents(data)
            if n == require_num_agents:
                filtered.append(path)
        samples = filtered
        if not samples:
            raise RuntimeError("No {}-agent samples found in {}".format(require_num_agents, args.input_dir))

    runner = DynamicTrtRunner(args)
    save_dir = resolve_path(args.save_outputs) if args.save_outputs else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    timing_values = {
        "input_prepare": [],
        "h2d": [],
        "engine_infer": [],
        "d2h": [],
        "host_h2d_execute_d2h": [],
        "wall_total_no_dataloader": [],
    }
    agent_counts = {}
    saved_outputs = 0

    for _ in range(max(0, args.warmup)):
        runner.run(samples[0])

    for repeat_idx in range(max(1, args.repeat)):
        for sample in samples:
            n, outputs, timings = runner.run(sample)
            agent_counts[n] = agent_counts.get(n, 0) + 1
            for key, value in timings.items():
                timing_values[key].append(value)
            if save_dir:
                np.savez_compressed(save_dir / (sample.stem + "_trt_outputs.npz"), **outputs)
                saved_outputs += 1
        print("[benchmark] repeat {} done, frames={}".format(repeat_idx + 1, len(samples)))

    summary = {
        "engine": str(args.engine),
        "plugins": split_plugins(args.plugins),
        "input_dir": str(args.input_dir),
        "num_frames": len(samples),
        "warmup": int(args.warmup),
        "repeat": int(args.repeat),
        "require_num_agents": int(args.require_num_agents),
        "agent_counts": agent_counts,
        "input_names": runner.input_names,
        "output_names": runner.output_names,
        "timings": {key: percentile_summary(value) for key, value in timing_values.items()},
        "saved_outputs": saved_outputs,
    }
    out_path = resolve_path(args.summary)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    run_config_path = getattr(args, "run_config_path", None)
    if run_config_path:
        write_json(
            run_config_path,
            run_config(
                args,
                output_files={
                    "summary": str(out_path.resolve()),
                    "log": str(Path(args.log_file).resolve()) if getattr(args, "log_file", None) else None,
                    "saved_outputs": str(save_dir.resolve()) if save_dir else None,
                },
                extra={"script": Path(__file__).name, "run_dir": str(Path(args.run_dir).resolve()) if getattr(args, "run_dir", None) else None},
            ),
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("[benchmark] summary:", out_path)
    if run_config_path:
        print("[benchmark] run config:", Path(run_config_path).resolve())


def resolve_benchmark_outputs(args):
    legacy_summary = explicit_flag("--summary")
    model_name = normalize_model_name(args.model_name, args.engine)
    precision = args.precision or infer_precision(args.engine, default="int8")
    if legacy_summary:
        summary_path = resolve_path(args.summary)
        print("[benchmark][warning] --summary is legacy explicit output; consider --output-root outputs --run-name ...")
        run_dir = summary_path.parent
        if summary_path.exists() and not args.overwrite:
            raise FileExistsError("summary exists and --overwrite was not set: {}".format(summary_path))
    else:
        run_name = args.run_name or default_run_name(model_name, precision, "benchmark", ts=timestamp())
        run_dir = make_run_dir(args.output_root, ("benchmark", model_name, precision), run_name=run_name, overwrite=args.overwrite)
        summary_path = run_dir / "benchmark_summary.json"
    if args.save_outputs == "__DEFAULT__":
        args.save_outputs = str(run_dir / "saved_outputs")
    log_file = resolve_path(args.log_file) if args.log_file else (run_dir / "benchmark.log")
    args.summary = str(summary_path)
    args.run_dir = str(run_dir)
    args.log_file = str(log_file)
    args.run_config_path = str(run_dir / "run_config.json")
    args.model_name = model_name
    args.precision = precision
    return args


def parse_args():
    parser = argparse.ArgumentParser(description="Run dynamic-agent HEAL/Pyramid TensorRT benchmark.")
    parser.add_argument("--engine", required=True)
    parser.add_argument("--trt-root", default=os.environ.get("TRT_ROOT", str(DEFAULT_TRT_ROOT)))
    parser.add_argument("--plugins", default="plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--require-num-agents", type=int, default=0, help="0 keeps both N=1 and N=2 samples.")
    parser.add_argument("--save-outputs", nargs="?", const="__DEFAULT__", default=None)
    parser.add_argument("--summary", default=None, help="Legacy explicit summary path. If omitted, writes under --output-root.")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--model-name", default="auto", choices=["auto", "original", "pruned"])
    parser.add_argument("--precision", default=None, choices=["fp16", "int8"])
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = resolve_benchmark_outputs(parse_args())
    with tee_stdout_stderr(args.log_file):
        run_benchmark(args)


if __name__ == "__main__":
    main()
