#!/usr/bin/env python3
"""Evaluate a dynamic-agent TensorRT engine against the matching PyTorch model.

Example:
python eval_dynamic_trt_pytorch_compare.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --checkpoint /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/net_epoch_bestval_at21.pth \
  --engine original_heal_dynamic_plugin_fp16.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --split val \
  --max-frames 128 \
  --require-num-agents 0 \
  --compare-raw-outputs \
  --out dynamic_original_eval.json

--------------------------------------------------------------------------
cd /home/lixingfeng/UniAD_examine/HEAL/prune_model/pyramid-trt

export TRT_ROOT=/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118
export LD_LIBRARY_PATH=${TRT_ROOT}/targets/x86_64-linux-gnu/lib:${TRT_ROOT}/lib:${LD_LIBRARY_PATH:-}

CUDA_VISIBLE_DEVICES=7 python eval_dynamic_trt_pytorch_compare.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --checkpoint /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/net_epoch_bestval_at21.pth \
  --engine original_heal_dynamic_plugin_fp16.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --split val \
  --max-frames 0 \
  --scan-frames 0 \
  --require-num-agents 0 \
  --warmup 5 \
  --repeat 1 \
  --gpu 0 \
  --engine-name trt_original_dynamic \
  --torch-name torch_original_wrapper \
  --eval-output-root eval_outputs_dynamic_full_val \
  --out dynamic_original_full_val_eval.json

"""

import argparse
import ctypes
import importlib
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch


TRT_DIR = Path(__file__).resolve().parent
DEFAULT_TRT_ROOT = Path("/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118")
HEAL_ROOT = TRT_DIR.parents[1]
PYRAMID_DIR = HEAL_ROOT / "prune_model" / "pyramid"
for path in (TRT_DIR, HEAL_ROOT, PYRAMID_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from common import load_hypes, make_dataset_and_loader, to_device  # noqa: E402
from export_dynamic_onnx import (  # noqa: E402
    DynamicAgentExportWrapper,
    _first_camera_modality_name,
    _record_crop_params,
    install_plugin_patches,
    load_model_and_hypes,
    move_plain_tensor_attrs,
)
from prepare_dynamic_inputs import extract_npz, normalize_hype_data_paths, total_agents  # noqa: E402
from opencood.utils import eval_utils, box_utils  # noqa: E402


OUTPUT_NAMES = ("cls_preds", "reg_preds", "dir_preds", "occ_single_0", "occ_single_1", "occ_single_2")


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


def parse_float_list(text):
    return [float(item.strip()) for item in str(text).split(",") if item.strip()]


def make_result_stat(thresholds):
    return {threshold: {"tp": [], "fp": [], "gt": 0, "score": []} for threshold in thresholds}


def update_result_stat(result_stat, post_result, thresholds):
    pred_box_tensor, pred_score, gt_box_tensor = post_result
    for threshold in thresholds:
        eval_utils.caluclate_tp_fp(pred_box_tensor, pred_score, gt_box_tensor, result_stat, threshold)


def calculate_ap(result_stat, thresholds):
    metrics = {}
    for threshold in thresholds:
        key = "AP@{:.2f}".format(threshold)
        stat = result_stat[threshold]
        if stat["gt"] == 0 or len(stat["score"]) == 0:
            metrics[key] = 0.0
        else:
            ap, _, _ = eval_utils.calculate_ap(result_stat, threshold)
            metrics[key] = float(ap)
    return metrics


def latency_summary(values):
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


def count_pred_boxes(post_result):
    if not post_result or post_result[0] is None:
        return 0
    pred_box_tensor = post_result[0]
    return int(pred_box_tensor.shape[0]) if torch.is_tensor(pred_box_tensor) else int(len(pred_box_tensor))


def detect_nms_backend(require_gpu=False):
    errors = {}
    try:
        mod = importlib.import_module("opencood.pcdet_utils.iou3d_nms.iou3d_nms_cuda")
        return {"backend": "pcdet_iou3d_nms_cuda", "available": True, "module": getattr(mod, "__file__", ""), "errors": errors}
    except Exception as exc:
        errors["pcdet_iou3d_nms_cuda"] = repr(exc)
    try:
        mod = importlib.import_module("mmcv.ops")
        if hasattr(mod, "nms_rotated"):
            return {"backend": "mmcv.ops.nms_rotated", "available": True, "module": getattr(mod, "__file__", ""), "errors": errors}
        errors["mmcv.ops.nms_rotated"] = "mmcv.ops imported but has no nms_rotated"
    except Exception as exc:
        errors["mmcv.ops"] = repr(exc)
    message = "GPU rotated NMS backend is unavailable; postprocess timing may use CPU fallback."
    if require_gpu:
        raise RuntimeError("{} errors={}".format(message, errors))
    print("[nms][warning]", message)
    return {"backend": "cpu_or_python_fallback", "available": False, "module": "", "errors": errors}


def arrays_to_torch_inputs(arrays, device):
    return tuple(torch.from_numpy(np.asarray(arrays[name])).to(device=device, dtype=torch.float32) for name in (
        "imgs",
        "rots",
        "trans",
        "intrins",
        "post_rots",
        "post_trans",
        "pairwise_t_matrix",
    ))


def wrapper_outputs_to_ego_dict(outputs):
    return {
        "ego": {
            "cls_preds": outputs[0],
            "reg_preds": outputs[1],
            "dir_preds": outputs[2],
        }
    }


def output_tuple_to_dict(outputs):
    return {name: tensor for name, tensor in zip(OUTPUT_NAMES, outputs)}


def sync_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def numeric_summary(values):
    if not values:
        return {"mean": 0.0, "median": 0.0, "p90": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "median": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p99": float(np.percentile(arr, 99)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _safe_len(value):
    try:
        return int(len(value))
    except Exception:
        return 0


class EvalBreakdownProfiler:
    """Lightweight postprocess profiler; records total postprocess and NMS cost."""

    def __init__(self, device):
        self.device = device
        self.records = {}
        self.active_tag = None
        self._orig_nms = None

    def _bucket(self, tag):
        return self.records.setdefault(tag, {
            "postprocess_total_ms": [],
            "nms_rotated_ms": [],
            "nms_input_count": [],
            "nms_keep_count": [],
        })

    def install(self):
        if self._orig_nms is not None:
            return
        self._orig_nms = box_utils.nms_rotated

        def wrapped_nms_rotated(boxes, scores, threshold, *args, **kwargs):
            tag = self.active_tag or "unknown"
            sync_cuda(self.device)
            start = time.perf_counter()
            keep = self._orig_nms(boxes, scores, threshold, *args, **kwargs)
            sync_cuda(self.device)
            bucket = self._bucket(tag)
            bucket["nms_rotated_ms"].append((time.perf_counter() - start) * 1000.0)
            bucket["nms_input_count"].append(_safe_len(boxes))
            bucket["nms_keep_count"].append(_safe_len(keep))
            return keep

        box_utils.nms_rotated = wrapped_nms_rotated

    def close(self):
        if self._orig_nms is not None:
            box_utils.nms_rotated = self._orig_nms
            self._orig_nms = None

    def begin_postprocess(self, tag):
        self.active_tag = tag
        sync_cuda(self.device)
        return time.perf_counter()

    def end_postprocess(self, tag, start):
        sync_cuda(self.device)
        elapsed = (time.perf_counter() - start) * 1000.0
        self._bucket(tag)["postprocess_total_ms"].append(elapsed)
        self.active_tag = None
        return elapsed

    def summary(self, tag, num_frames):
        bucket = self._bucket(tag)
        nms_calls = len(bucket["nms_rotated_ms"])
        return {
            "postprocess_total": latency_summary(bucket["postprocess_total_ms"]),
            "nms_rotated": latency_summary(bucket["nms_rotated_ms"]),
            "nms_calls": int(nms_calls),
            "nms_calls_per_frame": float(nms_calls) / float(max(1, num_frames)),
            "nms_input_count": numeric_summary(bucket["nms_input_count"]),
            "nms_keep_count": numeric_summary(bucket["nms_keep_count"]),
        }


class TorchMethodProfiler:
    """Inclusive method timing for PyTorch wrapper internals."""

    def __init__(self, device):
        self.device = device
        self.records = {}
        self._patched = []

    def wrap_attr(self, obj, attr_name, display_name):
        if obj is None or not hasattr(obj, attr_name):
            return False
        original = getattr(obj, attr_name)
        if not callable(original):
            return False
        records = self.records.setdefault(display_name, [])
        device = self.device

        def timed(*args, **kwargs):
            sync_cuda(device)
            start = time.perf_counter()
            out = original(*args, **kwargs)
            sync_cuda(device)
            records.append((time.perf_counter() - start) * 1000.0)
            return out

        setattr(obj, attr_name, timed)
        self._patched.append((obj, attr_name, original))
        return True

    def close(self):
        for obj, attr_name, original in reversed(self._patched):
            setattr(obj, attr_name, original)
        self._patched.clear()

    def summary(self, num_frames):
        out = {}
        for name, values in sorted(self.records.items()):
            out[name] = {
                "latency": latency_summary(values),
                "calls": int(len(values)),
                "calls_per_frame": float(len(values)) / float(max(1, num_frames)),
                "note": "inclusive method timing; parent methods include child method time",
            }
        return out


def install_wrapper_method_profiler(wrapper, device):
    profiler = TorchMethodProfiler(device)
    model = getattr(wrapper, "model", None)
    modality_name = getattr(wrapper, "modality_name", "m2")
    encoder = getattr(model, "encoder_{}".format(modality_name), None) if model is not None else None
    camencode = getattr(encoder, "camencode", None) if encoder is not None else None
    trunk = getattr(camencode, "trunk", None) if camencode is not None else None
    backbone = getattr(model, "backbone_{}".format(modality_name), None) if model is not None else None
    pyramid = getattr(model, "pyramid_backbone", None) if model is not None else None
    for attr_name in ("get_voxels", "get_geometry", "get_cam_feats", "voxel_pooling"):
        profiler.wrap_attr(encoder, attr_name, "encoder_{}.{}".format(modality_name, attr_name))
    profiler.wrap_attr(camencode, "forward", "encoder_{}.camencode.forward".format(modality_name))
    profiler.wrap_attr(trunk, "forward", "encoder_{}.camencode.trunk.forward".format(modality_name))
    profiler.wrap_attr(backbone, "forward", "backbone_{}.forward".format(modality_name))
    profiler.wrap_attr(pyramid, "forward_collab", "pyramid_backbone.forward_collab")
    profiler.wrap_attr(pyramid, "get_multiscale_feature", "pyramid_backbone.get_multiscale_feature")
    profiler.wrap_attr(pyramid, "decode_multiscale_feature", "pyramid_backbone.decode_multiscale_feature")
    return profiler


def build_torch_wrapper(checkpoint, config, device, first_arrays, modality=None):
    model, _ = load_model_and_hypes(Path(checkpoint), config, device)
    move_plain_tensor_attrs(model, device)
    patched = install_plugin_patches(model)
    modality_name = modality or _first_camera_modality_name(model)
    example_inputs = arrays_to_torch_inputs(first_arrays, device)
    crop_params = _record_crop_params(model, modality_name, example_inputs)
    wrapper = DynamicAgentExportWrapper(
        model,
        modality_name=modality_name,
        crop_params=crop_params,
        insert_se3_inverse=True,
    ).to(device).eval()
    print("[torch] checkpoint:", checkpoint)
    print("[torch] patched LSS modules:", patched)
    print("[torch] modality:", modality_name)
    return wrapper


def run_torch_wrapper(wrapper, arrays, device, repeat):
    inputs = arrays_to_torch_inputs(arrays, device)
    latencies = []
    outputs = None
    with torch.inference_mode():
        for _ in range(max(1, repeat)):
            if device.type == "cuda":
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                outputs = wrapper(*inputs)
                end.record()
                end.synchronize()
                latencies.append(float(start.elapsed_time(end)))
            else:
                start_t = time.perf_counter()
                outputs = wrapper(*inputs)
                latencies.append((time.perf_counter() - start_t) * 1000.0)
    return outputs, float(statistics.mean(latencies))


def import_trt_cuda(gpu, trt_root=None):
    loaded = preload_trt_libraries(trt_root)
    old_flags = sys.getdlopenflags()
    sys.setdlopenflags(old_flags | ctypes.RTLD_GLOBAL | getattr(os, "RTLD_NOW", 0))
    try:
        import tensorrt as trt
        import pycuda.driver as cuda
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

    cuda.init()
    ctx = cuda.Device(int(gpu)).retain_primary_context()
    ctx.push()
    return trt, cuda, ctx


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
            raise FileNotFoundError("plugin library not found: {}".format(plugin_path))
        ctypes.CDLL(str(plugin_path), mode=ctypes.RTLD_GLOBAL)
        trt.init_libnvinfer_plugins(logger, "")
        registry = trt.get_plugin_registry()
        if hasattr(registry, "load_library"):
            registry.load_library(str(plugin_path))
        print("[trt] loaded plugin:", plugin_path)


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


def trt_io_names(trt, engine):
    inputs, outputs = [], []
    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            inputs.append(name)
        else:
            outputs.append(name)
    return inputs, outputs


def prepare_trt_array(name, arrays, dtype, num_agents):
    if name in arrays:
        arr = np.asarray(arrays[name])
    elif name == "agent_mask":
        arr = np.ones((num_agents,), dtype=np.float32)
    else:
        raise KeyError("TensorRT input '{}' not found.".format(name))
    return np.ascontiguousarray(arr.astype(dtype, copy=False))


class DynamicEvalTrtRunner:
    def __init__(self, args):
        self.trt, self.cuda, self.ctx = import_trt_cuda(args.gpu, args.trt_root)
        self.logger = self.trt.Logger(self.trt.Logger.INFO)
        load_plugins(self.trt, self.logger, args.plugins)
        engine_path = resolve_path(args.engine)
        with engine_path.open("rb") as f, self.trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("Failed to deserialize engine: {}".format(engine_path))
        self.context = self.engine.create_execution_context()
        self.input_names, self.output_names = trt_io_names(self.trt, self.engine)
        self.stream = self.cuda.Stream()
        print("[trt] inputs:", self.input_names)
        print("[trt] outputs:", self.output_names)

    def close(self):
        if self.ctx is not None:
            self.ctx.pop()
            self.ctx.detach()
            self.ctx = None

    def run(self, arrays):
        num_agents = int(np.asarray(arrays["imgs"]).shape[0])
        device_buffers = {}
        host_outputs = {}
        host_start = time.perf_counter()
        for name in self.input_names:
            dtype = trt_dtype_to_np(self.trt, self.engine.get_tensor_dtype(name))
            arr = prepare_trt_array(name, arrays, dtype, num_agents)
            self.context.set_input_shape(name, arr.shape)
            device_buffers[name] = self.cuda.mem_alloc(arr.nbytes)
            self.cuda.memcpy_htod_async(device_buffers[name], arr, self.stream)
            self.context.set_tensor_address(name, int(device_buffers[name]))

        for name in self.output_names:
            dtype = trt_dtype_to_np(self.trt, self.engine.get_tensor_dtype(name))
            shape = tuple(int(dim) for dim in self.context.get_tensor_shape(name))
            if any(dim < 0 for dim in shape):
                raise RuntimeError("Unresolved TRT output shape for {}: {}".format(name, shape))
            arr = np.empty(shape, dtype=dtype)
            host_outputs[name] = arr
            device_buffers[name] = self.cuda.mem_alloc(arr.nbytes)
            self.context.set_tensor_address(name, int(device_buffers[name]))

        start_evt = self.cuda.Event()
        end_evt = self.cuda.Event()
        start_evt.record(self.stream)
        ok = self.context.execute_async_v3(stream_handle=self.stream.handle)
        end_evt.record(self.stream)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed.")
        for name in self.output_names:
            self.cuda.memcpy_dtoh_async(host_outputs[name], device_buffers[name], self.stream)
        self.stream.synchronize()
        return host_outputs, float(start_evt.time_till(end_evt)), (time.perf_counter() - host_start) * 1000.0


def match_output_name(output_names, wanted):
    if wanted in output_names:
        return wanted
    for name in output_names:
        if wanted in name:
            return name
    return None


def trt_outputs_to_torch_tuple(host_outputs, output_names, device):
    tensors = []
    for wanted in OUTPUT_NAMES:
        name = match_output_name(output_names, wanted)
        if name is None:
            raise KeyError("TRT output '{}' not found in {}".format(wanted, output_names))
        tensors.append(torch.from_numpy(np.asarray(host_outputs[name])).to(device=device, dtype=torch.float32))
    return tuple(tensors)


def compare_raw_outputs(trt_tuple, torch_tuple, sample_name):
    rows = []
    for name, trt_tensor, torch_tensor in zip(OUTPUT_NAMES, trt_tuple, torch_tuple):
        a = trt_tensor.detach().cpu().numpy().astype(np.float32)
        b = torch_tensor.detach().cpu().numpy().astype(np.float32)
        row = {"sample": sample_name, "name": name, "trt_shape": list(a.shape), "torch_shape": list(b.shape)}
        if a.shape == b.shape:
            diff = np.abs(a - b)
            row.update({
                "max_abs_diff": float(diff.max()) if diff.size else 0.0,
                "mean_abs_diff": float(diff.mean()) if diff.size else 0.0,
            })
        else:
            row["shape_mismatch"] = True
        rows.append(row)
    return rows


def summarize_raw_compare(rows):
    by_name = {}
    for name in OUTPUT_NAMES:
        vals = [row for row in rows if row["name"] == name and "shape_mismatch" not in row]
        if not vals:
            continue
        by_name[name] = {
            "max_abs_diff_max": float(max(row["max_abs_diff"] for row in vals)),
            "max_abs_diff_mean": float(np.mean([row["max_abs_diff"] for row in vals])),
            "mean_abs_diff_mean": float(np.mean([row["mean_abs_diff"] for row in vals])),
        }
    return by_name


def collect_batches(hypes, args):
    _, base_dataset, loader = make_dataset_and_loader(
        hypes,
        split=args.split,
        batch_size=1,
        num_workers=args.num_workers,
        max_frames=args.scan_frames,
        shuffle=False,
    )
    batches = []
    agent_counts = {}
    scanned = skipped = 0
    max_frames = int(args.max_frames or 0)
    require_num_agents = int(args.require_num_agents or 0)
    for batch in loader:
        scanned += 1
        n = total_agents(batch)
        if n not in (1, 2) or (require_num_agents and n != require_num_agents):
            skipped += 1
            continue
        batches.append(batch)
        agent_counts[n] = agent_counts.get(n, 0) + 1
        if max_frames > 0 and len(batches) >= max_frames:
            break
    if not batches:
        raise RuntimeError("No dynamic-agent batches found with require_num_agents={}.".format(require_num_agents))
    print("[data] scanned={}, skipped={}, selected={}, agent_counts={}".format(scanned, skipped, len(batches), agent_counts))
    return base_dataset, batches, agent_counts


def evaluate_trt_and_torch(runner, wrapper, dataset, batches, device, args, thresholds):
    trt_stat = make_result_stat(thresholds)
    torch_stat = make_result_stat(thresholds)
    breakdown_profiler = EvalBreakdownProfiler(device) if getattr(args, "profile_breakdown", False) else None
    method_profiler = install_wrapper_method_profiler(wrapper, device) if getattr(args, "profile_breakdown", False) else None
    if breakdown_profiler is not None:
        breakdown_profiler.install()
    trt_timings = {"input_npz_prepare": [], "engine_infer": [], "host_h2d_execute_d2h": [], "postprocess": [], "engine_plus_postprocess": [], "wall_total_no_dataloader": []}
    torch_timings = {"infer": [], "postprocess": [], "infer_plus_postprocess": [], "wall_total_no_dataloader": []}
    raw_rows = []
    trt_pred_counts = []
    torch_pred_counts = []

    with torch.inference_mode():
        for frame_idx, batch in enumerate(batches):
            frame_start = time.perf_counter()
            arrays_start = frame_start
            arrays = extract_npz(batch)
            arrays_ms = (time.perf_counter() - arrays_start) * 1000.0

            trt_outputs = None
            trt_engine_runs = []
            trt_host_runs = []
            for _ in range(max(1, args.repeat)):
                trt_outputs, engine_ms, host_ms = runner.run(arrays)
                trt_engine_runs.append(engine_ms)
                trt_host_runs.append(host_ms)
            trt_tuple = trt_outputs_to_torch_tuple(trt_outputs, runner.output_names, device)
            batch_device = to_device(batch, device)
            if breakdown_profiler is not None:
                post_start = breakdown_profiler.begin_postprocess(args.engine_name)
                trt_post_result = dataset.post_process(batch_device, wrapper_outputs_to_ego_dict(trt_tuple))
                trt_post_ms = breakdown_profiler.end_postprocess(args.engine_name, post_start)
            else:
                sync_cuda(device)
                post_start = time.perf_counter()
                trt_post_result = dataset.post_process(batch_device, wrapper_outputs_to_ego_dict(trt_tuple))
                sync_cuda(device)
                trt_post_ms = (time.perf_counter() - post_start) * 1000.0
            trt_engine_ms = float(statistics.mean(trt_engine_runs))
            trt_host_ms = float(statistics.mean(trt_host_runs))
            trt_wall_ms = (time.perf_counter() - frame_start) * 1000.0
            update_result_stat(trt_stat, trt_post_result, thresholds)
            trt_timings["input_npz_prepare"].append(arrays_ms)
            trt_timings["engine_infer"].append(trt_engine_ms)
            trt_timings["host_h2d_execute_d2h"].append(trt_host_ms)
            trt_timings["postprocess"].append(trt_post_ms)
            trt_timings["engine_plus_postprocess"].append(trt_engine_ms + trt_post_ms)
            trt_timings["wall_total_no_dataloader"].append(trt_wall_ms)
            trt_pred_counts.append(count_pred_boxes(trt_post_result))

            torch_frame_start = time.perf_counter()
            torch_tuple, torch_infer_ms = run_torch_wrapper(wrapper, arrays, device, args.repeat)
            if breakdown_profiler is not None:
                torch_post_start = breakdown_profiler.begin_postprocess(args.torch_name)
                torch_post_result = dataset.post_process(batch_device, wrapper_outputs_to_ego_dict(torch_tuple))
                torch_post_ms = breakdown_profiler.end_postprocess(args.torch_name, torch_post_start)
            else:
                sync_cuda(device)
                torch_post_start = time.perf_counter()
                torch_post_result = dataset.post_process(batch_device, wrapper_outputs_to_ego_dict(torch_tuple))
                sync_cuda(device)
                torch_post_ms = (time.perf_counter() - torch_post_start) * 1000.0
            torch_wall_ms = (time.perf_counter() - torch_frame_start) * 1000.0
            update_result_stat(torch_stat, torch_post_result, thresholds)
            torch_timings["infer"].append(torch_infer_ms)
            torch_timings["postprocess"].append(torch_post_ms)
            torch_timings["infer_plus_postprocess"].append(torch_infer_ms + torch_post_ms)
            torch_timings["wall_total_no_dataloader"].append(torch_wall_ms)
            torch_pred_counts.append(count_pred_boxes(torch_post_result))

            if args.compare_raw_outputs:
                raw_rows.extend(compare_raw_outputs(trt_tuple, torch_tuple, "frame_{:06d}".format(frame_idx)))

            if args.progress_interval and (frame_idx + 1) % args.progress_interval == 0:
                print(
                    "[eval] frame {}/{} trt_engine={:.3f}ms trt_post={:.3f}ms torch={:.3f}ms torch_post={:.3f}ms".format(
                        frame_idx + 1,
                        len(batches),
                        trt_engine_ms,
                        trt_post_ms,
                        torch_infer_ms,
                        torch_post_ms,
                    ),
                    flush=True,
                )

    trt_result = {
        "name": args.engine_name,
        "num_frames": len(batches),
        "AP": calculate_ap(trt_stat, thresholds),
        "timings": {key: latency_summary(value) for key, value in trt_timings.items()},
        "pred_boxes": latency_summary(trt_pred_counts),
    }
    torch_result = {
        "name": args.torch_name,
        "num_frames": len(batches),
        "AP": calculate_ap(torch_stat, thresholds),
        "timings": {key: latency_summary(value) for key, value in torch_timings.items()},
        "pred_boxes": latency_summary(torch_pred_counts),
    }
    if breakdown_profiler is not None:
        trt_result["postprocess_breakdown"] = breakdown_profiler.summary(args.engine_name, len(batches))
        torch_result["postprocess_breakdown"] = breakdown_profiler.summary(args.torch_name, len(batches))
        torch_result["torch_method_breakdown"] = method_profiler.summary(len(batches)) if method_profiler is not None else {}
        breakdown_profiler.close()
        if method_profiler is not None:
            method_profiler.close()
    return trt_result, torch_result, raw_rows


def next_eval_run_index(output_root):
    output_root = Path(output_root)
    if not output_root.is_dir():
        return 1
    max_idx = 0
    pattern = re.compile(r"_run(\d+)$")
    for path in output_root.iterdir():
        if path.is_dir():
            match = pattern.search(path.name)
            if match:
                max_idx = max(max_idx, int(match.group(1)))
    return max_idx + 1


def safe_token(value):
    value = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(value))
    return re.sub(r"_+", "_", value).strip("_.-") or "eval"


def write_outputs(summary, raw_rows, args):
    root = resolve_path(args.eval_output_root)
    root.mkdir(parents=True, exist_ok=True)
    run_index = int(args.run_index or next_eval_run_index(root))
    model_names = [result["name"] for result in summary["results"]]
    run_dir = root / "{}_run{:03d}".format("__".join(safe_token(name) for name in model_names), run_index)
    run_dir.mkdir(parents=True, exist_ok=False)

    output_files = {}
    for result in summary["results"]:
        path = run_dir / "{}_metrics.json".format(safe_token(result["name"]))
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        output_files[result["name"]] = str(path)

    if raw_rows:
        raw_path = run_dir / "raw_output_compare.json"
        raw_payload = {"rows": raw_rows, "summary": summarize_raw_compare(raw_rows)}
        raw_path.write_text(json.dumps(raw_payload, indent=2, ensure_ascii=False))
        output_files["raw_output_compare"] = str(raw_path)
        summary["raw_output_compare"] = raw_payload["summary"]

    summary["run_index"] = run_index
    summary["run_dir"] = str(run_dir)
    summary["output_files"] = output_files
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = run_dir / out_path.name
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return out_path, summary_path


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate dynamic-agent TRT engine vs matching PyTorch HEAL/Pyramid wrapper.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, help="Original or pruned PyTorch checkpoint matching the engine.")
    parser.add_argument("--engine", required=True)
    parser.add_argument("--trt-root", default=os.environ.get("TRT_ROOT", str(DEFAULT_TRT_ROOT)))
    parser.add_argument("--plugins", default="plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so")
    parser.add_argument("--split", default="val")
    parser.add_argument("--data-root-base", default=str(HEAL_ROOT))
    parser.add_argument("--max-frames", type=int, default=128)
    parser.add_argument("--scan-frames", type=int, default=0)
    parser.add_argument("--require-num-agents", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--ap-thresholds", default="0.30,0.50,0.70")
    parser.add_argument("--compare-raw-outputs", action="store_true")
    parser.add_argument("--progress-interval", type=int, default=16)
    parser.add_argument("--engine-name", default="trt_engine")
    parser.add_argument("--torch-name", default="torch_model")
    parser.add_argument("--modality", default=None)
    parser.add_argument("--eval-output-root", default=str(TRT_DIR / "eval_outputs"))
    parser.add_argument("--run-index", type=int, default=0)
    parser.add_argument("--out", default="dynamic_trt_pytorch_eval.json")
    parser.add_argument("--require-gpu-nms", action="store_true")
    parser.add_argument("--profile-breakdown", action="store_true", help="Record NMS postprocess timing and PyTorch wrapper voxel/method timing breakdown.")
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for dynamic TRT/PyTorch evaluation.")
    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda:{}".format(args.gpu))
    thresholds = parse_float_list(args.ap_thresholds)
    nms_backend = detect_nms_backend(require_gpu=args.require_gpu_nms)

    config = Path(args.config).expanduser().resolve()
    hypes = load_hypes(config)
    normalize_hype_data_paths(hypes, config, args.data_root_base)
    dataset, batches, agent_counts = collect_batches(hypes, args)
    first_arrays = extract_npz(batches[0])
    wrapper = build_torch_wrapper(args.checkpoint, str(config), device, first_arrays, modality=args.modality)
    runner = DynamicEvalTrtRunner(args)
    try:
        for _ in range(max(0, args.warmup)):
            arrays = extract_npz(batches[0])
            runner.run(arrays)
            run_torch_wrapper(wrapper, arrays, device, 1)
        trt_result, torch_result, raw_rows = evaluate_trt_and_torch(
            runner, wrapper, dataset, batches, device, args, thresholds
        )
    finally:
        runner.close()

    summary = {
        "config": str(config),
        "checkpoint": str(args.checkpoint),
        "engine": str(args.engine),
        "plugins": split_plugins(args.plugins),
        "split": args.split,
        "num_frames": len(batches),
        "require_num_agents": int(args.require_num_agents),
        "agent_counts": agent_counts,
        "gpu": int(args.gpu),
        "warmup": int(args.warmup),
        "repeat": int(args.repeat),
        "ap_thresholds": thresholds,
        "nms_backend": nms_backend,
        "compare_raw_outputs": bool(args.compare_raw_outputs),
        "results": [trt_result, torch_result],
    }
    out_path, summary_path = write_outputs(summary, raw_rows, args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("[eval] summary:", out_path)
    print("[eval] output summary:", summary_path)


if __name__ == "__main__":
    main()
