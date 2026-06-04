#!/usr/bin/env python3
"""Quantize HEAL/Pyramid dynamic-agent ONNX with ModelOpt explicit INT8 Q/DQ.

Example:
TRT_ROOT=/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118 \
LD_LIBRARY_PATH=$TRT_ROOT/lib:$PWD/plugins/heal_dynamic_trt_plugins/build:$LD_LIBRARY_PATH \
python quantize_dynamic_onnx_modelopt.py \
  --onnx original_heal_dynamic_plugin.onnx \
  --output original_heal_dynamic_plugin_int8_qdq.onnx \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --calib-data calib_data_dynamic_agent_mixed.npz \
  --shape-profile shape_profile_dynamic_agent.json \
  --op-types-to-exclude MatMul \
  --dq-only \
  --simplify
"""

import argparse
import ctypes
import importlib.metadata
import json
import os
import shutil
import sys
import types
from pathlib import Path

import numpy as np

from path_utils import (
    default_run_name,
    explicit_flag,
    make_run_dir,
    normalize_model_name,
    resolve_path,
    run_config,
    tee_stdout_stderr,
    timestamp,
    write_json,
)


TRT_DIR = Path(__file__).resolve().parent
DEFAULT_TRT_ROOT = Path("/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118")
DEFAULT_MODELOPT_ROOTS = (
    Path("/home/lixingfeng/UniAD_examine/Model-Optimizer-0.29.0"),
    Path("/home/lixingfeng/UniV2x_examine/Model-Optimizer-0.29.0"),
)
INPUT_NAMES = ("imgs", "rots", "trans", "intrins", "post_rots", "post_trans", "pairwise_t_matrix")
PLUGIN_OP_TYPES = ("Inverse3x3TRT", "SE3InverseTRT", "BEVPoolDynamicTRT", "BEVWarpDynamicTRT")
FLOAT16_ELEM_TYPE = 10
DEFAULT_EXCLUDE_OP_TYPES = (
    "Shape",
    "Gather",
    "Slice",
    "Reshape",
    "Transpose",
    "NonZero",
    "Where",
    "ConstantOfShape",
    "Expand",
    "Tile",
    "Range",
    "Cast",
) + PLUGIN_OP_TYPES


def split_list(value):
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        pieces = []
        for item in value:
            pieces.extend(split_list(item))
        return pieces
    return [item.strip() for item in str(value).replace(",", " ").split() if item.strip()]


def unique_keep_order(items):
    out = []
    seen = set()
    for item in items:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def trt_lib_dirs(trt_root):
    trt_root = Path(trt_root).expanduser()
    return [
        trt_root / "lib",
        trt_root / "lib64",
        trt_root / "targets" / "x86_64-linux-gnu" / "lib",
    ]


def prepend_library_paths(paths):
    paths = [str(path) for path in paths if path and Path(path).exists()]
    if not paths:
        return
    old_ld = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = ":".join(paths) + (":" + old_ld if old_ld else "")


def preload_libraries(trt_root, plugins):
    lib_dirs = [path for path in trt_lib_dirs(trt_root) if path.is_dir()]
    plugin_dirs = [resolve_path(path).parent for path in split_list(plugins)]
    torch_lib = None
    try:
        import torch

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
    except Exception:
        torch_lib = None
    prepend_library_paths(lib_dirs + plugin_dirs + ([torch_lib] if torch_lib else []))

    mode = ctypes.RTLD_GLOBAL | getattr(os, "RTLD_NOW", 0)
    loaded = []
    for soname in ("libnvinfer.so.10", "libnvinfer_plugin.so.10"):
        for lib_dir in lib_dirs:
            path = lib_dir / soname
            if path.is_file():
                ctypes.CDLL(str(path), mode=mode)
                loaded.append(str(path))
                break
    for plugin in split_list(plugins):
        plugin_path = resolve_path(plugin)
        if not plugin_path.is_file():
            raise FileNotFoundError("plugin library not found: {}".format(plugin_path))
        ctypes.CDLL(str(plugin_path), mode=mode)
        loaded.append(str(plugin_path))
    return loaded


def add_modelopt_roots():
    root = os.environ.get("MODEL_OPT_ROOT") or os.environ.get("MODELOPT_ROOT")
    candidates = [Path(root).expanduser()] if root else []
    candidates.extend(DEFAULT_MODELOPT_ROOTS)
    for candidate in candidates:
        if candidate and (candidate / "modelopt" / "onnx" / "quantization").is_dir():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))


def install_onnx_compat_shims():
    """Provide small runtime shims for ModelOpt 0.29 with newer ONNX wheels.

    ModelOpt 0.29 imports ``onnx.reference.custom_element_types.float8e4m3fn``.
    Some ONNX 1.21 builds no longer ship that Python helper module. INT8 PTQ
    does not use FP8 conversion, so a dtype placeholder is enough to let the
    INT8 path import cleanly without modifying the conda environment.
    """
    module_name = "onnx.reference.custom_element_types"
    if module_name in sys.modules:
        return
    try:
        __import__(module_name)
        return
    except Exception:
        shim = types.ModuleType(module_name)
        shim.float8e4m3fn = np.dtype("float32")
        sys.modules[module_name] = shim


def import_modelopt_quantize():
    add_modelopt_roots()
    install_onnx_compat_shims()
    try:
        from modelopt.onnx.quantization import quantize

        return quantize
    except Exception as exc:
        raise RuntimeError(
            "Failed to import modelopt.onnx.quantization. In this environment the editable "
            "nvidia-modelopt path may need MODEL_OPT_ROOT=/home/lixingfeng/UniAD_examine/Model-Optimizer-0.29.0. "
            "Original error: {}".format(repr(exc))
        )


def modelopt_version():
    for name in ("nvidia-modelopt", "modelopt"):
        try:
            return importlib.metadata.version(name)
        except Exception:
            pass
    try:
        import modelopt

        return getattr(modelopt, "__version__", "unknown")
    except Exception:
        return "unknown"


def load_calibration_data(path):
    path = resolve_path(path)
    if not path or not path.is_file():
        raise FileNotFoundError("calibration data not found: {}".format(path))
    with np.load(str(path), allow_pickle=False) as data:
        arrays = {name: np.asarray(data[name], dtype=np.float32) for name in INPUT_NAMES if name in data.files}
    missing = [name for name in INPUT_NAMES if name not in arrays]
    if missing:
        raise KeyError("calibration data {} missing inputs {}".format(path, missing))
    return {name: np.ascontiguousarray(value.astype(np.float32, copy=False)) for name, value in arrays.items()}


def infer_num_agents_from_calib(calib):
    pairwise = calib["pairwise_t_matrix"]
    if pairwise.ndim == 5 and pairwise.shape[1] in (1, 2) and pairwise.shape[2] == pairwise.shape[1]:
        return int(pairwise.shape[1])
    imgs = calib["imgs"]
    # Fallback: prepared packs concatenate samples along axis 0. Prefer opt-shape N=2 when divisible.
    return 2 if imgs.shape[0] % 2 == 0 else 1


def shape_spec_for_n(num_agents):
    shapes = {
        "imgs": [num_agents, 1, 3, 288, 512],
        "rots": [num_agents, 1, 3, 3],
        "trans": [num_agents, 1, 3],
        "intrins": [num_agents, 1, 3, 3],
        "post_rots": [num_agents, 1, 3, 3],
        "post_trans": [num_agents, 1, 3],
        "pairwise_t_matrix": [1, num_agents, num_agents, 4, 4],
    }
    return ",".join("{}:{}".format(name, "x".join(str(dim) for dim in shapes[name])) for name in INPUT_NAMES)


def opt_shape_spec_from_profile(profile_path):
    profile_path = resolve_path(profile_path)
    if not profile_path or not profile_path.is_file():
        return shape_spec_for_n(2)
    profile = json.loads(profile_path.read_text())
    return ",".join("{}:{}".format(name, "x".join(str(dim) for dim in profile[name]["opt"])) for name in INPUT_NAMES)


def onnx_has_fp16_tensors(path):
    import onnx

    model = onnx.load(str(path))
    if any(init.data_type == FLOAT16_ELEM_TYPE for init in model.graph.initializer):
        return True
    for value in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        if value.type.HasField("tensor_type") and int(value.type.tensor_type.elem_type) == FLOAT16_ELEM_TYPE:
            return True
    for node in model.graph.node:
        if node.op_type != "Cast":
            continue
        for attr in node.attribute:
            if attr.name == "to" and int(attr.i) == FLOAT16_ELEM_TYPE:
                return True
    return False


def choose_calibration_path(args):
    if args.calib_data:
        return resolve_path(args.calib_data), "calib_data"
    if args.calib_data_n2:
        return resolve_path(args.calib_data_n2), "calib_data_n2"
    if args.calib_data_n1:
        return resolve_path(args.calib_data_n1), "calib_data_n1"
    raise ValueError("Provide --calib-data or --calib-data-n1/--calib-data-n2. INT8 PTQ does not use random data.")


def normalize_quantized_onnx_for_trt(path):
    import onnx

    model = onnx.load(str(path))
    changed = False
    normalized_plugin_nodes = 0
    restored_dynamic_outputs = []

    for node in model.graph.node:
        if node.op_type in PLUGIN_OP_TYPES and node.domain:
            node.domain = ""
            normalized_plugin_nodes += 1
            changed = True

    used_domains = {node.domain for node in model.graph.node if node.domain}
    removable_domains = {"trt.plugins", "com.heal.dynamic"}
    if any(op.domain in removable_domains and op.domain not in used_domains for op in model.opset_import):
        kept = [op for op in model.opset_import if not (op.domain in removable_domains and op.domain not in used_domains)]
        del model.opset_import[:]
        model.opset_import.extend(kept)
        changed = True

    for output in model.graph.output:
        if output.name not in {"occ_single_0", "occ_single_1", "occ_single_2"}:
            continue
        tensor_type = output.type.tensor_type
        if not tensor_type.HasField("shape") or not tensor_type.shape.dim:
            continue
        first_dim = tensor_type.shape.dim[0]
        if first_dim.dim_param != "num_agents":
            first_dim.ClearField("dim_value")
            first_dim.dim_param = "num_agents"
            restored_dynamic_outputs.append(output.name)
            changed = True

    if changed:
        onnx.save(model, str(path))
    return {
        "normalized_plugin_nodes": int(normalized_plugin_nodes),
        "restored_dynamic_outputs": restored_dynamic_outputs,
        "changed": bool(changed),
    }


def inspect_output(output, allow_dq_only):
    from inspect_quantized_onnx import inspect_onnx

    summary = inspect_onnx(output, run_checker=True, require_qdq=not allow_dq_only)
    out_path = output.with_name("{}_inspect.json".format(output.stem))
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("[quant] inspect summary:", out_path)
    if summary["forbidden"] or summary["checker_error"]:
        raise RuntimeError("Quantized ONNX inspection failed; see {}".format(out_path))
    return summary


def organize_intermediate_files(run_dir, output_path, keep_intermediate, intermediate_dir=None):
    run_dir = Path(run_dir)
    output_path = Path(output_path).resolve()
    patterns = ("*_ort_support.onnx", "*_simp.onnx", "*_named.onnx", "*_named_castFP16.onnx")
    candidates = []
    for pattern in patterns:
        candidates.extend(path for path in run_dir.glob(pattern) if path.resolve() != output_path)
    if not candidates:
        return {"kept": [], "removed": []}
    if keep_intermediate:
        dst_dir = Path(intermediate_dir).expanduser() if intermediate_dir else run_dir / "intermediate"
        if not dst_dir.is_absolute():
            dst_dir = TRT_DIR / dst_dir
        dst_dir.mkdir(parents=True, exist_ok=True)
        kept = []
        for path in candidates:
            dst = dst_dir / path.name
            if dst.exists():
                dst = dst_dir / "{}_{}".format(timestamp(), path.name)
            shutil.move(str(path), str(dst))
            kept.append(str(dst.resolve()))
        return {"kept": kept, "removed": []}
    removed = []
    for path in candidates:
        path.unlink(missing_ok=True)
        removed.append(str(path.resolve()))
    return {"kept": [], "removed": removed}


def resolve_quant_output(args):
    onnx_path = resolve_path(args.onnx)
    if not onnx_path or not onnx_path.is_file():
        raise FileNotFoundError("source ONNX not found: {}".format(onnx_path))
    legacy_output = explicit_flag("--output")
    model_name = normalize_model_name(args.model_name, onnx_path, args.output)
    if legacy_output:
        output_path = resolve_path(args.output)
        print("[quant][warning] --output is legacy explicit output; consider --output-root outputs --run-name ...")
        run_dir = output_path.parent
        if output_path.exists() and not args.overwrite:
            raise FileExistsError("output exists and --overwrite was not set: {}".format(output_path))
    else:
        run_name = args.run_name or default_run_name(model_name, "int8_qdq", ts=timestamp())
        run_dir = make_run_dir(args.output_root, ("onnx", model_name, "int8_qdq"), run_name=run_name, overwrite=args.overwrite)
        output_path = run_dir / "{}_heal_dynamic_plugin_int8_qdq.onnx".format(model_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    return onnx_path, output_path, run_dir, model_name, legacy_output


def quantize_dynamic(args):
    onnx_path, output_path, run_dir, model_name, legacy_output = resolve_quant_output(args)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = resolve_path(args.log) if args.log else (run_dir / "quantize.log")
    with tee_stdout_stderr(log_path):
        return _quantize_dynamic_impl(args, onnx_path, output_path, run_dir, model_name, legacy_output, log_path)


def _quantize_dynamic_impl(args, onnx_path, output_path, run_dir, model_name, legacy_output, log_path):
    trt_root = Path(args.trt_root or DEFAULT_TRT_ROOT).expanduser()
    loaded_libs = preload_libraries(trt_root, args.plugins)
    quantize = import_modelopt_quantize()

    calib_path, calib_source = choose_calibration_path(args)
    calib = load_calibration_data(calib_path)
    if args.calibration_shapes:
        calibration_shapes = args.calibration_shapes
    elif args.calib_data_n1 and args.calib_data_n2 and not args.calib_data:
        calibration_shapes = opt_shape_spec_from_profile(args.shape_profile)
    else:
        calibration_shapes = shape_spec_for_n(infer_num_agents_from_calib(calib))

    exclude_ops = unique_keep_order(list(DEFAULT_EXCLUDE_OP_TYPES) + split_list(args.op_types_to_exclude))
    if not args.quantize_matmul and "MatMul" not in exclude_ops:
        exclude_ops.append("MatMul")
    calibration_eps = split_list(args.calibration_eps) or ["trt", args.cuda_device, "cpu"]
    trt_plugins_precision = ["{}:fp16".format(op) for op in PLUGIN_OP_TYPES]
    effective_high_precision_dtype = args.high_precision_dtype
    if effective_high_precision_dtype == "fp16" and onnx_has_fp16_tensors(onnx_path):
        print(
            "[quant][warning] source ONNX already contains FLOAT16 tensors/casts; "
            "switching high_precision_dtype to fp32 to avoid ModelOpt double FP16 conversion."
        )
        effective_high_precision_dtype = "fp32"

    print("[quant] source ONNX:", onnx_path)
    print("[quant] output ONNX:", output_path)
    print("[quant] calibration data:", calib_path)
    print("[quant] calibration shapes:", calibration_shapes)
    print("[quant] exclude op types:", exclude_ops)
    print("[quant] dq_only:", bool(args.dq_only))
    print("[quant] high_precision_dtype:", effective_high_precision_dtype)
    if args.calib_data_n1 and args.calib_data_n2:
        print("[quant][note] ModelOpt uses one static calibration shape per run; this invocation calibrates with {}.".format(calib_source))

    quantize(
        str(onnx_path),
        quantize_mode="int8",
        calibration_data=calib,
        calibration_method=args.calibration_method,
        calibration_shapes=calibration_shapes,
        calibration_eps=calibration_eps,
        op_types_to_exclude=exclude_ops,
        nodes_to_exclude=split_list(args.nodes_to_exclude),
        output_path=str(output_path),
        verbose=bool(args.verbose),
        trt_plugins=";".join(str(resolve_path(path)) for path in split_list(args.plugins)) if args.plugins else None,
        trt_plugins_precision=trt_plugins_precision,
        high_precision_dtype=effective_high_precision_dtype,
        dq_only=bool(args.dq_only),
        simplify=bool(args.simplify),
        keep_intermediate_files=bool(args.keep_intermediate_files or args.keep_intermediate),
        use_external_data_format=bool(args.use_external_data_format),
    )
    if not output_path.is_file():
        raise RuntimeError("ModelOpt did not create expected output ONNX: {}".format(output_path))

    intermediate = organize_intermediate_files(
        run_dir,
        output_path,
        keep_intermediate=bool(args.keep_intermediate_files or args.keep_intermediate),
        intermediate_dir=args.intermediate_dir,
    )
    normalization = normalize_quantized_onnx_for_trt(output_path)
    if normalization["changed"]:
        print("[quant] normalized quantized ONNX for TensorRT:", normalization)
    inspect_summary = inspect_output(output_path, allow_dq_only=bool(args.dq_only))
    meta = {
        "source_onnx": str(onnx_path),
        "output_onnx": str(output_path),
        "plugin_so": [str(resolve_path(path)) for path in split_list(args.plugins)],
        "loaded_libraries": loaded_libs,
        "calibration_file": str(calib_path),
        "calibration_source": calib_source,
        "calibration_files": {
            "calib_data": str(resolve_path(args.calib_data)) if args.calib_data else None,
            "calib_data_n1": str(resolve_path(args.calib_data_n1)) if args.calib_data_n1 else None,
            "calib_data_n2": str(resolve_path(args.calib_data_n2)) if args.calib_data_n2 else None,
        },
        "calibration_shapes": calibration_shapes,
        "calibration_eps": calibration_eps,
        "excluded_ops": exclude_ops,
        "nodes_to_exclude": split_list(args.nodes_to_exclude),
        "modelopt_version": modelopt_version(),
        "trt_root": str(trt_root),
        "high_precision_dtype": effective_high_precision_dtype,
        "dq_only": bool(args.dq_only),
        "simplify": bool(args.simplify),
        "post_quantization_normalization": normalization,
        "intermediate_files": intermediate,
        "model_name": model_name,
        "run_dir": str(run_dir.resolve()),
        "legacy_explicit_output": bool(legacy_output),
        "inspect": {
            "quantize_linear_count": inspect_summary["quantize_linear_count"],
            "dequantize_linear_count": inspect_summary["dequantize_linear_count"],
            "plugin_counts": inspect_summary["plugin_counts"],
        },
    }
    meta_path = output_path.with_name("{}_quantization_meta.json".format(output_path.stem))
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    shared_meta = output_path.parent / "quantization_meta.json"
    shared_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    run_config_path = run_dir / "run_config.json"
    write_json(
        run_config_path,
        run_config(
            args,
            output_files={
                "onnx": str(output_path.resolve()),
                "inspect": str(output_path.with_name("{}_inspect.json".format(output_path.stem)).resolve()),
                "meta": str(meta_path.resolve()),
                "shared_meta": str(shared_meta.resolve()),
                "log": str(Path(log_path).resolve()) if log_path else None,
            },
            extra={
                "script": Path(__file__).name,
                "run_dir": str(run_dir.resolve()),
                "model_name": model_name,
                "legacy_explicit_output": bool(legacy_output),
            },
        ),
    )
    print("[quant] meta:", meta_path)
    print("[quant] shared meta:", shared_meta)
    print("[quant] run config:", run_config_path.resolve())
    print("[quant] log:", Path(log_path).resolve())


def parse_args():
    parser = argparse.ArgumentParser(description="Quantize dynamic-agent HEAL/Pyramid ONNX with ModelOpt explicit INT8.")
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--output", default=None, help="Legacy explicit output ONNX path. If omitted, writes under --output-root.")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--model-name", default="auto", choices=["auto", "original", "pruned"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--plugins", default="plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so")
    parser.add_argument("--calib-data", default=None)
    parser.add_argument("--calib-data-n1", default=None)
    parser.add_argument("--calib-data-n2", default=None)
    parser.add_argument("--trt-root", default=os.environ.get("TRT_ROOT", str(DEFAULT_TRT_ROOT)))
    parser.add_argument("--cuda-device", default="cuda:0")
    parser.add_argument("--op-types-to-exclude", nargs="*", default=[])
    parser.add_argument("--nodes-to-exclude", nargs="*", default=[])
    parser.add_argument("--quantize-matmul", action="store_true", help="Allow MatMul quantization. Default excludes MatMul.")
    parser.add_argument("--dq-only", action="store_true")
    parser.add_argument("--simplify", action="store_true")
    parser.add_argument("--calibration-method", default=None, choices=["entropy", "max"])
    parser.add_argument("--calibration-eps", nargs="*", default=None)
    parser.add_argument("--calibration-shapes", default=None)
    parser.add_argument("--shape-profile", default="shape_profile_dynamic_agent.json")
    parser.add_argument(
        "--high-precision-dtype",
        default="fp32",
        choices=["fp16", "fp32"],
        help=(
            "ModelOpt high precision fallback dtype. Default is fp32 to avoid double-converting "
            "already-FP16 source ONNX. TensorRT --fp16 is still used when building the engine."
        ),
    )
    parser.add_argument("--keep-intermediate-files", action="store_true")
    parser.add_argument("--keep-intermediate", action="store_true")
    parser.add_argument("--intermediate-dir", default=None)
    parser.add_argument("--use-external-data-format", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--log", default=None, help="Optional quantize log path. Default: <run_dir>/quantize.log.")
    return parser.parse_args()


def main():
    quantize_dynamic(parse_args())


if __name__ == "__main__":
    main()
