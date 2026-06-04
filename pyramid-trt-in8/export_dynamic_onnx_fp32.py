#!/usr/bin/env python3
"""Export a FP32 dynamic-agent ONNX source model for ModelOpt INT8 PTQ.

This script reuses the proven dynamic-agent export wrapper from
``prune_model/pyramid-trt/export_dynamic_onnx.py`` but forces the PyTorch model,
plain tensor attributes, and example inputs to FP32 before export. The output is
intended as the source ONNX for ModelOpt explicit INT8 quantization.

Example:
CUDA_VISIBLE_DEVICES=7 python export_dynamic_onnx_fp32.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --checkpoint /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/net_epoch_bestval_at21.pth \
  --out original_heal_dynamic_plugin_fp32.onnx \
  --device cuda:0 \
  --example-npz deploy_inputs_dynamic_val/frame_000000.npz
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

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


INT8_DIR = Path(__file__).resolve().parent
HEAL_ROOT = INT8_DIR.parents[1]
FP16_TRT_DIR = HEAL_ROOT / "prune_model" / "pyramid-trt"
DEFAULT_EXPORT_SCRIPT = FP16_TRT_DIR / "export_dynamic_onnx.py"
FLOAT16_ELEM_TYPE = 10


def import_dynamic_export_module(source_script):
    source_script = Path(source_script).expanduser().resolve()
    if not source_script.is_file():
        raise FileNotFoundError("dynamic FP16 export source script not found: {}".format(source_script))
    if str(source_script.parent) not in sys.path:
        sys.path.insert(0, str(source_script.parent))
    spec = importlib.util.spec_from_file_location("heal_dynamic_export_for_int8_fp32", str(source_script))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def fp32_value(value, device=None):
    if torch.is_tensor(value):
        out = value.to(device=device) if device is not None else value
        return out.float() if out.is_floating_point() else out
    if isinstance(value, tuple):
        return tuple(fp32_value(item, device=device) for item in value)
    if isinstance(value, list):
        return [fp32_value(item, device=device) for item in value]
    if isinstance(value, dict):
        return {key: fp32_value(item, device=device) for key, item in value.items()}
    return value


def force_model_fp32(model, device):
    model = model.to(device).float().eval()
    for _, module in model.named_modules():
        skip = set(getattr(module, "_parameters", {})) | set(getattr(module, "_buffers", {})) | set(getattr(module, "_modules", {}))
        for attr_name, value in list(module.__dict__.items()):
            if attr_name.startswith("_") or attr_name in skip:
                continue
            converted = fp32_value(value, device=device)
            if converted is not value:
                setattr(module, attr_name, converted)
    return model


def patch_export_module_for_fp32(export_mod, device):
    original_load = export_mod.load_model_and_hypes
    original_load_inputs = export_mod.load_example_inputs

    def load_model_and_hypes_fp32(checkpoint, config, load_device):
        model, hypes = original_load(checkpoint, config, load_device)
        model = force_model_fp32(model, load_device)
        if hasattr(export_mod, "move_plain_tensor_attrs"):
            export_mod.move_plain_tensor_attrs(model, load_device)
        return model, hypes

    def load_example_inputs_fp32(example_npz, load_device, require_num_agents=0):
        inputs = original_load_inputs(example_npz, load_device, require_num_agents=require_num_agents)
        return tuple(t.float() if torch.is_tensor(t) and t.is_floating_point() else t for t in inputs)

    export_mod.load_model_and_hypes = load_model_and_hypes_fp32
    export_mod.load_example_inputs = load_example_inputs_fp32
    return original_load, original_load_inputs


def tensor_type_elem_type(value):
    tensor_type = value.type.tensor_type
    if not tensor_type.HasField("elem_type"):
        return None
    return int(tensor_type.elem_type)


def inspect_fp16_presence(onnx_path):
    import onnx

    model = onnx.load(str(onnx_path))
    fp16_initializers = [init.name for init in model.graph.initializer if init.data_type == FLOAT16_ELEM_TYPE]
    fp16_io = []
    for value in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        if value.type.HasField("tensor_type") and tensor_type_elem_type(value) == FLOAT16_ELEM_TYPE:
            fp16_io.append(value.name)
    fp16_cast_nodes = []
    for node in model.graph.node:
        if node.op_type != "Cast":
            continue
        for attr in node.attribute:
            if attr.name == "to" and int(attr.i) == FLOAT16_ELEM_TYPE:
                fp16_cast_nodes.append(node.name or "/".join(node.output))
    return {
        "fp16_initializer_count": len(fp16_initializers),
        "fp16_io_or_value_info_count": len(fp16_io),
        "cast_to_fp16_count": len(fp16_cast_nodes),
        "fp16_initializers_sample": fp16_initializers[:20],
        "fp16_io_or_value_info_sample": fp16_io[:20],
        "cast_to_fp16_sample": fp16_cast_nodes[:20],
    }


def resolve_export_output(args):
    legacy_out = explicit_flag("--out")
    model_name = normalize_model_name(args.model_name, args.checkpoint, args.out)
    if legacy_out:
        out_path = resolve_path(args.out)
        print("[export-fp32][warning] --out is legacy explicit output; consider --output-root outputs --run-name ...")
        if out_path.exists() and not args.overwrite:
            raise FileExistsError("output exists and --overwrite was not set: {}".format(out_path))
        run_dir = out_path.parent
    else:
        run_name = args.run_name or default_run_name(model_name, "fp32", ts=timestamp())
        run_dir = make_run_dir(args.output_root, ("onnx", model_name, "fp32"), run_name=run_name, overwrite=args.overwrite)
        out_path = run_dir / "{}_heal_dynamic_plugin_fp32.onnx".format(model_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    return out_path, run_dir, model_name, legacy_out


def make_old_args(args, out_path):
    example_npz = resolve_path(args.example_npz)
    old_args = argparse.Namespace(
        config=str(Path(args.config).expanduser().resolve()) if args.config else None,
        checkpoint=str(Path(args.checkpoint).expanduser().resolve()),
        out=str(out_path),
        device=args.device,
        opset=int(args.opset),
        example_npz=str(example_npz),
        require_num_agents=int(args.require_num_agents),
        prefer_num_agents=int(args.prefer_num_agents),
        modality=args.modality,
        no_insert_se3_plugin_node=bool(args.no_insert_se3_plugin_node),
    )
    return old_args, out_path, example_npz


def export_fp32(args):
    out_path, run_dir, model_name, legacy_out = resolve_export_output(args)
    log_path = resolve_path(args.log_file) if args.log_file else (run_dir / "export.log")
    with tee_stdout_stderr(log_path):
        return _export_fp32_impl(args, out_path, run_dir, model_name, legacy_out, log_path)


def _export_fp32_impl(args, out_path, run_dir, model_name, legacy_out, log_path):
    torch.set_default_dtype(torch.float32)
    export_mod = import_dynamic_export_module(args.source_export_script)
    old_args, out_path, example_npz = make_old_args(args, out_path)
    device = torch.device(args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    patch_export_module_for_fp32(export_mod, device)

    print("[export-fp32] source export script:", Path(args.source_export_script).resolve())
    print("[export-fp32] output:", out_path)
    print("[export-fp32] example npz:", example_npz)
    print("[export-fp32] ModelOpt INT8 source ONNX should be FP32; TensorRT --fp16 fallback is applied at engine build time.")
    export_mod.export_dynamic(old_args)

    fp16_summary = inspect_fp16_presence(out_path)
    meta_path = out_path.with_suffix(".int8_fp32_export_meta.json")
    export_meta_path = out_path.with_suffix(".export_meta.json")
    meta = {
        "onnx": str(out_path),
        "config": old_args.config,
        "checkpoint": old_args.checkpoint,
        "example_npz": str(example_npz),
        "source_export_script": str(Path(args.source_export_script).resolve()),
        "fp32_for_modelopt_int8": True,
        "model_name": model_name,
        "run_dir": str(run_dir.resolve()),
        "legacy_explicit_output": bool(legacy_out),
        "fp16_scan": fp16_summary,
        "note": (
            "This ONNX is exported as the ModelOpt INT8 PTQ source. It should not already be converted to FP16. "
            "Use TensorRT engine build flags --int8 --fp16 for FP16 fallback after Q/DQ quantization."
        ),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    run_config_path = run_dir / "run_config.json"
    write_json(
        run_config_path,
        run_config(
            args,
            output_files={
                "onnx": str(out_path.resolve()),
                "export_meta": str(export_meta_path.resolve()),
                "int8_fp32_export_meta": str(meta_path.resolve()),
                "log": str(Path(log_path).resolve()),
            },
            extra={
                "script": Path(__file__).name,
                "run_dir": str(run_dir.resolve()),
                "model_name": model_name,
                "legacy_explicit_output": bool(legacy_out),
            },
        ),
    )
    print("[export-fp32] fp16 scan:", json.dumps(fp16_summary, indent=2, ensure_ascii=False))
    print("[export-fp32] meta:", meta_path)
    print("[export-fp32] run config:", run_config_path.resolve())
    print("[export-fp32] log:", Path(log_path).resolve())
    has_fp16 = any(fp16_summary[key] > 0 for key in ("fp16_initializer_count", "fp16_io_or_value_info_count", "cast_to_fp16_count"))
    if has_fp16 and not args.allow_fp16_in_onnx:
        raise RuntimeError(
            "Exported ONNX still contains FP16 tensors/casts. See {}. "
            "Pass --allow-fp16-in-onnx only if you intentionally want to quantize an FP16 source ONNX.".format(meta_path)
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Export FP32 dynamic-agent HEAL/Pyramid ONNX for ModelOpt INT8.")
    parser.add_argument("--config", default=None, help="HEAL yaml config.")
    parser.add_argument("--checkpoint", required=True, help="Original or pruned PyTorch checkpoint.")
    parser.add_argument("--out", default=None, help="Legacy explicit ONNX output path. If omitted, writes under --output-root.")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--model-name", default="auto", choices=["auto", "original", "pruned"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--example-npz", required=True, help="Dynamic deployment npz, preferably a 2-agent sample.")
    parser.add_argument("--require-num-agents", type=int, default=0)
    parser.add_argument("--prefer-num-agents", type=int, default=2)
    parser.add_argument("--modality", default=None)
    parser.add_argument("--no-insert-se3-plugin-node", action="store_true")
    parser.add_argument("--source-export-script", default=str(DEFAULT_EXPORT_SCRIPT))
    parser.add_argument("--allow-fp16-in-onnx", action="store_true")
    return parser.parse_args()


def main():
    export_fp32(parse_args())


if __name__ == "__main__":
    main()
