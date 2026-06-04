#!/usr/bin/env python3
"""Organized-output wrapper for the dynamic-agent plugin ONNX exporter."""

import argparse
import importlib.util
import sys
from pathlib import Path

import path_utils as out_paths


INT8_DIR = Path(__file__).resolve().parent
HEAL_ROOT = INT8_DIR.parents[1]
DEFAULT_EXPORT_SCRIPT = HEAL_ROOT / "prune_model" / "pyramid-trt" / "export_dynamic_onnx.py"
_BASE_EXPORT_MODULE = None


def import_export_module(source_script):
    source_script = Path(source_script).expanduser().resolve()
    if not source_script.is_file():
        raise FileNotFoundError("dynamic export source script not found: {}".format(source_script))
    if str(source_script.parent) not in sys.path:
        sys.path.insert(0, str(source_script.parent))
    spec = importlib.util.spec_from_file_location("heal_dynamic_export_wrapped", str(source_script))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def base_export_module():
    global _BASE_EXPORT_MODULE
    if _BASE_EXPORT_MODULE is None:
        _BASE_EXPORT_MODULE = import_export_module(DEFAULT_EXPORT_SCRIPT)
    return _BASE_EXPORT_MODULE


def __getattr__(name):
    return getattr(base_export_module(), name)


def resolve_export_output(args):
    legacy_out = out_paths.explicit_flag("--out")
    model_name = out_paths.normalize_model_name(args.model_name, args.checkpoint, args.out)
    if legacy_out:
        out_path = out_paths.resolve_path(args.out)
        print("[export][warning] --out is legacy explicit output; consider --output-root outputs --run-name ...")
        if out_path.exists() and not args.overwrite:
            raise FileExistsError("output exists and --overwrite was not set: {}".format(out_path))
        run_dir = out_path.parent
    else:
        run_name = args.run_name or out_paths.default_run_name(model_name, "fp16_or_plugin", ts=out_paths.timestamp())
        run_dir = out_paths.make_run_dir(args.output_root, ("onnx", model_name, "fp16_or_plugin"), run_name=run_name, overwrite=args.overwrite)
        out_path = run_dir / "{}_heal_dynamic_plugin.onnx".format(model_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    return out_path, run_dir, model_name, legacy_out


def export_dynamic(args):
    out_path, run_dir, model_name, legacy_out = resolve_export_output(args)
    log_path = out_paths.resolve_path(args.log_file) if args.log_file else (run_dir / "export.log")
    with out_paths.tee_stdout_stderr(log_path):
        export_mod = import_export_module(args.source_export_script)
        old_args = argparse.Namespace(
            config=str(Path(args.config).expanduser().resolve()) if args.config else None,
            checkpoint=str(Path(args.checkpoint).expanduser().resolve()),
            out=str(out_path),
            device=args.device,
            opset=int(args.opset),
            example_npz=str(out_paths.resolve_path(args.example_npz)),
            require_num_agents=int(args.require_num_agents),
            prefer_num_agents=int(args.prefer_num_agents),
            modality=args.modality,
            no_insert_se3_plugin_node=bool(args.no_insert_se3_plugin_node),
        )
        export_mod.export_dynamic(old_args)
        run_config_path = run_dir / "run_config.json"
        out_paths.write_json(
            run_config_path,
            out_paths.run_config(
                args,
                output_files={
                    "onnx": str(out_path.resolve()),
                    "export_meta": str(out_path.with_suffix(".export_meta.json").resolve()),
                    "log": str(Path(log_path).resolve()),
                },
                extra={
                    "script": Path(__file__).name,
                    "source_export_script": str(Path(args.source_export_script).resolve()),
                    "model_name": model_name,
                    "run_dir": str(run_dir.resolve()),
                    "legacy_explicit_output": bool(legacy_out),
                },
            ),
        )
        print("[export] run config:", run_config_path.resolve())
        print("[export] log:", Path(log_path).resolve())


def parse_args():
    parser = argparse.ArgumentParser(description="Export dynamic-agent plugin ONNX with organized outputs.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None, help="Legacy explicit ONNX path. If omitted, writes under --output-root.")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--model-name", default="auto", choices=["auto", "original", "pruned"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--example-npz", required=True)
    parser.add_argument("--require-num-agents", type=int, default=0)
    parser.add_argument("--prefer-num-agents", type=int, default=2)
    parser.add_argument("--modality", default=None)
    parser.add_argument("--no-insert-se3-plugin-node", action="store_true")
    parser.add_argument("--source-export-script", default=str(DEFAULT_EXPORT_SCRIPT))
    return parser.parse_args()


def main():
    export_dynamic(parse_args())


if __name__ == "__main__":
    main()
