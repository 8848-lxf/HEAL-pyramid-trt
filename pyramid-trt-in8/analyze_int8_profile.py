#!/usr/bin/env python3
"""Summarize TensorRT INT8 profile logs."""

import argparse
import json
import re
import shutil
from pathlib import Path

import path_utils as out_paths


CATEGORIES = (
    "INT8",
    "FP16",
    "FP32_TF32",
    "Reformatting_CopyNode",
    "QuantizeLinear",
    "DequantizeLinear",
    "BEVPoolDynamicTRT",
    "BEVWarpDynamicTRT",
    "Other",
)


def parse_time_ms(line):
    patterns = (
        r"(?P<time>[0-9]+(?:\.[0-9]+)?)\s*ms",
        r"(?P<time>[0-9]+(?:\.[0-9]+)?)\s*us",
    )
    for pattern in patterns:
        match = re.search(pattern, line, re.IGNORECASE)
        if match:
            value = float(match.group("time"))
            return value / 1000.0 if "us" in match.group(0).lower() else value
    return 0.0


def categorize(line):
    lowered = line.lower()
    if "bevpooldynamictrt" in lowered:
        return "BEVPoolDynamicTRT"
    if "bevwarpdynamictrt" in lowered:
        return "BEVWarpDynamicTRT"
    if "dequantizelinear" in lowered or "dequantize" in lowered:
        return "DequantizeLinear"
    if "quantizelinear" in lowered or re.search(r"\bquantize\b", lowered):
        return "QuantizeLinear"
    if "reformatting copynode" in lowered or "reformat" in lowered:
        return "Reformatting_CopyNode"
    if "int8" in lowered or "kint8" in lowered:
        return "INT8"
    if "fp16" in lowered or "half" in lowered or "khalf" in lowered:
        return "FP16"
    if "fp32" in lowered or "tf32" in lowered or "float" in lowered or "kfloat" in lowered:
        return "FP32_TF32"
    return "Other"


def looks_like_layer_line(line):
    lowered = line.lower()
    needles = (
        "layer",
        "profile",
        "time",
        "ms",
        "copynode",
        "quantize",
        "dequantize",
        "bevpooldynamictrt",
        "bevwarpdynamictrt",
        "int8",
        "fp16",
        "fp32",
        "tf32",
    )
    return any(needle in lowered for needle in needles)


def analyze(path):
    path = Path(path)
    stats = {name: {"count": 0, "time_ms": 0.0, "examples": []} for name in CATEGORIES}
    lines = path.read_text(errors="replace").splitlines()
    matched_lines = 0
    for line in lines:
        if not looks_like_layer_line(line):
            continue
        matched_lines += 1
        category = categorize(line)
        stats[category]["count"] += 1
        stats[category]["time_ms"] += parse_time_ms(line)
        if len(stats[category]["examples"]) < 5:
            stats[category]["examples"].append(line.strip())

    total_time = sum(item["time_ms"] for item in stats.values())
    for item in stats.values():
        item["time_pct"] = 100.0 * item["time_ms"] / total_time if total_time > 0 else 0.0
    recommendations = []
    qdq_time = stats["QuantizeLinear"]["time_ms"] + stats["DequantizeLinear"]["time_ms"] + stats["Reformatting_CopyNode"]["time_ms"]
    if total_time > 0 and qdq_time / total_time > 0.15:
        recommendations.append("下一步需要实现 plugin INT8 feature input/output 支持，当前 Reformat/QDQ 占比偏高。")
    if stats["BEVPoolDynamicTRT"]["count"] or stats["BEVWarpDynamicTRT"]["count"]:
        recommendations.append("当前 custom plugin 仍按 FP16/FP32 fallback 策略运行，profile 中应关注插件边界 Q/DQ 和 Reformat。")
    return {
        "profile": str(path),
        "line_count": len(lines),
        "matched_profile_lines": matched_lines,
        "total_parsed_time_ms": total_time,
        "categories": stats,
        "recommendations": recommendations,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze TensorRT INT8 profile log.")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--out", default=None, help="Legacy explicit summary path. If omitted, writes under --output-root.")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--model-name", default="auto", choices=["auto", "original", "pruned"])
    parser.add_argument("--precision", default="int8")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    profile_path = out_paths.resolve_path(args.profile)
    if not profile_path.is_file():
        raise FileNotFoundError("profile log not found: {}".format(profile_path))
    model_name = out_paths.normalize_model_name(args.model_name, profile_path)
    if out_paths.explicit_flag("--out"):
        out_path = out_paths.resolve_path(args.out)
        run_dir = out_path.parent
        print("[profile][warning] --out is legacy explicit output; consider --output-root outputs --run-name ...")
        if out_path.exists() and not args.overwrite:
            raise FileExistsError("profile summary exists and --overwrite was not set: {}".format(out_path))
    else:
        run_name = args.run_name or out_paths.default_run_name(model_name, args.precision, "profile", ts=out_paths.timestamp())
        run_dir = out_paths.make_run_dir(args.output_root, ("profiles", model_name, args.precision), run_name=run_name, overwrite=args.overwrite)
        out_path = run_dir / "profile_summary.json"
    run_dir.mkdir(parents=True, exist_ok=True)
    copied_profile = run_dir / profile_path.name
    if profile_path.resolve() != copied_profile.resolve():
        shutil.copy2(profile_path, copied_profile)
    summary = analyze(profile_path)
    summary["copied_profile"] = str(copied_profile.resolve())
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    run_config_path = run_dir / "run_config.json"
    out_paths.write_json(
        run_config_path,
        out_paths.run_config(
            args,
            output_files={"summary": str(out_path.resolve()), "profile": str(copied_profile.resolve())},
            extra={"script": Path(__file__).name, "model_name": model_name, "run_dir": str(run_dir.resolve())},
        ),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("[profile] summary:", out_path)
    print("[profile] run config:", run_config_path.resolve())


if __name__ == "__main__":
    main()
