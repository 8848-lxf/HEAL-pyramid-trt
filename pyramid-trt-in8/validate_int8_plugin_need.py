#!/usr/bin/env python3
"""Validate whether dynamic HEAL/Pyramid INT8 plugins are worth implementing.

This script does not modify ONNX, TensorRT engines, or plugin binaries. It runs
benchmarks, layer profiles, and an optional short AP/raw-output evaluation, then
creates a decision report under:

  outputs/int8_plugin_decision/<run_name>/
"""

import argparse
import json
import os
import shlex
import shutil
import site
import subprocess
import sys
from pathlib import Path

import numpy as np

import path_utils as out_paths
from int8_plugin_decision_utils import (
    PLUGIN_NAMES,
    benchmark_speedup,
    collect_eval_metrics,
    decide,
    load_json,
    metric_mean,
    nested_get,
    summarize_profile,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TRT_ROOT = Path("/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118")

SHAPES = {
    1: (
        "imgs:1x1x3x288x512,"
        "rots:1x1x3x3,"
        "trans:1x1x3,"
        "intrins:1x1x3x3,"
        "post_rots:1x1x3x3,"
        "post_trans:1x1x3,"
        "pairwise_t_matrix:1x1x1x4x4"
    ),
    2: (
        "imgs:2x1x3x288x512,"
        "rots:2x1x3x3,"
        "trans:2x1x3,"
        "intrins:2x1x3x3,"
        "post_rots:2x1x3x3,"
        "post_trans:2x1x3,"
        "pairwise_t_matrix:1x2x2x4x4"
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Decide whether true INT8 BEVPool/BEVWarp dynamic plugins are worth developing.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--fp16-engine", required=True, help="Reference dynamic-agent FP16 TensorRT engine.")
    parser.add_argument("--int8-engine", required=True, help="Dynamic-agent INT8 Q/DQ TensorRT engine.")
    parser.add_argument("--plugins", required=True, help="Dynamic plugin shared library.")
    parser.add_argument("--input-dir", required=True, help="Dynamic npz input directory.")
    parser.add_argument("--shape-profile", required=True, help="Dynamic shape profile JSON.")
    parser.add_argument("--trt-root", default=os.environ.get("TRT_ROOT", str(DEFAULT_TRT_ROOT)))
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--limit", type=int, default=0, help="Optional benchmark frame limit; 0 uses all files in input-dir.")
    parser.add_argument("--profile-iterations", type=int, default=500)
    parser.add_argument("--profile-warmup", type=int, default=200)
    parser.add_argument("--boundary-window", type=int, default=4)
    parser.add_argument("--max-eval-frames", type=int, default=100)
    parser.add_argument("--config", default=None, help="HEAL config for optional AP/raw-output evaluation.")
    parser.add_argument("--checkpoint", default=None, help="PyTorch checkpoint for optional AP/raw-output evaluation.")
    parser.add_argument("--split", default="val")
    parser.add_argument("--require-num-agents", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--skip-profile", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--strict-profile", action="store_true", help="Fail the whole script if trtexec layer profile fails.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Write commands/report skeleton without running subprocesses.")
    return parser.parse_args()


def abs_path(path):
    resolved = out_paths.resolve_path(path, SCRIPT_DIR)
    return resolved.resolve() if resolved is not None else None


def rel_or_abs(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return SCRIPT_DIR / path


def shell_join(cmd):
    return " ".join(shlex.quote(str(item)) for item in cmd)


def write_command(path, cmd, env_prefix=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = ""
    if env_prefix:
        prefix = "\n".join("export {}={}".format(k, shlex.quote(str(v))) for k, v in env_prefix.items()) + "\n"
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n{}{}\n".format(prefix, shell_join(cmd)))
    try:
        path.chmod(0o755)
    except Exception:
        pass


def append_command(path, label, cmd):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write("\n# {}\n{}\n".format(label, shell_join(cmd)))


def command_env_prefix(env):
    keys = ("TRT_ROOT", "LD_LIBRARY_PATH", "ORT_TENSORRT_EXTRA_PLUGIN_LIB_PATHS", "CUDA_VISIBLE_DEVICES")
    return {key: env[key] for key in keys if env.get(key)}


def write_command_header(path, env):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    for key, value in command_env_prefix(env).items():
        lines.append("export {}={}".format(key, shlex.quote(str(value))))
    path.write_text("\n".join(lines) + "\n")
    try:
        path.chmod(0o755)
    except Exception:
        pass


def run_command(label, cmd, log_path, env, dry_run=False):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "label": label,
        "cmd": cmd,
        "cmd_text": shell_join(cmd),
        "log": str(log_path.resolve()),
        "returncode": None,
        "skipped": bool(dry_run),
    }
    if dry_run:
        log_path.write_text("[dry-run] {}\n{}\n".format(label, shell_join(cmd)))
        return result
    with log_path.open("w", buffering=1) as log:
        log.write("[cmd] {}\n\n".format(shell_join(cmd)))
        proc = subprocess.run(cmd, cwd=SCRIPT_DIR, env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
    result["returncode"] = proc.returncode
    if proc.returncode != 0:
        result["error"] = "command failed with return code {}".format(proc.returncode)
    return result


def detect_torch_lib():
    try:
        import torch  # noqa: WPS433

        lib_dir = Path(torch.__file__).resolve().parent / "lib"
        return lib_dir if lib_dir.is_dir() else None
    except Exception:
        return None


def detect_nvidia_lib_dirs():
    roots = []
    try:
        roots.extend(Path(item) for item in site.getsitepackages())
    except Exception:
        pass
    try:
        roots.append(Path(site.getusersitepackages()))
    except Exception:
        pass
    found = []
    for root in roots:
        nvidia_root = root / "nvidia"
        if not nvidia_root.is_dir():
            continue
        found.extend(path for path in nvidia_root.glob("*/lib") if path.is_dir())
    return found


def build_runtime_env(args, trt_root, plugin_so):
    env = os.environ.copy()
    lib_dirs = []
    for trt_lib in (trt_root / "lib", trt_root / "targets" / "x86_64-linux-gnu" / "lib"):
        if trt_lib.is_dir():
            lib_dirs.append(trt_lib)
    lib_dirs.append(plugin_so.parent)
    torch_lib = detect_torch_lib()
    if torch_lib:
        lib_dirs.append(torch_lib)
    lib_dirs.extend(detect_nvidia_lib_dirs())
    seen = set()
    ordered = []
    for path in lib_dirs:
        path = str(Path(path).resolve())
        if path not in seen:
            ordered.append(path)
            seen.add(path)
    old_ld = env.get("LD_LIBRARY_PATH", "")
    old_parts = [part for part in old_ld.split(":") if part]
    env["LD_LIBRARY_PATH"] = ":".join(ordered + [part for part in old_parts if part not in seen])
    env.setdefault("ORT_TENSORRT_EXTRA_PLUGIN_LIB_PATHS", str(plugin_so.resolve()))
    env.setdefault("TRT_ROOT", str(trt_root.resolve()))
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    return env, ordered


def run_text_command(cmd, env=None):
    try:
        return subprocess.check_output(cmd, cwd=SCRIPT_DIR, env=env, stderr=subprocess.STDOUT, text=True).strip()
    except Exception as exc:
        return "unavailable: {}".format(exc)


def check_environment(args, paths, env, lib_dirs):
    errors = []
    trt_root = paths["trt_root"]
    trtexec = paths["trtexec"]
    required = {
        "trtexec": trtexec,
        "fp16_engine": paths["fp16_engine"],
        "int8_engine": paths["int8_engine"],
        "plugins": paths["plugin_so"],
        "input_dir": paths["input_dir"],
        "shape_profile": paths["shape_profile"],
    }
    for name, path in required.items():
        if name == "input_dir":
            ok = Path(path).is_dir()
        else:
            ok = Path(path).is_file()
        if not ok:
            errors.append("{} not found: {}".format(name, path))
    env_info = {
        "trt_root": str(trt_root),
        "trtexec": str(trtexec),
        "trtexec_version": run_text_command([str(trtexec), "--version"], env=env) if trtexec.is_file() else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "ld_library_path": env.get("LD_LIBRARY_PATH", ""),
        "ld_library_path_added": [str(path) for path in lib_dirs],
        "ort_tensorrt_extra_plugin_lib_paths": env.get("ORT_TENSORRT_EXTRA_PLUGIN_LIB_PATHS"),
        "nvidia_smi": run_text_command(
            ["nvidia-smi", "--query-gpu=index,name,uuid,memory.total", "--format=csv,noheader"],
            env=env,
        ),
        "errors": errors,
    }
    return env_info, errors


def count_input_agents(input_dir):
    counts = {1: 0, 2: 0, "other": 0}
    examples = {}
    for path in sorted(Path(input_dir).glob("*.npz")):
        try:
            with np.load(path) as data:
                if "imgs" in data:
                    n = int(data["imgs"].shape[0])
                elif "pairwise_t_matrix" in data:
                    n = int(data["pairwise_t_matrix"].shape[1])
                else:
                    n = -1
        except Exception:
            n = -1
        if n in (1, 2):
            counts[n] += 1
            examples.setdefault(n, str(path.resolve()))
        else:
            counts["other"] += 1
    return {"counts": {"1": counts[1], "2": counts[2], "other": counts["other"]}, "examples": examples}


def selected_agent_modes(require_num_agents):
    if require_num_agents == 1:
        return [(1, "n1")]
    if require_num_agents == 2:
        return [(2, "n2")]
    return [(1, "n1"), (2, "n2"), (0, "mixed")]


def benchmark_label(precision, tag):
    return "{}_{}".format(precision, tag)


def run_benchmarks(args, paths, run_dir, env, errors):
    summaries = {}
    commands_path = run_dir / "commands" / "benchmark_commands.sh"
    write_command_header(commands_path, env)
    engines = {"fp16": paths["fp16_engine"], "int8": paths["int8_engine"]}
    for precision, engine in engines.items():
        for n, tag in selected_agent_modes(args.require_num_agents):
            label = benchmark_label(precision, tag)
            summary_path = run_dir / "benchmark" / "{}.json".format(label)
            log_path = run_dir / "benchmark" / "{}.log".format(label)
            subprocess_log_path = run_dir / "benchmark" / "{}_subprocess.log".format(label)
            cmd = [
                sys.executable,
                str(SCRIPT_DIR / "run_dynamic_trt_int8_benchmark.py"),
                "--engine",
                str(engine),
                "--trt-root",
                str(paths["trt_root"]),
                "--plugins",
                str(paths["plugin_so"]),
                "--input-dir",
                str(paths["input_dir"]),
                "--warmup",
                str(args.warmup),
                "--repeat",
                str(args.repeat),
                "--require-num-agents",
                str(n),
                "--summary",
                str(summary_path),
                "--log-file",
                str(log_path),
                "--precision",
                precision,
                "--overwrite",
            ]
            if args.limit:
                cmd.extend(["--limit", str(args.limit)])
            append_command(commands_path, label, cmd)
            result = run_command(label, cmd, subprocess_log_path, env, dry_run=args.dry_run)
            if result.get("returncode") not in (None, 0):
                errors.append(result)
            summaries[label] = load_json(summary_path, {"status": "missing_or_skipped", "command": result})
    return summaries


def profile_command(trtexec, engine, plugin_so, n, profile_json, warmup, iterations):
    return [
        str(trtexec),
        "--loadEngine={}".format(engine),
        "--staticPlugins={}".format(plugin_so),
        "--shapes={}".format(SHAPES[n]),
        "--dumpProfile",
        "--exportProfile={}".format(profile_json),
        "--profilingVerbosity=detailed",
        "--warmUp={}".format(warmup),
        "--iterations={}".format(iterations),
        "--separateProfileRun",
    ]


def run_profiles(args, paths, run_dir, env, errors):
    summaries = {}
    engines = {"fp16": paths["fp16_engine"], "int8": paths["int8_engine"]}
    for precision, engine in engines.items():
        for n, tag in ((1, "n1"), (2, "n2")):
            label = "{}_{}".format(precision, tag)
            profile_json = run_dir / "profile" / "{}.json".format(label)
            profile_log = run_dir / "profile" / "{}.log".format(label)
            summary_path = run_dir / "profile" / "{}_summary.json".format(label)
            cmd = profile_command(
                paths["trtexec"],
                engine,
                paths["plugin_so"],
                n,
                profile_json,
                args.profile_warmup,
                args.profile_iterations,
            )
            write_command(run_dir / "commands" / "trtexec_{}.sh".format(label), cmd, env_prefix=command_env_prefix(env))
            result = run_command("profile_{}".format(label), cmd, profile_log, env, dry_run=args.dry_run)
            if result.get("returncode") not in (None, 0):
                errors.append(result)
                if args.strict_profile:
                    raise RuntimeError("trtexec profile failed for {}; see {}".format(label, profile_log))
            summary = summarize_profile(profile_json=profile_json, log_path=profile_log, boundary_window=args.boundary_window)
            summary["command"] = result
            out_paths.write_json(summary_path, summary)
            summaries["{}_summary".format(label)] = summary
    return summaries


def run_eval(args, paths, run_dir, env, errors):
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    if not args.config or not args.checkpoint:
        skip_payload = {
            "status": "skipped",
            "reason": "未提供 config/checkpoint，跳过 AP/raw output 验证。",
        }
        out_paths.write_json(eval_dir / "eval_debug100.json", skip_payload)
        return skip_payload

    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "eval_dynamic_int8_trt_pytorch_compare.py"),
        "--config",
        str(abs_path(args.config)),
        "--checkpoint",
        str(abs_path(args.checkpoint)),
        "--engine",
        str(paths["int8_engine"]),
        "--fp16-engine",
        str(paths["fp16_engine"]),
        "--trt-root",
        str(paths["trt_root"]),
        "--plugins",
        str(paths["plugin_so"]),
        "--split",
        args.split,
        "--max-frames",
        str(args.max_eval_frames),
        "--require-num-agents",
        str(args.require_num_agents),
        "--gpu",
        str(args.gpu),
        "--warmup",
        "5",
        "--repeat",
        "1",
        "--compare-raw-outputs",
        "--engine-name",
        "trt_int8_engine",
        "--fp16-engine-name",
        "trt_fp16_engine",
        "--torch-name",
        "torch_model",
        "--out",
        str(eval_dir / "summary.json"),
        "--log-file",
        str(eval_dir / "eval.log"),
        "--overwrite",
    ]
    write_command(run_dir / "commands" / "eval_command.sh", cmd, env_prefix=command_env_prefix(env))
    result = run_command("eval_debug{}".format(args.max_eval_frames), cmd, eval_dir / "eval_subprocess.log", env, dry_run=args.dry_run)
    if result.get("returncode") not in (None, 0):
        errors.append(result)
    summary_path = eval_dir / "summary.json"
    debug_path = eval_dir / "eval_debug{}.json".format(args.max_eval_frames)
    if summary_path.is_file() and summary_path.resolve() != debug_path.resolve():
        try:
            shutil.copy2(summary_path, debug_path)
        except Exception:
            pass
    metrics = collect_eval_metrics(eval_dir)
    metrics["command"] = result
    return metrics


def round_value(value, digits=3):
    if value is None:
        return "-"
    try:
        return "{:.{}f}".format(float(value), digits)
    except Exception:
        return str(value)


def timing(summary, key, stat="mean_ms"):
    return nested_get(summary, ("timings", key, stat), None)


def render_benchmark_table(bench):
    lines = [
        "| precision | agent mode | frames | engine mean | engine median | engine p90 | host mean | wall mean | speedup vs FP16 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tag in ("n1", "n2", "mixed"):
        fp16 = bench.get("fp16_{}".format(tag), {})
        int8 = bench.get("int8_{}".format(tag), {})
        for precision, summary in (("fp16", fp16), ("int8", int8)):
            if not summary:
                continue
            speedup = 1.0 if precision == "fp16" else benchmark_speedup(fp16, int8)
            lines.append(
                "| {precision} | {tag} | {frames} | {engine_mean} | {engine_median} | {engine_p90} | {host} | {wall} | {speedup} |".format(
                    precision=precision,
                    tag=tag,
                    frames=summary.get("num_frames", "-"),
                    engine_mean=round_value(timing(summary, "engine_infer")),
                    engine_median=round_value(timing(summary, "engine_infer", "median_ms")),
                    engine_p90=round_value(timing(summary, "engine_infer", "p90_ms")),
                    host=round_value(timing(summary, "host_h2d_execute_d2h")),
                    wall=round_value(timing(summary, "wall_total_no_dataloader")),
                    speedup=round_value(speedup, 3),
                )
            )
    return "\n".join(lines)


def render_profile_table(profiles):
    lines = [
        "| precision | agent mode | total layer ms | plugin % | boundary % | Q/DQ % | reformat % | conv % | source |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for tag in ("n1", "n2"):
        for precision in ("fp16", "int8"):
            prof = profiles.get("{}_{}_summary".format(precision, tag), {})
            if not prof:
                continue
            lines.append(
                "| {precision} | {tag} | {total} | {plugin} | {boundary} | {qdq} | {reformat} | {conv} | {source} |".format(
                    precision=precision,
                    tag=tag,
                    total=round_value(prof.get("total_layer_time_ms")),
                    plugin=round_value(prof.get("plugin_pct")),
                    boundary=round_value(prof.get("plugin_boundary_pct")),
                    qdq=round_value(prof.get("qdq_pct")),
                    reformat=round_value(prof.get("reformat_pct")),
                    conv=round_value(prof.get("conv_pct")),
                    source=prof.get("source", "-"),
                )
            )
    return "\n".join(lines)


def render_plugin_breakdown(profiles):
    lines = [
        "| precision | agent mode | BEVPoolDynamicTRT | BEVWarpDynamicTRT | Inverse3x3TRT | SE3InverseTRT |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for tag in ("n1", "n2"):
        for precision in ("fp16", "int8"):
            prof = profiles.get("{}_{}_summary".format(precision, tag), {})
            breakdown = prof.get("plugin_breakdown", {})
            if not breakdown:
                continue
            lines.append(
                "| {precision} | {tag} | {pool} | {warp} | {inv3} | {se3} |".format(
                    precision=precision,
                    tag=tag,
                    pool=round_value(breakdown.get("BEVPoolDynamicTRT")),
                    warp=round_value(breakdown.get("BEVWarpDynamicTRT")),
                    inv3=round_value(breakdown.get("Inverse3x3TRT")),
                    se3=round_value(breakdown.get("SE3InverseTRT")),
                )
            )
    return "\n".join(lines)


def render_accuracy(eval_payload):
    if eval_payload.get("status") == "skipped":
        return eval_payload.get("reason", "eval skipped")
    summary = eval_payload.get("summary", {})
    lines = [
        "| model | AP@0.30 | AP@0.50 | AP@0.70 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for result in summary.get("results", []):
        ap = result.get("AP", {})
        lines.append(
            "| {name} | {ap30} | {ap50} | {ap70} |".format(
                name=result.get("name", "-"),
                ap30=round_value(ap.get("AP@0.30")),
                ap50=round_value(ap.get("AP@0.50")),
                ap70=round_value(ap.get("AP@0.70")),
            )
        )
    raw = eval_payload.get("raw", {})
    raw_lines = []
    for pair, by_output in raw.get("summary", {}).items():
        for name in ("cls_preds", "reg_preds", "dir_preds", "occ_single_0", "occ_single_1", "occ_single_2"):
            item = by_output.get(name, {})
            if item:
                raw_lines.append("- `{}` `{}` mean_abs_diff={} max_abs_diff={}".format(
                    pair,
                    name,
                    round_value(item.get("mean_abs_diff_mean"), 6),
                    round_value(item.get("max_abs_diff_max"), 6),
                ))
    if raw_lines:
        lines.append("\nRaw output diff highlights:\n" + "\n".join(raw_lines[:18]))
    return "\n".join(lines)


def recommended_next_experiments(decision):
    if decision.get("primary_bottleneck") != "quantization_accuracy":
        return "当前结论不是量化精度瓶颈优先级最高；下一步按 decision 的 next_action 执行。"
    return "\n".join([
        "建议先做更保守的量化实验，而不是直接写 INT8 plugin：",
        "",
        "```bash",
        "python quantize_dynamic_onnx_modelopt.py \\",
        "  --onnx original_heal_dynamic_plugin_fp32.onnx \\",
        "  --output-root outputs \\",
        "  --model-name original \\",
        "  --run-name original_int8_qdq_conservative \\",
        "  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \\",
        "  --calib-data outputs/calib/<calib_run>/calib_data_dynamic_agent_mixed.npz \\",
        "  --shape-profile shape_profile_dynamic_agent.json \\",
        "  --op-types-to-exclude MatMul Resize Add Mul ConvTranspose BatchNormalization Cast \\",
        "  --simplify",
        "```",
        "",
        "如果量化脚本支持 `--nodes-to-exclude-regex`，再试：",
        "",
        "```bash",
        "--nodes-to-exclude-regex \"cls|reg|dir|occ|head\"",
        "--nodes-to-exclude-regex \"BEVPool|BEVWarp|warp|fusion|pyramid\"",
        "```",
        "",
        "如果当前脚本还不支持该参数，请先给 `quantize_dynamic_onnx_modelopt.py` 增加 `--nodes-to-exclude-regex`。",
    ])


def write_report(run_dir, args, paths, env_info, input_stats, summary):
    decision = summary.get("decision", {})
    report = [
        "# INT8 Plugin Decision Report",
        "",
        "## Experiment Config",
        "",
        "- FP16 engine: `{}`".format(paths["fp16_engine"]),
        "- INT8 engine: `{}`".format(paths["int8_engine"]),
        "- Plugin so: `{}`".format(paths["plugin_so"]),
        "- Input dir: `{}`".format(paths["input_dir"]),
        "- Shape profile: `{}`".format(paths["shape_profile"]),
        "- TensorRT root: `{}`".format(paths["trt_root"]),
        "- CUDA_VISIBLE_DEVICES: `{}`".format(env_info.get("cuda_visible_devices")),
        "- Agent frame counts: `{}`".format(input_stats.get("counts")),
        "- Dynamic plugins checked: `{}`".format(", ".join(PLUGIN_NAMES)),
        "",
        "## Benchmark",
        "",
        render_benchmark_table(summary.get("benchmark", {})),
        "",
        "## Layer Profile",
        "",
        render_profile_table(summary.get("profile", {})),
        "",
        "## Plugin Breakdown",
        "",
        render_plugin_breakdown(summary.get("profile", {})),
        "",
        "## Accuracy / Raw Output",
        "",
        render_accuracy(summary.get("eval", {})),
        "",
        "## Decision",
        "",
        "- should_implement_int8_plugin: `{}`".format(decision.get("should_implement_int8_plugin")),
        "- confidence: `{}`".format(decision.get("confidence")),
        "- primary_bottleneck: `{}`".format(decision.get("primary_bottleneck")),
        "- reason: {}".format(decision.get("reason")),
        "- next_action: {}".format(decision.get("next_action")),
        "",
        "## Recommended Next Experiment",
        "",
        recommended_next_experiments(decision),
        "",
    ]
    if summary.get("errors"):
        report.extend([
            "## Errors",
            "",
            "Some subprocesses failed. The partial outputs are still usable; see `decision_summary.json` and command logs.",
            "",
        ])
        for item in summary["errors"][:12]:
            report.append("- `{}`: {}".format(item.get("label"), item.get("error", "failed")))
    path = run_dir / "decision_report.md"
    path.write_text("\n".join(report))
    return path


def main():
    args = parse_args()
    default_name = args.run_name or "int8_plugin_decision_{}".format(out_paths.timestamp())
    run_dir = out_paths.make_run_dir(
        args.output_root,
        ("int8_plugin_decision",),
        run_name=default_name,
        overwrite=args.overwrite,
    )
    for subdir in ("benchmark", "profile", "eval", "commands"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=True)

    paths = {
        "fp16_engine": abs_path(args.fp16_engine),
        "int8_engine": abs_path(args.int8_engine),
        "plugin_so": abs_path(args.plugins),
        "input_dir": abs_path(args.input_dir),
        "shape_profile": abs_path(args.shape_profile),
        "trt_root": abs_path(args.trt_root),
    }
    paths["trtexec"] = paths["trt_root"] / "bin" / "trtexec"
    env, lib_dirs = build_runtime_env(args, paths["trt_root"], paths["plugin_so"])
    env_info, env_errors = check_environment(args, paths, env, lib_dirs)
    input_stats = count_input_agents(paths["input_dir"]) if paths["input_dir"].is_dir() else {"counts": {}}
    errors = [{"label": "environment", "error": item} for item in env_errors]

    run_config = out_paths.run_config(
        args,
        output_files={
            "run_dir": str(run_dir.resolve()),
            "decision_summary": str((run_dir / "decision_summary.json").resolve()),
            "decision_report": str((run_dir / "decision_report.md").resolve()),
        },
        extra={
            "script": Path(__file__).name,
            "paths": paths,
            "environment": env_info,
            "input_stats": input_stats,
            "dry_run": args.dry_run,
        },
    )
    out_paths.write_json(run_dir / "run_config.json", run_config)

    print("[decision] run dir:", run_dir.resolve())
    print("[decision] input agent counts:", input_stats.get("counts"))
    if env_errors:
        print("[decision][warning] environment issues:", env_errors)
    if args.dry_run:
        print("[decision] dry-run: commands will be written but not executed")

    benchmark = {}
    profile = {}
    eval_payload = {"status": "skipped", "reason": "eval stage not run"}
    if not env_errors or args.dry_run:
        if args.skip_benchmark:
            benchmark = {"status": "skipped"}
        else:
            benchmark = run_benchmarks(args, paths, run_dir, env, errors)
        if args.skip_profile:
            profile = {"status": "skipped"}
        else:
            profile = run_profiles(args, paths, run_dir, env, errors)
        if args.skip_eval:
            eval_payload = {"status": "skipped", "reason": "skip-eval was set"}
        else:
            eval_payload = run_eval(args, paths, run_dir, env, errors)
    else:
        print("[decision][warning] skipping subprocesses because required files are missing")

    summary = {
        "run_dir": str(run_dir.resolve()),
        "dry_run": args.dry_run,
        "paths": out_paths.jsonable(paths),
        "environment": env_info,
        "input_stats": input_stats,
        "benchmark": benchmark,
        "profile": profile,
        "eval": eval_payload,
        "errors": errors,
    }
    summary["decision"] = decide(summary)
    out_paths.write_json(run_dir / "decision_summary.json", summary)
    report_path = write_report(run_dir, args, paths, env_info, input_stats, summary)
    print("[decision] summary:", (run_dir / "decision_summary.json").resolve())
    print("[decision] report:", report_path.resolve())
    print(json.dumps(summary["decision"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
