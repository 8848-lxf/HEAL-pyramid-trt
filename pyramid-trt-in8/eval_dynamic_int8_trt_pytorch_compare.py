#!/usr/bin/env python3
"""Evaluate a dynamic-agent INT8 TRT engine against PyTorch and optionally FP16 TRT.

Example:
python eval_dynamic_int8_trt_pytorch_compare.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --checkpoint /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/net_epoch_bestval_at21.pth \
  --engine original_heal_dynamic_plugin_int8.engine \
  --fp16-engine ../pyramid-trt/original_heal_dynamic_plugin_fp16.engine \
  --plugins plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so \
  --split val \
  --max-frames 0 \
  --scan-frames 0 \
  --require-num-agents 0 \
  --compare-raw-outputs \
  --warmup 5 \
  --repeat 1 \
  --gpu 5 \
  --out dynamic_original_int8_eval.json
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

import path_utils as out_paths
from eval_dynamic_trt_pytorch_compare import (  # noqa: E402
    DEFAULT_TRT_ROOT,
    TRT_DIR,
    OUTPUT_NAMES,
    DynamicEvalTrtRunner,
    EvalBreakdownProfiler,
    build_torch_wrapper,
    calculate_ap,
    collect_batches,
    count_pred_boxes,
    detect_nms_backend,
    extract_npz,
    latency_summary,
    load_hypes,
    make_result_stat,
    normalize_hype_data_paths,
    parse_float_list,
    resolve_path,
    safe_token,
    split_plugins,
    sync_cuda,
    to_device,
    trt_outputs_to_torch_tuple,
    update_result_stat,
    wrapper_outputs_to_ego_dict,
    run_torch_wrapper,
    install_wrapper_method_profiler,
)


def compare_tensor_tuple(lhs_tuple, rhs_tuple, pair_name, sample_name, eps=1e-6):
    rows = []
    for name, lhs, rhs in zip(OUTPUT_NAMES, lhs_tuple, rhs_tuple):
        a = lhs.detach().cpu().numpy().astype(np.float32)
        b = rhs.detach().cpu().numpy().astype(np.float32)
        row = {
            "pair": pair_name,
            "sample": sample_name,
            "name": name,
            "lhs_shape": list(a.shape),
            "rhs_shape": list(b.shape),
        }
        if a.shape == b.shape:
            diff = np.abs(a - b)
            denom = np.maximum(np.abs(b), float(eps))
            rel = diff / denom
            row.update({
                "max_abs_diff": float(diff.max()) if diff.size else 0.0,
                "mean_abs_diff": float(diff.mean()) if diff.size else 0.0,
                "max_rel_diff": float(rel.max()) if rel.size else 0.0,
                "mean_rel_diff": float(rel.mean()) if rel.size else 0.0,
            })
        else:
            row["shape_mismatch"] = True
        rows.append(row)
    return rows


def summarize_raw_rows(rows):
    summary = {}
    for pair in sorted({row["pair"] for row in rows}):
        summary[pair] = {}
        for name in OUTPUT_NAMES:
            vals = [row for row in rows if row["pair"] == pair and row["name"] == name and "shape_mismatch" not in row]
            if not vals:
                continue
            summary[pair][name] = {
                "max_abs_diff_max": float(max(row["max_abs_diff"] for row in vals)),
                "max_abs_diff_mean": float(np.mean([row["max_abs_diff"] for row in vals])),
                "mean_abs_diff_mean": float(np.mean([row["mean_abs_diff"] for row in vals])),
                "max_rel_diff_max": float(max(row["max_rel_diff"] for row in vals)),
                "mean_rel_diff_mean": float(np.mean([row["mean_rel_diff"] for row in vals])),
            }
    return summary


def run_engine_repeats(runner, arrays, repeat):
    outputs = None
    engine_runs = []
    host_runs = []
    for _ in range(max(1, repeat)):
        outputs, engine_ms, host_ms = runner.run(arrays)
        engine_runs.append(engine_ms)
        host_runs.append(host_ms)
    return outputs, float(statistics.mean(engine_runs)), float(statistics.mean(host_runs))


def make_engine_result(name, num_frames, stat, timings, pred_counts, thresholds):
    return {
        "name": name,
        "num_frames": int(num_frames),
        "AP": calculate_ap(stat, thresholds),
        "timings": {key: latency_summary(value) for key, value in timings.items()},
        "pred_boxes": latency_summary(pred_counts),
    }


def evaluate(target_runner, torch_wrapper, dataset, batches, device, args, thresholds, fp16_runner=None):
    int8_stat = make_result_stat(thresholds)
    torch_stat = make_result_stat(thresholds)
    breakdown_profiler = EvalBreakdownProfiler(device) if getattr(args, "profile_breakdown", False) else None
    method_profiler = install_wrapper_method_profiler(torch_wrapper, device) if getattr(args, "profile_breakdown", False) else None
    if breakdown_profiler is not None:
        breakdown_profiler.install()
    fp16_stat = make_result_stat(thresholds) if fp16_runner else None
    int8_timings = {
        "input_npz_prepare": [],
        "engine_infer": [],
        "host_h2d_execute_d2h": [],
        "postprocess": [],
        "engine_plus_postprocess": [],
        "wall_total_no_dataloader": [],
    }
    fp16_timings = {key: [] for key in int8_timings} if fp16_runner else None
    torch_timings = {"infer": [], "postprocess": [], "infer_plus_postprocess": [], "wall_total_no_dataloader": []}
    int8_pred_counts = []
    fp16_pred_counts = []
    torch_pred_counts = []
    raw_rows = []

    with torch.inference_mode():
        for frame_idx, batch in enumerate(batches):
            frame_name = "frame_{:06d}".format(frame_idx)
            frame_start = time.perf_counter()
            arrays_start = frame_start
            arrays = extract_npz(batch)
            arrays_ms = (time.perf_counter() - arrays_start) * 1000.0

            int8_outputs, int8_engine_ms, int8_host_ms = run_engine_repeats(target_runner, arrays, args.repeat)
            int8_tuple = trt_outputs_to_torch_tuple(int8_outputs, target_runner.output_names, device)
            batch_device = to_device(batch, device)
            if breakdown_profiler is not None:
                post_start = breakdown_profiler.begin_postprocess(args.engine_name)
                int8_post_result = dataset.post_process(batch_device, wrapper_outputs_to_ego_dict(int8_tuple))
                int8_post_ms = breakdown_profiler.end_postprocess(args.engine_name, post_start)
            else:
                sync_cuda(device)
                post_start = time.perf_counter()
                int8_post_result = dataset.post_process(batch_device, wrapper_outputs_to_ego_dict(int8_tuple))
                sync_cuda(device)
                int8_post_ms = (time.perf_counter() - post_start) * 1000.0
            update_result_stat(int8_stat, int8_post_result, thresholds)
            int8_timings["input_npz_prepare"].append(arrays_ms)
            int8_timings["engine_infer"].append(int8_engine_ms)
            int8_timings["host_h2d_execute_d2h"].append(int8_host_ms)
            int8_timings["postprocess"].append(int8_post_ms)
            int8_timings["engine_plus_postprocess"].append(int8_engine_ms + int8_post_ms)
            int8_timings["wall_total_no_dataloader"].append((time.perf_counter() - frame_start) * 1000.0)
            int8_pred_counts.append(count_pred_boxes(int8_post_result))

            fp16_tuple = None
            if fp16_runner:
                fp16_frame_start = time.perf_counter()
                fp16_outputs, fp16_engine_ms, fp16_host_ms = run_engine_repeats(fp16_runner, arrays, args.repeat)
                fp16_tuple = trt_outputs_to_torch_tuple(fp16_outputs, fp16_runner.output_names, device)
                if breakdown_profiler is not None:
                    fp16_post_start = breakdown_profiler.begin_postprocess(args.fp16_engine_name)
                    fp16_post_result = dataset.post_process(batch_device, wrapper_outputs_to_ego_dict(fp16_tuple))
                    fp16_post_ms = breakdown_profiler.end_postprocess(args.fp16_engine_name, fp16_post_start)
                else:
                    sync_cuda(device)
                    fp16_post_start = time.perf_counter()
                    fp16_post_result = dataset.post_process(batch_device, wrapper_outputs_to_ego_dict(fp16_tuple))
                    sync_cuda(device)
                    fp16_post_ms = (time.perf_counter() - fp16_post_start) * 1000.0
                update_result_stat(fp16_stat, fp16_post_result, thresholds)
                fp16_timings["input_npz_prepare"].append(0.0)
                fp16_timings["engine_infer"].append(fp16_engine_ms)
                fp16_timings["host_h2d_execute_d2h"].append(fp16_host_ms)
                fp16_timings["postprocess"].append(fp16_post_ms)
                fp16_timings["engine_plus_postprocess"].append(fp16_engine_ms + fp16_post_ms)
                fp16_timings["wall_total_no_dataloader"].append((time.perf_counter() - fp16_frame_start) * 1000.0)
                fp16_pred_counts.append(count_pred_boxes(fp16_post_result))

            torch_frame_start = time.perf_counter()
            torch_tuple, torch_infer_ms = run_torch_wrapper(torch_wrapper, arrays, device, args.repeat)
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
            update_result_stat(torch_stat, torch_post_result, thresholds)
            torch_timings["infer"].append(torch_infer_ms)
            torch_timings["postprocess"].append(torch_post_ms)
            torch_timings["infer_plus_postprocess"].append(torch_infer_ms + torch_post_ms)
            torch_timings["wall_total_no_dataloader"].append((time.perf_counter() - torch_frame_start) * 1000.0)
            torch_pred_counts.append(count_pred_boxes(torch_post_result))

            if args.compare_raw_outputs:
                raw_rows.extend(compare_tensor_tuple(int8_tuple, torch_tuple, "{}_vs_{}".format(args.engine_name, args.torch_name), frame_name))
                if fp16_tuple is not None:
                    raw_rows.extend(compare_tensor_tuple(int8_tuple, fp16_tuple, "{}_vs_{}".format(args.engine_name, args.fp16_engine_name), frame_name))

            if args.progress_interval and (frame_idx + 1) % args.progress_interval == 0:
                print(
                    "[eval-int8] frame {}/{} int8={:.3f}ms int8_post={:.3f}ms torch={:.3f}ms torch_post={:.3f}ms".format(
                        frame_idx + 1,
                        len(batches),
                        int8_engine_ms,
                        int8_post_ms,
                        torch_infer_ms,
                        torch_post_ms,
                    ),
                    flush=True,
                )

    int8_result = make_engine_result(args.engine_name, len(batches), int8_stat, int8_timings, int8_pred_counts, thresholds)
    torch_result = {
        "name": args.torch_name,
        "num_frames": int(len(batches)),
        "AP": calculate_ap(torch_stat, thresholds),
        "timings": {key: latency_summary(value) for key, value in torch_timings.items()},
        "pred_boxes": latency_summary(torch_pred_counts),
    }
    results = [int8_result, torch_result]
    if fp16_runner:
        fp16_result = make_engine_result(args.fp16_engine_name, len(batches), fp16_stat, fp16_timings, fp16_pred_counts, thresholds)
        results.insert(1, fp16_result)
    if breakdown_profiler is not None:
        for result in results:
            result["postprocess_breakdown"] = breakdown_profiler.summary(result["name"], len(batches))
        torch_result["torch_method_breakdown"] = method_profiler.summary(len(batches)) if method_profiler is not None else {}
        breakdown_profiler.close()
        if method_profiler is not None:
            method_profiler.close()
    return results, raw_rows


def next_eval_run_index(output_root):
    output_root = Path(output_root)
    if not output_root.is_dir():
        return 1
    max_idx = 0
    for path in output_root.iterdir():
        if path.is_dir() and "_run" in path.name:
            try:
                max_idx = max(max_idx, int(path.name.rsplit("_run", 1)[1]))
            except Exception:
                pass
    return max_idx + 1


def write_outputs(summary, raw_rows, args):
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=bool(args.overwrite))
    output_files = {}
    for result in summary["results"]:
        path = run_dir / "{}_metrics.json".format(safe_token(result["name"]))
        if path.exists() and not args.overwrite:
            raise FileExistsError("metrics file exists and --overwrite was not set: {}".format(path))
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        output_files[result["name"]] = str(path)
    if raw_rows:
        raw_path = run_dir / "raw_output_compare.json"
        raw_payload = {"rows": raw_rows, "summary": summarize_raw_rows(raw_rows)}
        raw_path.write_text(json.dumps(raw_payload, indent=2, ensure_ascii=False))
        summary["raw_output_compare"] = raw_payload["summary"]
        output_files["raw_output_compare"] = str(raw_path)
    summary["run_dir"] = str(run_dir)
    summary["output_files"] = output_files
    summary_path = run_dir / "summary.json"
    if summary_path.exists() and not args.overwrite:
        raise FileExistsError("summary exists and --overwrite was not set: {}".format(summary_path))
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = run_dir / out_path.name
    if out_path.exists() and out_path.resolve() != summary_path.resolve() and not args.overwrite:
        raise FileExistsError("out file exists and --overwrite was not set: {}".format(out_path))
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    run_config_path = run_dir / "run_config.json"
    out_paths.write_json(
        run_config_path,
        out_paths.run_config(
            args,
            output_files={**output_files, "summary": str(summary_path), "out": str(out_path), "log": str(Path(args.log_file).resolve())},
            extra={"script": Path(__file__).name, "model_name": args.model_name, "run_dir": str(run_dir.resolve())},
        ),
    )
    output_files["run_config"] = str(run_config_path)
    return out_path, summary_path


def resolve_eval_outputs(args):
    model_name = out_paths.normalize_model_name(args.model_name, args.checkpoint, args.engine)
    args.model_name = model_name
    explicit_eval_root = out_paths.explicit_flag("--eval-output-root")
    explicit_output_root = out_paths.explicit_flag("--output-root")
    explicit_run_name = out_paths.explicit_flag("--run-name")
    explicit_out = out_paths.explicit_flag("--out")
    if explicit_eval_root:
        root = resolve_path(args.eval_output_root)
        run_name = args.run_name or out_paths.default_run_name(model_name, "int8_vs_fp16_vs_torch", ts=out_paths.timestamp())
        run_dir = out_paths.unique_dir(root, run_name, overwrite=args.overwrite)
    elif explicit_output_root or explicit_run_name:
        root = out_paths.resolve_path(args.output_root)
        run_name = args.run_name or out_paths.default_run_name(model_name, "int8_vs_fp16_vs_torch", ts=out_paths.timestamp())
        run_dir = out_paths.unique_dir(root, run_name, overwrite=args.overwrite)
    elif explicit_out:
        out_path = resolve_path(args.out)
        run_dir = out_path.parent
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_name = args.run_name or out_paths.default_run_name(model_name, "int8_vs_fp16_vs_torch", ts=out_paths.timestamp())
        run_dir = out_paths.make_run_dir(args.output_root, ("eval", model_name), run_name=run_name, overwrite=args.overwrite)
    args.run_dir = str(run_dir)
    if not explicit_out:
        args.out = "summary.json"
    args.log_file = str(resolve_path(args.log_file) if args.log_file else (run_dir / "eval.log"))
    return args


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate dynamic-agent INT8 TRT engine vs PyTorch and optional FP16 TRT.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--engine", required=True, help="Target INT8 or FP16 dynamic TensorRT engine.")
    parser.add_argument("--fp16-engine", default=None, help="Optional reference FP16 dynamic TensorRT engine for raw/output/AP comparison.")
    parser.add_argument("--trt-root", default=str(DEFAULT_TRT_ROOT))
    parser.add_argument("--plugins", default="plugins/heal_dynamic_trt_plugins/build/libheal_dynamic_trt_plugins.so")
    parser.add_argument("--split", default="val")
    parser.add_argument("--data-root-base", default=str(TRT_DIR.parents[1]))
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
    parser.add_argument("--engine-name", default="trt_int8_engine")
    parser.add_argument("--fp16-engine-name", default="trt_fp16_engine")
    parser.add_argument("--torch-name", default="torch_model")
    parser.add_argument("--modality", default=None)
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--model-name", default="auto", choices=["auto", "original", "pruned"])
    parser.add_argument("--eval-output-root", default=None, help="Legacy/root override. If omitted, writes under --output-root.")
    parser.add_argument("--run-index", type=int, default=0)
    parser.add_argument("--out", default="dynamic_int8_trt_pytorch_eval.json")
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--require-gpu-nms", action="store_true")
    parser.add_argument("--profile-breakdown", action="store_true", help="Record NMS postprocess timing and PyTorch wrapper voxel/method timing breakdown.")
    return parser.parse_args()


def main():
    args = resolve_eval_outputs(parse_args())
    with out_paths.tee_stdout_stderr(args.log_file):
        return _main_impl(args)


def _main_impl(args):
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

    target_runner = DynamicEvalTrtRunner(args)
    fp16_runner = None
    if args.fp16_engine:
        fp16_args = argparse.Namespace(**vars(args))
        fp16_args.engine = args.fp16_engine
        fp16_runner = DynamicEvalTrtRunner(fp16_args)
    try:
        for _ in range(max(0, args.warmup)):
            arrays = extract_npz(batches[0])
            target_runner.run(arrays)
            if fp16_runner:
                fp16_runner.run(arrays)
            run_torch_wrapper(wrapper, arrays, device, 1)
        results, raw_rows = evaluate(target_runner, wrapper, dataset, batches, device, args, thresholds, fp16_runner=fp16_runner)
    finally:
        if fp16_runner:
            fp16_runner.close()
        target_runner.close()

    summary = {
        "config": str(config),
        "checkpoint": str(args.checkpoint),
        "engine": str(args.engine),
        "fp16_engine": str(args.fp16_engine) if args.fp16_engine else None,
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
        "results": results,
    }
    out_path, summary_path = write_outputs(summary, raw_rows, args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("[eval-int8] summary:", out_path)
    print("[eval-int8] output summary:", summary_path)
    print("[eval-int8] log:", Path(args.log_file).resolve())


if __name__ == "__main__":
    main()
