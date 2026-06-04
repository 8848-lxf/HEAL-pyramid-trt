#!/usr/bin/env python3
"""Prepare real dynamic-agent calibration data for ModelOpt ONNX INT8 PTQ.

Example:
python prepare_int8_calib_data.py \
  --input-dir deploy_inputs_dynamic_val \
  --out calib_data_dynamic_agent_mixed.npz \
  --max-samples 256 \
  --require-num-agents 0 \
  --prefer-balanced
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from path_utils import (
    default_run_name,
    explicit_flag,
    make_run_dir,
    resolve_path,
    run_config,
    timestamp,
    write_json,
)

TRT_DIR = Path(__file__).resolve().parent
INPUT_NAMES = ("imgs", "rots", "trans", "intrins", "post_rots", "post_trans", "pairwise_t_matrix")


def infer_num_agents(arrays):
    if "imgs" not in arrays:
        raise KeyError("calibration npz is missing imgs")
    return int(np.asarray(arrays["imgs"]).shape[0])


def normalize_arrays(npz_path):
    with np.load(str(npz_path), allow_pickle=False) as data:
        arrays = {name: np.asarray(data[name], dtype=np.float32) for name in INPUT_NAMES if name in data.files}
    missing = [name for name in INPUT_NAMES if name not in arrays]
    if missing:
        raise KeyError("{} is missing input keys {}".format(npz_path, missing))
    n = infer_num_agents(arrays)
    if n not in (1, 2):
        raise ValueError("{} has unsupported num_agents={}".format(npz_path, n))
    pairwise = arrays["pairwise_t_matrix"]
    if pairwise.ndim != 5 or pairwise.shape[0] != 1:
        raise ValueError("{} pairwise_t_matrix must be [1,N,N,4,4], got {}".format(npz_path, pairwise.shape))
    if pairwise.shape[1] >= n and pairwise.shape[2] >= n:
        pairwise = pairwise[:, :n, :n, :, :]
    arrays["pairwise_t_matrix"] = pairwise.astype(np.float32, copy=False)
    validate_shapes(arrays, n, npz_path)
    return n, {key: np.ascontiguousarray(value.astype(np.float32, copy=False)) for key, value in arrays.items()}


def validate_shapes(arrays, n, label):
    expected = {
        "imgs": (n, 1, 3, 288, 512),
        "rots": (n, 1, 3, 3),
        "trans": (n, 1, 3),
        "intrins": (n, 1, 3, 3),
        "post_rots": (n, 1, 3, 3),
        "post_trans": (n, 1, 3),
        "pairwise_t_matrix": (1, n, n, 4, 4),
    }
    for name, shape in expected.items():
        if tuple(arrays[name].shape) != shape:
            raise ValueError("{} {} shape mismatch: got {}, expected {}".format(
                label, name, list(arrays[name].shape), list(shape)
            ))


def select_balanced(groups, max_samples, require_num_agents, prefer_balanced):
    if require_num_agents in (1, 2):
        selected = {1: [], 2: []}
        selected[require_num_agents] = groups[require_num_agents][:max_samples or None]
        return selected

    if not max_samples or max_samples <= 0:
        return {1: list(groups[1]), 2: list(groups[2])}

    if not prefer_balanced:
        merged = sorted(groups[1] + groups[2], key=lambda item: item["path"].name)[:max_samples]
        selected = {1: [], 2: []}
        for item in merged:
            selected[item["num_agents"]].append(item)
        return selected

    half = max_samples // 2
    selected = {1: groups[1][:half], 2: groups[2][:half]}
    remaining = max_samples - len(selected[1]) - len(selected[2])
    if remaining > 0:
        overflow = groups[1][len(selected[1]):] + groups[2][len(selected[2]):]
        overflow = sorted(overflow, key=lambda item: item["path"].name)
        for item in overflow[:remaining]:
            selected[item["num_agents"]].append(item)
    return selected


def stack_for_modelopt(items, num_agents):
    if not items:
        return None
    arrays_by_name = {name: [] for name in INPUT_NAMES}
    for item in items:
        arrays = item["arrays"]
        for name in INPUT_NAMES:
            arrays_by_name[name].append(arrays[name])
    stacked = {}
    for name, values in arrays_by_name.items():
        stacked[name] = np.ascontiguousarray(np.concatenate(values, axis=0).astype(np.float32, copy=False))
    per_step_shapes = {
        "imgs": [num_agents, 1, 3, 288, 512],
        "rots": [num_agents, 1, 3, 3],
        "trans": [num_agents, 1, 3],
        "intrins": [num_agents, 1, 3, 3],
        "post_rots": [num_agents, 1, 3, 3],
        "post_trans": [num_agents, 1, 3],
        "pairwise_t_matrix": [1, num_agents, num_agents, 4, 4],
    }
    return stacked, per_step_shapes


def write_pack(path, items, num_agents):
    packed = stack_for_modelopt(items, num_agents)
    if packed is None:
        return None
    arrays, per_step_shapes = packed
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return {
        "path": str(path),
        "num_agents": int(num_agents),
        "sample_count": int(len(items)),
        "array_shapes": {name: list(value.shape) for name, value in arrays.items()},
        "per_step_shapes": per_step_shapes,
        "modelopt_calibration_shapes": shapes_to_spec(per_step_shapes),
    }


def shapes_to_spec(shapes):
    return ",".join("{}:{}".format(name, "x".join(str(dim) for dim in shapes[name])) for name in INPUT_NAMES)


def sidecar_path(out_path, suffix):
    return out_path.with_name("{}_{}.npz".format(out_path.stem, suffix))


def prepare(args):
    input_dir = resolve_path(args.input_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError("input dir not found: {}".format(input_dir))
    legacy_out = explicit_flag("--out")
    run_dir = None
    if legacy_out:
        out_path = resolve_path(args.out)
        print("[calib][warning] --out is legacy flat output; consider --output-root outputs --run-name ...")
        if out_path.exists() and not args.overwrite:
            raise FileExistsError("output exists and --overwrite was not set: {}".format(out_path))
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        run_name = args.run_name or default_run_name("calib", args.calib_name, ts=timestamp())
        run_dir = make_run_dir(args.output_root, ("calib",), run_name=run_name, overwrite=bool(args.overwrite))
        out_path = run_dir / "calib_data_{}.npz".format(args.calib_name)
    paths = sorted(input_dir.glob("*.npz"))
    if not paths:
        raise FileNotFoundError("No .npz files found under {}".format(input_dir))

    require_num_agents = int(args.require_num_agents or 0)
    groups = {1: [], 2: []}
    skipped = []
    scanned = 0
    for path in paths:
        scanned += 1
        try:
            n, arrays = normalize_arrays(path)
        except Exception as exc:
            skipped.append({"path": str(path), "reason": repr(exc)})
            continue
        if require_num_agents and n != require_num_agents:
            continue
        groups[n].append({"path": path, "num_agents": n, "arrays": arrays})

    selected = select_balanced(groups, int(args.max_samples or 0), require_num_agents, bool(args.prefer_balanced))
    if not selected[1] and not selected[2]:
        raise RuntimeError("No calibration samples selected from {}".format(input_dir))

    # ModelOpt's npz reader expects one static per-step input shape. For the dynamic N engine we keep
    # true N=1 and N=2 packs, and use N=2 as the primary opt-shape calibration pack when available.
    primary_n = require_num_agents if require_num_agents in (1, 2) else (2 if selected[2] else 1)
    primary_items = selected[primary_n]
    generated = {}
    primary_info = write_pack(out_path, primary_items, primary_n)
    generated["primary"] = primary_info

    n1_path = sidecar_path(out_path, "n1")
    n2_path = sidecar_path(out_path, "n2")
    n1_info = write_pack(n1_path, selected[1], 1)
    n2_info = write_pack(n2_path, selected[2], 2)
    if n1_info:
        generated["n1"] = n1_info
    if n2_info:
        generated["n2"] = n2_info

    meta = {
        "input_dir": str(input_dir),
        "out": str(out_path),
        "scanned_npz": int(scanned),
        "skipped_count": int(len(skipped)),
        "require_num_agents": int(require_num_agents),
        "prefer_balanced": bool(args.prefer_balanced),
        "max_samples": int(args.max_samples or 0),
        "selected_count": int(len(selected[1]) + len(selected[2])),
        "n1_count": int(len(selected[1])),
        "n2_count": int(len(selected[2])),
        "primary_num_agents": int(primary_n),
        "generated_files": generated,
        "source_files": {
            "n1": [str(item["path"]) for item in selected[1]],
            "n2": [str(item["path"]) for item in selected[2]],
        },
        "skipped": skipped[:100],
        "note": (
            "ModelOpt ONNX PTQ calibrates one static shape per run. This script does not pad N=1 samples; "
            "it writes separate true-N packs and uses N=2 as the default opt-shape primary pack when available."
        ),
    }
    meta_path = out_path.with_name("{}_meta.json".format(out_path.stem))
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    calib_meta_path = out_path.parent / "calib_meta.json"
    calib_meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    output_files = {
        "primary": str(out_path.resolve()),
        "meta": str(meta_path.resolve()),
        "calib_meta": str(calib_meta_path.resolve()),
    }
    if n1_info:
        output_files["n1"] = str(n1_path.resolve())
    if n2_info:
        output_files["n2"] = str(n2_path.resolve())
    if run_dir is None:
        run_config_path = out_path.parent / "run_config.json"
    else:
        run_config_path = run_dir / "run_config.json"
    write_json(
        run_config_path,
        run_config(
            args,
            output_files=output_files,
            extra={
                "script": Path(__file__).name,
                "run_dir": str(run_dir.resolve()) if run_dir else None,
                "legacy_flat_output": bool(legacy_out),
            },
        ),
    )

    print("[calib] scanned npz:", scanned)
    print("[calib] selected N=1:", len(selected[1]))
    print("[calib] selected N=2:", len(selected[2]))
    print("[calib] primary pack:", out_path.resolve())
    print("[calib] primary N:", primary_n)
    print("[calib] meta:", meta_path.resolve())
    print("[calib] shared meta:", calib_meta_path.resolve())
    print("[calib] run config:", run_config_path.resolve())
    if require_num_agents == 0 and (not selected[1] or not selected[2]):
        print("[calib][warning] mixed calibration requested but only one agent-count group was available.")


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare ModelOpt-readable calibration npz files for dynamic-agent INT8.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out", default=None, help="Legacy explicit output npz path. If omitted, writes under --output-root.")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--calib-name", default="dynamic_agent_mixed")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-samples", type=int, default=256)
    parser.add_argument("--require-num-agents", type=int, default=0, help="0 selects both N=1 and N=2 when available.")
    parser.add_argument("--prefer-balanced", action="store_true")
    return parser.parse_args()


def main():
    prepare(parse_args())


if __name__ == "__main__":
    main()
