#!/usr/bin/env python3
"""Prepare true dynamic-agent HEAL/Pyramid TensorRT input npz files.

Example:
python prepare_dynamic_inputs.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --split val \
  --out-dir deploy_inputs_dynamic_val \
  --max-frames 128 \
  --require-num-agents 0
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


TRT_DIR = Path(__file__).resolve().parent
HEAL_ROOT = TRT_DIR.parents[1]
PYRAMID_DIR = HEAL_ROOT / "prune_model" / "pyramid"
for path in (HEAL_ROOT, PYRAMID_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from common import load_hypes, make_dataset_and_loader  # noqa: E402


DATA_PATH_KEYS = ("data_dir", "root_dir", "validate_dir", "test_dir")
INPUT_NAMES = ("imgs", "rots", "trans", "intrins", "post_rots", "post_trans", "pairwise_t_matrix")


def resolve_data_path(path_text, config_path, data_root_base):
    if path_text is None:
        return None
    path_text = str(path_text)
    if not path_text or Path(path_text).is_absolute():
        return path_text
    for base in (Path.cwd(), data_root_base, Path(config_path).resolve().parent):
        candidate = Path(base) / path_text
        if candidate.exists():
            return str(candidate.resolve())
    return str((Path(data_root_base) / path_text).resolve())


def normalize_hype_data_paths(hypes, config_path, data_root_base):
    data_root_base = Path(data_root_base).expanduser().resolve()
    for key in DATA_PATH_KEYS:
        if key in hypes:
            old_value = hypes[key]
            hypes[key] = resolve_data_path(old_value, config_path, data_root_base)
            if str(old_value) != str(hypes[key]):
                print("[data] resolved {}: {} -> {}".format(key, old_value, hypes[key]))


def tensor_to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def record_len_list(batch):
    ego = batch.get("ego", batch)
    record_len = ego.get("record_len")
    if torch.is_tensor(record_len):
        return [int(v) for v in record_len.detach().cpu().reshape(-1).tolist()]
    if record_len is not None:
        return [int(v) for v in record_len]
    return None


def total_agents(batch):
    values = record_len_list(batch)
    if values is not None:
        return int(sum(values))
    ego = batch.get("ego", batch)
    cam = first_camera_inputs(ego)
    return int(cam["imgs"].shape[0])


def first_camera_inputs(ego):
    for key, value in ego.items():
        if key.startswith("inputs_") and isinstance(value, dict) and "imgs" in value:
            return value
    raise KeyError("Could not find inputs_* camera tensors in ego batch.")


def maybe_matrix_from_inverse(cam, key, inverse_key):
    if key in cam:
        return tensor_to_numpy(cam[key]).astype(np.float32)
    if inverse_key not in cam:
        raise KeyError("camera input is missing '{}' and '{}'".format(key, inverse_key))
    inv = tensor_to_numpy(cam[inverse_key]).astype(np.float32)
    return np.linalg.inv(inv.reshape(-1, inv.shape[-2], inv.shape[-1])).reshape(inv.shape).astype(np.float32)


def extract_npz(batch):
    ego = batch["ego"]
    cam = first_camera_inputs(ego)
    n = total_agents(batch)
    pairwise = tensor_to_numpy(ego["pairwise_t_matrix"]).astype(np.float32)
    if pairwise.ndim == 5 and pairwise.shape[0] == 1 and pairwise.shape[1] >= n and pairwise.shape[2] >= n:
        pairwise = pairwise[:, :n, :n, :, :]
    arrays = {
        "imgs": tensor_to_numpy(cam["imgs"]).astype(np.float32),
        "rots": tensor_to_numpy(cam["rots"]).astype(np.float32),
        "trans": tensor_to_numpy(cam["trans"]).astype(np.float32),
        "intrins": maybe_matrix_from_inverse(cam, "intrins", "intrins_inv"),
        "post_rots": maybe_matrix_from_inverse(cam, "post_rots", "post_rots_inv"),
        "post_trans": tensor_to_numpy(cam["post_trans"]).astype(np.float32),
        "pairwise_t_matrix": pairwise,
    }
    return {key: np.ascontiguousarray(value.astype(np.float32, copy=False)) for key, value in arrays.items()}


def validate_shapes(arrays, image_h, image_w):
    n = int(arrays["imgs"].shape[0])
    expected = {
        "imgs": (n, 1, 3, int(image_h), int(image_w)),
        "rots": (n, 1, 3, 3),
        "trans": (n, 1, 3),
        "intrins": (n, 1, 3, 3),
        "post_rots": (n, 1, 3, 3),
        "post_trans": (n, 1, 3),
        "pairwise_t_matrix": (1, n, n, 4, 4),
    }
    for key, shape in expected.items():
        if tuple(arrays[key].shape) != shape:
            return False, "{} shape mismatch: got {}, expected {}".format(key, list(arrays[key].shape), list(shape))
    if n not in (1, 2):
        return False, "num_agents must be 1 or 2, got {}".format(n)
    return True, ""


def frame_meta(batch, source_index, frame_id, npz_path):
    ego = batch.get("ego", {})
    meta = {
        "frame_id": int(frame_id),
        "source_index": int(source_index),
        "record_len": record_len_list(batch),
        "num_agents": total_agents(batch),
        "npz_path": str(npz_path),
    }
    for key in ("scenario", "cav_id", "timestamp", "sample_idx"):
        value = ego.get(key)
        if value is not None:
            try:
                meta[key] = tensor_to_numpy(value).tolist()
            except Exception:
                meta[key] = str(value)
    return meta


def shape_profile():
    return {
        "imgs": {"min": [1, 1, 3, 288, 512], "opt": [2, 1, 3, 288, 512], "max": [2, 1, 3, 288, 512]},
        "rots": {"min": [1, 1, 3, 3], "opt": [2, 1, 3, 3], "max": [2, 1, 3, 3]},
        "trans": {"min": [1, 1, 3], "opt": [2, 1, 3], "max": [2, 1, 3]},
        "intrins": {"min": [1, 1, 3, 3], "opt": [2, 1, 3, 3], "max": [2, 1, 3, 3]},
        "post_rots": {"min": [1, 1, 3, 3], "opt": [2, 1, 3, 3], "max": [2, 1, 3, 3]},
        "post_trans": {"min": [1, 1, 3], "opt": [2, 1, 3], "max": [2, 1, 3]},
        "pairwise_t_matrix": {"min": [1, 1, 1, 4, 4], "opt": [1, 2, 2, 4, 4], "max": [1, 2, 2, 4, 4]},
    }


def prepare(args):
    config = Path(args.config).expanduser().resolve()
    hypes = load_hypes(config)
    normalize_hype_data_paths(hypes, config, args.data_root_base)
    _, _, loader = make_dataset_and_loader(
        hypes,
        split=args.split,
        batch_size=1,
        num_workers=args.num_workers,
        max_frames=args.scan_frames,
        shuffle=False,
    )
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = TRT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    max_frames = int(args.max_frames or 0)
    require_num_agents = int(args.require_num_agents or 0)
    scanned = skipped_agent_filter = skipped_shape = exported = 0
    agent_counts = {}
    meta = []
    skipped_meta = []

    for source_index, batch in enumerate(loader):
        scanned += 1
        n = total_agents(batch)
        agent_counts[n] = agent_counts.get(n, 0) + 1
        if n not in (1, 2):
            skipped_agent_filter += 1
            skipped_meta.append({"source_index": source_index, "num_agents": n, "reason": "num_agents_not_in_1_or_2"})
            continue
        if require_num_agents and n != require_num_agents:
            skipped_agent_filter += 1
            skipped_meta.append({
                "source_index": source_index,
                "num_agents": n,
                "reason": "require_num_agents_{}".format(require_num_agents),
            })
            continue
        arrays = extract_npz(batch)
        ok, reason = validate_shapes(arrays, args.image_h, args.image_w)
        if not ok:
            skipped_shape += 1
            print("[prepare][skip] source_index={} reason={}".format(source_index, reason))
            skipped_meta.append({"source_index": source_index, "num_agents": n, "reason": reason})
            continue
        npz_path = out_dir / "frame_{:06d}.npz".format(exported)
        np.savez_compressed(npz_path, **arrays)
        meta.append(frame_meta(batch, source_index, exported, npz_path))
        exported += 1
        if max_frames > 0 and exported >= max_frames:
            break

    if max_frames > 0 and exported < max_frames:
        print("[prepare][warning] requested {} frames, exported only {}.".format(max_frames, exported))

    profile_path = Path(args.shape_profile)
    if not profile_path.is_absolute():
        profile_path = TRT_DIR / profile_path
    profile = shape_profile()
    profile_path.write_text(json.dumps(profile, indent=2, ensure_ascii=False))
    meta_path = out_dir.with_name(out_dir.name + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    skipped_path = out_dir.with_name(out_dir.name + "_skipped.json")
    skipped_path.write_text(json.dumps(skipped_meta, indent=2, ensure_ascii=False))

    print("[prepare] scanned frames:", scanned)
    print("[prepare] skipped agent-filter frames:", skipped_agent_filter)
    print("[prepare] skipped shape-mismatch frames:", skipped_shape)
    print("[prepare] exported dynamic-agent frames:", exported)
    print("[prepare] agent counts:", agent_counts)
    print("[prepare] output dir:", out_dir)
    print("[prepare] shape profile path:", profile_path)
    print("[prepare] meta path:", meta_path)
    print("[prepare] skipped path:", skipped_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Export dynamic-agent HEAL/Pyramid deployment inputs.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--out-dir", default="deploy_inputs_dynamic_val")
    parser.add_argument("--shape-profile", default="shape_profile_dynamic_agent.json")
    parser.add_argument("--max-frames", type=int, default=128)
    parser.add_argument("--scan-frames", type=int, default=0, help="0 scans the full split.")
    parser.add_argument("--require-num-agents", type=int, default=0, help="0 keeps both 1-agent and 2-agent samples.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-h", type=int, default=288)
    parser.add_argument("--image-w", type=int, default=512)
    parser.add_argument("--data-root-base", default=str(HEAL_ROOT))
    return parser.parse_args()


def main():
    prepare(parse_args())


if __name__ == "__main__":
    main()
