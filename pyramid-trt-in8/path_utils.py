#!/usr/bin/env python3
"""Shared output-path helpers for pyramid-trt-in8 scripts."""

import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent


def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def resolve_path(path, base=SCRIPT_DIR):
    if path is None:
        return None
    path = Path(path).expanduser()
    return path if path.is_absolute() else base / path


def safe_token(value):
    value = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(value))
    return re.sub(r"_+", "_", value).strip("_.-") or "run"


def explicit_flag(flag):
    return any(item == flag or item.startswith(flag + "=") for item in sys.argv[1:])


def git_commit(cwd=SCRIPT_DIR):
    try:
        return subprocess.check_output(
            ["git", "-C", str(cwd), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def infer_model_name(*values, default="original"):
    joined = " ".join(str(v) for v in values if v).lower()
    if "pruned" in joined or "rank" in joined or "cand" in joined or "bops" in joined:
        return "pruned"
    if "original" in joined or "bestval" in joined or "net_epoch" in joined:
        return "original"
    return default


def normalize_model_name(model_name, *hints):
    if not model_name or model_name == "auto":
        return infer_model_name(*hints)
    if model_name not in ("original", "pruned"):
        raise ValueError("--model-name must be original, pruned, or auto; got {}".format(model_name))
    return model_name


def infer_precision(*values, default="int8"):
    joined = " ".join(str(v) for v in values if v).lower()
    if "int8_qdq" in joined or "qdq" in joined:
        return "int8_qdq"
    if "int8" in joined:
        return "int8"
    if "fp32" in joined:
        return "fp32"
    if "fp16" in joined:
        return "fp16"
    return default


def default_run_name(model_name, precision, suffix=None, ts=None):
    parts = [safe_token(model_name), safe_token(precision)]
    if suffix:
        parts.append(safe_token(suffix))
    parts.append(ts or timestamp())
    return "_".join(parts)


def unique_dir(parent, run_name, overwrite=False):
    parent = Path(parent)
    run_name = safe_token(run_name)
    candidate = parent / run_name
    if overwrite or not candidate.exists():
        candidate.mkdir(parents=True, exist_ok=bool(overwrite))
        return candidate
    for idx in range(1, 1000):
        candidate = parent / "{}_{:03d}".format(run_name, idx)
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
    raise RuntimeError("Could not create unique run directory under {}".format(parent))


def make_run_dir(output_root, parts, run_name=None, default_name=None, overwrite=False):
    root = resolve_path(output_root)
    parent = root.joinpath(*[safe_token(part) for part in parts])
    return unique_dir(parent, run_name or default_name or default_run_name(parts[-2] if len(parts) > 1 else "run", parts[-1]), overwrite=overwrite)


def command_line():
    return " ".join(shlex.quote(item) for item in sys.argv)


def jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "__dict__"):
        return {k: jsonable(v) for k, v in vars(value).items()}
    return value


def run_config(args=None, output_files=None, extra=None):
    payload = {
        "timestamp": timestamp(),
        "command": command_line(),
        "cwd": str(Path.cwd()),
        "python_executable": sys.executable,
        "git_commit": git_commit(),
        "environment": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "TRT_ROOT": os.environ.get("TRT_ROOT"),
        },
    }
    if args is not None:
        payload["args"] = jsonable(args)
    if output_files is not None:
        payload["output_files"] = jsonable(output_files)
    if extra:
        payload.update(jsonable(extra))
    return payload


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=2, ensure_ascii=False))
    return path


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


class tee_stdout_stderr:
    def __init__(self, log_path=None):
        self.log_path = Path(log_path) if log_path else None
        self.file = None
        self.old_stdout = None
        self.old_stderr = None

    def __enter__(self):
        if not self.log_path:
            return None
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.log_path.open("a", buffering=1)
        self.old_stdout = sys.stdout
        self.old_stderr = sys.stderr
        sys.stdout = Tee(sys.stdout, self.file)
        sys.stderr = Tee(sys.stderr, self.file)
        return self.log_path

    def __exit__(self, exc_type, exc, tb):
        if self.file:
            sys.stdout = self.old_stdout
            sys.stderr = self.old_stderr
            self.file.close()
        return False
