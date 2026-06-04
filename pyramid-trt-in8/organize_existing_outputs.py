#!/usr/bin/env python3
"""Archive legacy output files from the pyramid-trt-in8 root directory."""

import argparse
import fnmatch
import json
import shutil
from pathlib import Path

from path_utils import SCRIPT_DIR, timestamp, write_json


ARCHIVE_PATTERNS = (
    "*.onnx",
    "*.engine",
    "*_meta.json",
    "*inspect*.json",
    "*quantization_meta.json",
    "benchmark_*.json",
    "build_dynamic_int8.log",
    "calib_data_*.npz",
    "calib_meta.json",
)
EXCLUDE_NAMES = {
    "README.md",
    "README_int8_dynamic_agent.md",
    "README_outputs.md",
}
EXCLUDE_DIRS = {
    "plugins",
    "deploy_inputs_dynamic_val",
    "__pycache__",
    "outputs",
}
SCRIPT_SUFFIXES = (".py", ".sh")


def should_archive(path):
    if path.is_dir():
        return False
    if path.name in EXCLUDE_NAMES:
        return False
    if path.suffix in SCRIPT_SUFFIXES:
        return False
    return any(fnmatch.fnmatch(path.name, pattern) for pattern in ARCHIVE_PATTERNS)


def unique_destination(dst):
    if not dst.exists():
        return dst
    stem = dst.stem
    suffix = dst.suffix
    for idx in range(1, 1000):
        candidate = dst.with_name("{}_{:03d}{}".format(stem, idx, suffix))
        if not candidate.exists():
            return candidate
    raise RuntimeError("Could not create unique destination for {}".format(dst))


def collect_files():
    files = []
    for path in sorted(SCRIPT_DIR.iterdir()):
        if path.name in EXCLUDE_DIRS:
            continue
        if should_archive(path):
            files.append(path)
    return files


def main():
    parser = argparse.ArgumentParser(description="Archive legacy root output files into outputs/archive.")
    parser.add_argument("--dry-run", action="store_true", help="Preview files. This is the default unless --apply is set.")
    parser.add_argument("--apply", action="store_true", help="Actually move files.")
    parser.add_argument("--output-root", default="outputs")
    args = parser.parse_args()

    files = collect_files()
    archive_root = Path(args.output_root)
    if not archive_root.is_absolute():
        archive_root = SCRIPT_DIR / archive_root
    archive_dir = archive_root / "archive" / "legacy_root_files_{}".format(timestamp())
    manifest = {
        "dry_run": not bool(args.apply),
        "archive_dir": str(archive_dir),
        "files": [],
    }
    for src in files:
        dst = unique_destination(archive_dir / src.name)
        manifest["files"].append({"src": str(src), "dst": str(dst)})

    if args.apply:
        archive_dir.mkdir(parents=True, exist_ok=True)
        moved = []
        for item in manifest["files"]:
            src = Path(item["src"])
            dst = Path(item["dst"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            moved.append(item)
        manifest["moved_count"] = len(moved)
        write_json(archive_dir / "manifest.json", manifest)
        print("[archive] moved files:", len(moved))
        print("[archive] manifest:", (archive_dir / "manifest.json").resolve())
    else:
        print("[archive] dry run, files that would be moved:", len(files))
        for item in manifest["files"]:
            print("  {} -> {}".format(item["src"], item["dst"]))
        print("[archive] run with --apply to move files.")


if __name__ == "__main__":
    main()
