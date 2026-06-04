#!/usr/bin/env python3
"""Utilities for deciding whether dynamic INT8 plugins are worth implementing."""

import json
import re
import statistics
from pathlib import Path


PLUGIN_NAMES = ("BEVPoolDynamicTRT", "BEVWarpDynamicTRT", "Inverse3x3TRT", "SE3InverseTRT")
QDQ_KEYS = ("QuantizeLinear", "DequantizeLinear", "Quantize", "Dequantize", "QDQ")
REFORMAT_KEYS = ("Reformatting CopyNode", "Reformat")
CAST_KEYS = ("Cast",)
CONV_KEYS = ("ConvTranspose", "Deconvolution", "Convolution", "Conv")
COMMON_KEYS = ("Add", "Mul", "Resize", "BatchNormalization", "BatchNorm", "BN")
INT8_KEYS = ("Int8", "INT8", "kINT8")
FP16_KEYS = ("Fp16", "FP16", "Half", "kHALF")
FP32_KEYS = ("Fp32", "FP32", "Float", "kFLOAT", "TF32")


def safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def contains_any(text, needles):
    lowered = str(text).lower()
    return any(str(needle).lower() in lowered for needle in needles)


def first_present(mapping, keys):
    lowered = {str(k).lower(): v for k, v in mapping.items()}
    for key in keys:
        if key in mapping:
            return mapping[key]
        lk = key.lower()
        if lk in lowered:
            return lowered[lk]
    return None


def layer_time_ms(layer):
    if not isinstance(layer, dict):
        return 0.0
    value = first_present(
        layer,
        (
            "timeMs",
            "time_ms",
            "averageMs",
            "averageMsPerLayer",
            "latencyMs",
            "medianMs",
            "ms",
        ),
    )
    return safe_float(value, 0.0)


def layer_name(layer):
    if isinstance(layer, dict):
        for key in ("name", "layerName", "layer", "op", "opName", "nodeName"):
            if key in layer:
                return str(layer[key])
        return json.dumps(layer, ensure_ascii=False, sort_keys=True)[:500]
    return str(layer)


def extract_profile_layers_from_json(profile_json):
    if not profile_json or not Path(profile_json).is_file():
        return []
    try:
        data = json.loads(Path(profile_json).read_text(errors="replace"))
    except Exception:
        return []
    candidates = []
    if isinstance(data, list):
        candidates = data
    elif isinstance(data, dict):
        for key in ("layers", "profile", "profiles", "layerProfile", "LayerProfile"):
            value = data.get(key)
            if isinstance(value, list):
                candidates = value
                break
        if not candidates:
            for value in data.values():
                if isinstance(value, list) and value and isinstance(value[0], dict):
                    candidates = value
                    break
    layers = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        name = layer_name(item)
        time_ms = layer_time_ms(item)
        if name or time_ms:
            layers.append({"name": name, "time_ms": time_ms, "raw": item})
    return layers


def parse_time_from_log_line(line):
    match = re.search(r"(?P<value>[0-9]+(?:\.[0-9]+)?)\s*(?P<unit>ms|us)\b", line, re.IGNORECASE)
    if not match:
        return 0.0
    value = float(match.group("value"))
    return value / 1000.0 if match.group("unit").lower() == "us" else value


def extract_profile_layers_from_log(log_path):
    if not log_path or not Path(log_path).is_file():
        return []
    layers = []
    for line in Path(log_path).read_text(errors="replace").splitlines():
        lowered = line.lower()
        if not any(key in lowered for key in ("ms", "us", "layer", "profile", "reformat", "quantize", "bev")):
            continue
        time_ms = parse_time_from_log_line(line)
        if time_ms <= 0:
            continue
        layers.append({"name": line.strip(), "time_ms": time_ms, "raw": {"line": line.strip()}})
    return layers


def classify_layer(name):
    if contains_any(name, PLUGIN_NAMES):
        return "plugin"
    if contains_any(name, QDQ_KEYS):
        return "qdq"
    if contains_any(name, REFORMAT_KEYS):
        return "reformat"
    if contains_any(name, CAST_KEYS):
        return "cast"
    if contains_any(name, CONV_KEYS):
        return "conv"
    if contains_any(name, COMMON_KEYS):
        return "common"
    if contains_any(name, INT8_KEYS):
        return "int8"
    if contains_any(name, FP16_KEYS):
        return "fp16"
    if contains_any(name, FP32_KEYS):
        return "fp32"
    return "other"


def summarize_profile(profile_json=None, log_path=None, boundary_window=4, top_k=20):
    layers = extract_profile_layers_from_json(profile_json)
    source = "json"
    if not layers:
        layers = extract_profile_layers_from_log(log_path)
        source = "log"
    total = sum(layer["time_ms"] for layer in layers)
    totals = {
        "plugin": 0.0,
        "qdq": 0.0,
        "reformat": 0.0,
        "cast": 0.0,
        "conv": 0.0,
        "common": 0.0,
        "int8": 0.0,
        "fp16": 0.0,
        "fp32": 0.0,
        "other": 0.0,
    }
    plugin_breakdown = {name: 0.0 for name in PLUGIN_NAMES}
    classified = []
    plugin_indices = []
    for idx, layer in enumerate(layers):
        name = layer["name"]
        time_ms = layer["time_ms"]
        category = classify_layer(name)
        totals[category] = totals.get(category, 0.0) + time_ms
        for plugin in PLUGIN_NAMES:
            if plugin.lower() in name.lower():
                plugin_breakdown[plugin] += time_ms
                plugin_indices.append(idx)
                break
        classified.append({**layer, "category": category})

    boundary_indices = set()
    for idx in plugin_indices:
        start = max(0, idx - int(boundary_window))
        end = min(len(classified), idx + int(boundary_window) + 1)
        for j in range(start, end):
            if j == idx:
                continue
            if classified[j]["category"] in {"qdq", "reformat", "cast"}:
                boundary_indices.add(j)
    boundary_time = sum(classified[j]["time_ms"] for j in boundary_indices)
    qdq_reformat_cast = totals["qdq"] + totals["reformat"] + totals["cast"]
    top_layers = sorted(classified, key=lambda row: row["time_ms"], reverse=True)[:top_k]

    def pct(value):
        return 100.0 * value / total if total > 0 else 0.0

    return {
        "source": source,
        "layer_count": len(layers),
        "total_layer_time_ms": total,
        "plugin_time_ms": totals["plugin"],
        "plugin_pct": pct(totals["plugin"]),
        "plugin_breakdown": plugin_breakdown,
        "qdq_time_ms": totals["qdq"],
        "qdq_pct": pct(totals["qdq"]),
        "reformat_time_ms": totals["reformat"],
        "reformat_pct": pct(totals["reformat"]),
        "cast_time_ms": totals["cast"],
        "cast_pct": pct(totals["cast"]),
        "qdq_reformat_cast_time_ms": qdq_reformat_cast,
        "qdq_reformat_cast_pct": pct(qdq_reformat_cast),
        "plugin_boundary_time_ms": boundary_time,
        "plugin_boundary_pct": pct(boundary_time),
        "conv_time_ms": totals["conv"],
        "conv_pct": pct(totals["conv"]),
        "common_time_ms": totals["common"],
        "common_pct": pct(totals["common"]),
        "int8_time_ms": totals["int8"],
        "int8_pct": pct(totals["int8"]),
        "fp16_time_ms": totals["fp16"],
        "fp16_pct": pct(totals["fp16"]),
        "fp32_time_ms": totals["fp32"],
        "fp32_pct": pct(totals["fp32"]),
        "other_time_ms": totals["other"],
        "other_pct": pct(totals["other"]),
        "top_layers": [
            {"name": row["name"], "time_ms": row["time_ms"], "category": row["category"]}
            for row in top_layers
        ],
    }


def nested_get(mapping, path, default=None):
    cur = mapping
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def metric_mean(summary, metric):
    return nested_get(summary, ("timings", metric, "mean_ms"), 0.0)


def benchmark_speedup(fp16_summary, int8_summary):
    fp16 = metric_mean(fp16_summary, "engine_infer")
    int8 = metric_mean(int8_summary, "engine_infer")
    return fp16 / int8 if fp16 > 0 and int8 > 0 else 0.0


def load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default


def collect_eval_metrics(eval_dir):
    eval_dir = Path(eval_dir)
    summary = load_json(eval_dir / "summary.json", {})
    raw = load_json(eval_dir / "raw_output_compare.json", {})
    results = {}
    for result in summary.get("results", []):
        results[result.get("name", "unknown")] = result
    return {"summary": summary, "raw": raw, "results": results}


def _find_result(results, needle):
    for name, result in results.items():
        if needle in name.lower():
            return result
    return None


def ap50(result):
    return nested_get(result or {}, ("AP", "AP@0.50"), None)


def raw_mean_abs(raw_payload, pair_hint="int8"):
    candidates = []
    summary = raw_payload.get("summary", {}) if isinstance(raw_payload, dict) else {}
    for pair_name, by_output in summary.items():
        if pair_hint and pair_hint not in pair_name.lower():
            continue
        for name in ("cls_preds", "reg_preds", "dir_preds"):
            value = nested_get(by_output, (name, "mean_abs_diff_mean"), None)
            if value is not None:
                candidates.append(float(value))
    if not candidates:
        return None
    return statistics.mean(candidates)


def decide(summary):
    bench = summary.get("benchmark", {})
    profiles = summary.get("profile", {})
    eval_payload = summary.get("eval", {})
    decision = {
        "should_implement_int8_plugin": "maybe",
        "confidence": "low",
        "primary_bottleneck": "unknown",
        "reason": "Insufficient benchmark/profile/eval evidence.",
        "next_action": "Collect benchmark, profile, and short eval data first.",
    }

    eval_results = eval_payload.get("results", {})
    int8_result = _find_result(eval_results, "int8")
    fp16_result = _find_result(eval_results, "fp16")
    int8_ap50 = ap50(int8_result)
    fp16_ap50 = ap50(fp16_result)
    raw_diff = raw_mean_abs(eval_payload.get("raw", {}), pair_hint="int8")
    if int8_ap50 is not None and fp16_ap50 is not None:
        abs_drop = float(fp16_ap50) - float(int8_ap50)
        rel_drop = abs_drop / max(abs(float(fp16_ap50)), 1.0e-9)
        if abs_drop > 0.10 or rel_drop > 0.20 or (raw_diff is not None and raw_diff > 0.05):
            decision.update({
                "should_implement_int8_plugin": False,
                "confidence": "high",
                "primary_bottleneck": "quantization_accuracy",
                "reason": "INT8 accuracy/raw-output deviation is already large; plugin INT8 kernels are unlikely to fix quantization sensitivity.",
                "next_action": "First try sensitive-layer exclusion, FP16 heads, and FP16 around fusion/plugin boundaries before implementing INT8 plugins.",
            })
            return decision

    # Prefer INT8 N=2 profile for plugin-boundary diagnosis, then mixed/N=1.
    profile_candidates = [
        profiles.get("int8_n2_summary"),
        profiles.get("int8_n1_summary"),
        profiles.get("int8_mixed_summary"),
    ]
    prof = next((item for item in profile_candidates if item), {})
    plugin_boundary_pct = float(prof.get("plugin_boundary_pct", 0.0) or 0.0)
    plugin_pct = float(prof.get("plugin_pct", 0.0) or 0.0)

    close_accuracy = False
    if int8_ap50 is not None and fp16_ap50 is not None:
        close_accuracy = (float(fp16_ap50) - float(int8_ap50)) <= 0.02

    if close_accuracy and plugin_boundary_pct > 10.0:
        decision.update({
            "should_implement_int8_plugin": True,
            "confidence": "medium",
            "primary_bottleneck": "plugin_boundary_reformat",
            "reason": "INT8 accuracy is close to FP16 and plugin-boundary Q/DQ/Reformat overhead is significant.",
            "next_action": "Implement scale-aware INT8 BEVPool/BEVWarp plugin support, starting with the larger plugin-boundary contributor.",
        })
        return decision

    if close_accuracy and plugin_boundary_pct <= 10.0 and plugin_pct <= 10.0:
        wall = nested_get(bench, ("int8_mixed", "timings", "wall_total_no_dataloader", "mean_ms"), 0.0)
        engine = nested_get(bench, ("int8_mixed", "timings", "engine_infer", "mean_ms"), 0.0)
        if engine > 0 and wall / engine > 3.0:
            bottleneck = "host_overhead"
            action = "Optimize Python/H2D/D2H/postprocess pipeline before attributing runtime to plugins."
        else:
            bottleneck = "conv_or_backbone"
            action = "INT8 plugin expected benefit is small; prioritize tactics, quantization policy, or backbone/head layer choices."
        decision.update({
            "should_implement_int8_plugin": False,
            "confidence": "medium",
            "primary_bottleneck": bottleneck,
            "reason": "Plugin and plugin-boundary percentages are not dominant.",
            "next_action": action,
        })
        return decision

    if plugin_pct > 20.0 and plugin_boundary_pct < 10.0:
        decision.update({
            "should_implement_int8_plugin": "maybe",
            "confidence": "medium",
            "primary_bottleneck": "plugin_kernel",
            "reason": "Plugin kernel time is high but boundary conversion overhead is low.",
            "next_action": "Profile and optimize plugin CUDA kernels/memory access first; INT8 plugin support may not be the highest-return change.",
        })
        return decision

    wall = nested_get(bench, ("int8_mixed", "timings", "wall_total_no_dataloader", "mean_ms"), 0.0)
    engine = nested_get(bench, ("int8_mixed", "timings", "engine_infer", "mean_ms"), 0.0)
    if engine > 0 and wall / engine > 3.0:
        decision.update({
            "should_implement_int8_plugin": False,
            "confidence": "medium",
            "primary_bottleneck": "host_overhead",
            "reason": "wall_total_no_dataloader is much larger than engine_infer.",
            "next_action": "Optimize host pipeline, copies, output handling, and postprocess before plugin INT8 work.",
        })
        return decision

    return decision
