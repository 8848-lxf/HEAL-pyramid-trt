#!/usr/bin/env python3
"""Inspect a dynamic-agent INT8 Q/DQ ONNX graph."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


ALLOWED_PLUGIN_OPS = {
    "Inverse3x3TRT",
    "SE3InverseTRT",
    "BEVPoolDynamicTRT",
    "BEVWarpDynamicTRT",
}
FORBIDDEN_OP_TYPES = {
    "TopK",
    "AffineGrid",
    "GridSample",
    "affine_grid_generator",
    "SequenceEmpty",
    "SequenceInsert",
    "SequenceAt",
    "SequenceConstruct",
    "Loop",
}


def dim_to_python(dim):
    if dim.dim_param:
        return dim.dim_param
    if dim.dim_value:
        return int(dim.dim_value)
    return None


def attr_to_python(attr):
    import onnx

    value = onnx.helper.get_attribute_value(attr)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (list, tuple)):
        return [v.decode("utf-8", errors="replace") if isinstance(v, bytes) else v for v in value]
    return value


def graph_shapes(model):
    shapes = {}
    for value in list(model.graph.input) + list(model.graph.output):
        tensor_type = value.type.tensor_type
        if tensor_type.HasField("shape"):
            shapes[value.name] = [dim_to_python(dim) for dim in tensor_type.shape.dim]
    return shapes


def check_dynamic_shapes(shapes):
    errors = []
    for name in ("imgs", "rots", "trans", "intrins", "post_rots", "post_trans"):
        shape = shapes.get(name)
        if not shape:
            errors.append("missing input {}".format(name))
        elif shape[0] != "num_agents":
            errors.append("{} first dim is not dynamic num_agents: {}".format(name, shape))
    pairwise = shapes.get("pairwise_t_matrix")
    if not pairwise:
        errors.append("missing input pairwise_t_matrix")
    elif pairwise[:5] != [1, "num_agents", "num_agents", 4, 4]:
        errors.append("pairwise_t_matrix expected [1,num_agents,num_agents,4,4], got {}".format(pairwise))
    for name in ("occ_single_0", "occ_single_1", "occ_single_2"):
        shape = shapes.get(name)
        if not shape:
            errors.append("missing output {}".format(name))
        elif shape[0] != "num_agents":
            errors.append("{} first dim is not dynamic num_agents: {}".format(name, shape))
    return errors


def is_forbidden(node):
    domain = node.domain or ""
    op_type = node.op_type
    lowered = "{}::{}".format(domain, op_type).lower()
    if op_type in FORBIDDEN_OP_TYPES:
        return True, "forbidden op_type"
    if "grid" in lowered and ("sample" in lowered or "affine" in lowered):
        return True, "forbidden grid warp op"
    if "linalg" in lowered or ("inverse" in lowered and op_type not in ALLOWED_PLUGIN_OPS):
        return True, "forbidden inverse/linalg op"
    if domain.startswith("org.pytorch") or domain.startswith("aten") or op_type.startswith("aten::"):
        return True, "forbidden PyTorch/ATen op"
    return False, ""


def inspect_onnx(path, run_checker=False, require_qdq=True):
    import copy
    import onnx

    model = onnx.load(str(path))
    checker_error = None
    checker_note = None
    if run_checker:
        try:
            onnx.checker.check_model(model)
        except Exception as exc:
            direct_error = repr(exc)
            relaxed = copy.deepcopy(model)
            custom_domain = "com.heal.dynamic"
            changed = False
            for node in relaxed.graph.node:
                if node.op_type in ALLOWED_PLUGIN_OPS and not node.domain:
                    node.domain = custom_domain
                    changed = True
            if changed and not any(op.domain == custom_domain for op in relaxed.opset_import):
                relaxed.opset_import.append(onnx.helper.make_opsetid(custom_domain, 1))
            try:
                onnx.checker.check_model(relaxed)
                checker_note = "Direct checker rejected default-domain plugin nodes; relaxed custom-domain checker passed. Direct error: {}".format(direct_error)
            except Exception as relaxed_exc:
                checker_error = "direct={} relaxed={}".format(direct_error, repr(relaxed_exc))

    ops = Counter()
    domains = defaultdict(Counter)
    custom_nodes = []
    forbidden = []
    plugin_counts = Counter()
    for node in model.graph.node:
        domain = node.domain or ""
        display_domain = domain or "ai.onnx"
        key = "{}::{}".format(display_domain, node.op_type)
        ops[key] += 1
        domains[display_domain][node.op_type] += 1
        if node.op_type in ALLOWED_PLUGIN_OPS:
            plugin_counts[node.op_type] += 1
            custom_nodes.append({
                "name": node.name,
                "domain": domain,
                "op_type": node.op_type,
                "attrs": {attr.name: attr_to_python(attr) for attr in node.attribute},
            })
        elif domain and domain != "ai.onnx":
            forbidden.append({"node": {"name": node.name, "domain": domain, "op_type": node.op_type}, "reason": "unexpected custom domain"})
        bad, reason = is_forbidden(node)
        if bad:
            forbidden.append({"node": {"name": node.name, "domain": domain, "op_type": node.op_type}, "reason": reason})

    q_count = domains["ai.onnx"].get("QuantizeLinear", 0)
    dq_count = domains["ai.onnx"].get("DequantizeLinear", 0)
    if require_qdq and dq_count == 0:
        forbidden.append({"node": None, "reason": "quantized ONNX has no DequantizeLinear nodes"})
    if require_qdq and q_count == 0:
        forbidden.append({"node": None, "reason": "quantized ONNX has no QuantizeLinear nodes; this can happen with --dq-only, but is not a full Q/DQ graph"})
    missing_plugins = sorted(op for op in ALLOWED_PLUGIN_OPS if plugin_counts[op] == 0)
    for op in missing_plugins:
        forbidden.append({"node": None, "reason": "expected plugin op is missing: {}".format(op)})

    shapes = graph_shapes(model)
    dynamic_errors = check_dynamic_shapes(shapes)
    for error in dynamic_errors:
        forbidden.append({"node": None, "reason": error})

    summary = {
        "onnx": str(path),
        "checker_error": checker_error,
        "checker_note": checker_note,
        "num_nodes": len(model.graph.node),
        "op_counts": dict(sorted(ops.items())),
        "domains": {key: dict(value) for key, value in domains.items()},
        "quantize_linear_count": int(q_count),
        "dequantize_linear_count": int(dq_count),
        "plugin_counts": dict(plugin_counts),
        "custom_nodes": custom_nodes,
        "shapes": shapes,
        "dynamic_shape_errors": dynamic_errors,
        "forbidden": forbidden,
        "passed": not forbidden and checker_error is None,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Inspect dynamic-agent INT8 Q/DQ ONNX.")
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--out", default="inspect_quantized_onnx_summary.json")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--fail-on-forbidden", action="store_true")
    parser.add_argument("--allow-dq-only", action="store_true", help="Do not fail when QuantizeLinear count is zero.")
    args = parser.parse_args()

    summary = inspect_onnx(Path(args.onnx), run_checker=args.check, require_qdq=not args.allow_dq_only)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path(args.onnx).resolve().parent / out_path
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print("[inspect-int8] ONNX:", summary["onnx"])
    print("[inspect-int8] nodes:", summary["num_nodes"])
    print("[inspect-int8] checker_error:", summary["checker_error"])
    if summary["checker_note"]:
        print("[inspect-int8] checker_note:", summary["checker_note"])
    print("[inspect-int8] QuantizeLinear:", summary["quantize_linear_count"])
    print("[inspect-int8] DequantizeLinear:", summary["dequantize_linear_count"])
    print("[inspect-int8] plugin_counts:", summary["plugin_counts"])
    print("[inspect-int8] dynamic imgs:", summary["shapes"].get("imgs"))
    print("[inspect-int8] dynamic pairwise:", summary["shapes"].get("pairwise_t_matrix"))
    print("[inspect-int8] forbidden:", len(summary["forbidden"]))
    print("[inspect-int8] passed:", summary["passed"])
    print("[inspect-int8] summary:", out_path)
    if args.fail_on_forbidden and summary["forbidden"]:
        raise SystemExit(2)
    if args.fail_on_forbidden and args.check and summary["checker_error"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
