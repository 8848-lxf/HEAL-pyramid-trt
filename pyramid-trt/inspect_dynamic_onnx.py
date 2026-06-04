#!/usr/bin/env python3
"""Inspect dynamic-agent HEAL/Pyramid plugin ONNX graphs."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


ALLOWED_CUSTOM_OPS = {
    ("", "Inverse3x3TRT"),
    ("", "SE3InverseTRT"),
    ("", "BEVPoolDynamicTRT"),
    ("", "BEVWarpDynamicTRT"),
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


def attr_to_python(attr):
    import onnx

    value = onnx.helper.get_attribute_value(attr)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (list, tuple)):
        return [v.decode("utf-8", errors="replace") if isinstance(v, bytes) else v for v in value]
    return value


def dim_to_python(dim):
    if dim.dim_param:
        return dim.dim_param
    if dim.dim_value:
        return int(dim.dim_value)
    return None


def value_info_shapes(model):
    items = {}
    for value in list(model.graph.input) + list(model.graph.output):
        tensor_type = value.type.tensor_type
        if not tensor_type.HasField("shape"):
            continue
        items[value.name] = [dim_to_python(dim) for dim in tensor_type.shape.dim]
    return items


def is_forbidden(node):
    domain = node.domain or ""
    op_type = node.op_type
    if (domain, op_type) in ALLOWED_CUSTOM_OPS:
        return False, ""
    lowered = "{}::{}".format(domain, op_type).lower()
    if op_type in FORBIDDEN_OP_TYPES:
        return True, "forbidden op_type"
    if "grid" in lowered and ("sample" in lowered or "affine" in lowered):
        return True, "forbidden grid warp op"
    if "linalg" in lowered or ("inverse" in lowered and op_type not in {"Inverse3x3TRT", "SE3InverseTRT"}):
        return True, "forbidden inverse/linalg op"
    if domain.startswith("org.pytorch") or domain.startswith("aten") or op_type.startswith("aten::"):
        return True, "forbidden PyTorch/ATen op"
    return False, ""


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


def inspect_onnx(path, run_checker=False, required_custom_ops=None):
    import onnx
    import copy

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
                if (node.domain or "", node.op_type) in ALLOWED_CUSTOM_OPS:
                    node.domain = custom_domain
                    changed = True
            if changed and not any(op.domain == custom_domain for op in relaxed.opset_import):
                relaxed.opset_import.append(onnx.helper.make_opsetid(custom_domain, 1))
            try:
                onnx.checker.check_model(relaxed)
                checker_note = "Direct checker rejected default-domain TensorRT plugin nodes; relaxed custom-domain checker passed. Direct error: {}".format(direct_error)
            except Exception as relaxed_exc:
                checker_error = "direct={} relaxed={}".format(direct_error, repr(relaxed_exc))

    ops = Counter()
    domains = defaultdict(Counter)
    custom_nodes = []
    forbidden = []
    for node in model.graph.node:
        raw_domain = node.domain or ""
        display_domain = raw_domain or "ai.onnx"
        ops["{}::{}".format(display_domain, node.op_type)] += 1
        domains[display_domain][node.op_type] += 1
        is_allowed_custom = (raw_domain, node.op_type) in ALLOWED_CUSTOM_OPS
        if is_allowed_custom or (raw_domain and raw_domain != "ai.onnx"):
            item = {
                "name": node.name,
                "domain": raw_domain,
                "op_type": node.op_type,
                "inputs": list(node.input),
                "outputs": list(node.output),
                "attrs": {attr.name: attr_to_python(attr) for attr in node.attribute},
            }
            custom_nodes.append(item)
            if not is_allowed_custom:
                forbidden.append({"node": item, "reason": "custom op is not in allow-list"})
        bad, reason = is_forbidden(node)
        if bad:
            forbidden.append({
                "node": {"name": node.name, "domain": raw_domain, "op_type": node.op_type},
                "reason": reason,
            })

    present_custom = {(item["domain"], item["op_type"]) for item in custom_nodes}
    missing_required = []
    for op_type in required_custom_ops or []:
        key = ("", op_type)
        if key not in present_custom:
            missing_required.append(op_type)
            forbidden.append({"node": None, "reason": "required custom op is missing: {}".format(op_type)})

    shapes = value_info_shapes(model)
    dynamic_shape_errors = check_dynamic_shapes(shapes)
    for error in dynamic_shape_errors:
        forbidden.append({"node": None, "reason": error})

    summary = {
        "onnx": str(path),
        "checker_error": checker_error,
        "checker_note": checker_note,
        "num_nodes": len(model.graph.node),
        "op_counts": dict(sorted(ops.items())),
        "domains": {key: dict(value) for key, value in domains.items()},
        "shapes": shapes,
        "custom_nodes": custom_nodes,
        "required_custom_ops": list(required_custom_ops or []),
        "missing_required_custom_ops": missing_required,
        "dynamic_shape_errors": dynamic_shape_errors,
        "forbidden": forbidden,
        "passed": not forbidden and checker_error is None,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Inspect HEAL dynamic-agent plugin ONNX graph.")
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--out", default="inspect_dynamic_onnx_summary.json")
    parser.add_argument("--check", action="store_true", help="Run onnx.checker.check_model.")
    parser.add_argument("--fail-on-forbidden", action="store_true")
    parser.add_argument(
        "--require-custom-ops",
        default="BEVPoolDynamicTRT,BEVWarpDynamicTRT,Inverse3x3TRT,SE3InverseTRT",
    )
    args = parser.parse_args()

    required = [item.strip() for item in args.require_custom_ops.split(",") if item.strip()]
    summary = inspect_onnx(Path(args.onnx), run_checker=args.check, required_custom_ops=required)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path(args.onnx).resolve().parent / out_path
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print("[inspect] ONNX:", summary["onnx"])
    print("[inspect] nodes:", summary["num_nodes"])
    print("[inspect] checker_error:", summary["checker_error"])
    if summary.get("checker_note"):
        print("[inspect] checker_note:", summary["checker_note"])
    print("[inspect] forbidden op counts:")
    for op_type in sorted(FORBIDDEN_OP_TYPES):
        print("  - {}: {}".format(op_type, summary["op_counts"].get("ai.onnx::{}".format(op_type), 0)))
    for needle in ("aten::", "org.pytorch", "GridSample", "AffineGrid", "linalg_inv"):
        count = sum(v for key, v in summary["op_counts"].items() if needle.lower() in key.lower())
        print("  - contains {}: {}".format(needle, count))
    print("[inspect] dynamic shapes:")
    for name in ("imgs", "pairwise_t_matrix", "occ_single_0", "occ_single_1", "occ_single_2"):
        print("  - {}: {}".format(name, summary["shapes"].get(name)))
    print("[inspect] custom ops:")
    for node in summary["custom_nodes"]:
        print("  - {} version={} namespace={}".format(
            node["op_type"],
            node["attrs"].get("plugin_version"),
            node["attrs"].get("plugin_namespace"),
        ))
    print("[inspect] missing required custom ops:", summary["missing_required_custom_ops"])
    print("[inspect] forbidden:", len(summary["forbidden"]))
    print("[inspect] passed:", summary["passed"])
    print("[inspect] summary saved:", out_path)
    if args.fail_on_forbidden and summary["forbidden"]:
        raise SystemExit(2)
    if args.fail_on_forbidden and args.check and summary["checker_error"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
