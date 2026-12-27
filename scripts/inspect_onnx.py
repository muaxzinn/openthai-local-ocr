#!/usr/bin/env python3
"""Inspect all OpenThai 2.2 ONNX models for opsets, tensor shapes, dtypes, and operators."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import onnx


def shape_to_list(t) -> list:
    dims = []
    if t.type.HasField("tensor_type") and t.type.tensor_type.HasField("shape"):
        for d in t.type.tensor_type.shape.dim:
            if d.HasField("dim_value"):
                dims.append(d.dim_value)
            elif d.HasField("dim_param"):
                dims.append(d.dim_param)
            else:
                dims.append("?")
    return dims


def dtype_name(t) -> str:
    if t.type.HasField("tensor_type"):
        return onnx.TensorProto.DataType.Name(t.type.tensor_type.elem_type)
    return "UNKNOWN"


def inspect_model(path: Path) -> dict:
    model = onnx.load(str(path))
    opsets = [
        {"domain": op.domain or "ai.onnx", "version": op.version}
        for op in model.opset_import
    ]
    ops = Counter(node.op_type for node in model.graph.node)
    inputs = [
        {"name": inp.name, "dtype": dtype_name(inp), "shape": shape_to_list(inp)}
        for inp in model.graph.input
        if inp.name not in {init.name for init in model.graph.initializer}
    ]
    outputs = [
        {"name": out.name, "dtype": dtype_name(out), "shape": shape_to_list(out)}
        for out in model.graph.output
    ]
    return {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "ir_version": model.ir_version,
        "producer": f"{model.producer_name} {model.producer_version}".strip(),
        "opsets": opsets,
        "inputs": inputs,
        "outputs": outputs,
        "num_nodes": len(model.graph.node),
        "num_unique_ops": len(ops),
        "operators": dict(sorted(ops.items())),
    }


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    ref = root / "vendor" / "openthai-ref"
    model_paths = [
        ref / "det.onnx",
        ref / "rec.onnx",
        ref / "rec2.onnx",
        ref / "judge9.onnx",
        ref / "dewarp" / "dewarp_mask.onnx",
    ]
    results = []
    all_ops: set[str] = set()
    for p in model_paths:
        if not p.exists():
            print(f"MISSING: {p}", file=sys.stderr)
            return 1
        info = inspect_model(p)
        results.append(info)
        all_ops.update(info["operators"].keys())

    out_path = root / "docs" / "onnx-inspection.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"models": results, "all_unique_ops": sorted(all_ops)}, indent=2), encoding="utf-8")

    for r in results:
        print(f"=== {r['file']} ({r['size_bytes']:,} bytes, opset={r['opsets']}, ir={r['ir_version']}) ===")
        print(f"  producer: {r['producer']}")
        print(f"  inputs:   {r['inputs']}")
        print(f"  outputs:  {r['outputs']}")
        print(f"  nodes:    {r['num_nodes']} ({r['num_unique_ops']} unique ops)")
        print(f"  ops:      {', '.join(r['operators'].keys())}")
        print()
    print(f"All unique ops ({len(all_ops)}): {', '.join(sorted(all_ops))}")
    print(f"Saved JSON to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
