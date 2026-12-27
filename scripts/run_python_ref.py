#!/usr/bin/env python3
"""Run the original Python OpenThai 2.2 LineOCR runtime on test fixtures and export golden JSON + raw BGR inputs."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
REF_DIR = ROOT / "vendor" / "openthai-ref"
sys.path.insert(0, str(REF_DIR))

from runtime.line_engine import LineOCR  # noqa: E402


def main() -> int:
    fixtures_dir = ROOT / "tests" / "fixtures"
    golden_dir = ROOT / "tests" / "golden"
    golden_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = golden_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((fixtures_dir / "manifest.json").read_text(encoding="utf-8"))

    t_load0 = time.perf_counter()
    ocr = LineOCR(REF_DIR, threads=1, runtime={"backend": "onnxruntime", "precision": "fp32", "ort_low_memory": True})
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    print(f"Python LineOCR loaded in {load_ms:.1f} ms (backend={ocr.backend})")

    results = []
    for item in manifest:
        img_path = fixtures_dir / item["file"]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read {img_path}")
        h, w = img.shape[:2]
        # Save exact raw BGR uint8 so Node/TS parity runner gets identical pixels
        raw_path = raw_dir / f"{img_path.stem}.bgr"
        raw_path.write_bytes(img.tobytes())

        t0 = time.perf_counter()
        res = ocr.read(img)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        rec = {
            "file": item["file"],
            "label": item["label"],
            "width": w,
            "height": h,
            "raw_bgr": str(raw_path.relative_to(ROOT)),
            "wall_ms": round(wall_ms, 1),
            "result": res,
        }
        results.append(rec)
        print(f"--- {item['file']} ({w}x{h}, {wall_ms:.1f} ms, lines={len(res['lines'])}) ---")
        print(res["text"])
        print()

    out_path = golden_dir / "python_ref.json"
    out_path.write_text(
        json.dumps({"load_ms": round(load_ms, 1), "backend": ocr.backend, "items": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved golden results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
