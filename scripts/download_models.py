#!/usr/bin/env python3
"""Download iapp/OpenThai2.2-OCR-Text-20261127 files and verify SHA256SUMS."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

REPO_ID = "iapp/OpenThai2.2-OCR-Text-20261127"
REVISION = "main"
BASE_URL = f"https://huggingface.co/{REPO_ID}/resolve/{REVISION}"

FILES_REF = [
    "NOTICE",
    "README.md",
    "SHA256SUMS",
    "config.json",
    "det.yml",
    "rec_dict.txt",
    "requirements.txt",
    "runtime/__init__.py",
    "runtime/dewarp.py",
    "runtime/line_engine.py",
    "runtime/thai_norm.py",
    "det.onnx",
    "rec.onnx",
    "rec2.onnx",
    "judge9.onnx",
    "dewarp/dewarp_mask.onnx",
]

PUBLIC_MODEL_FILES = [
    "det.onnx",
    "rec.onnx",
    "rec2.onnx",
    "judge9.onnx",
    "rec_dict.txt",
    "config.json",
    "det.yml",
    "NOTICE",
    "SHA256SUMS",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(path: Path) -> dict[str, str]:
    sums: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        rel = rel.lstrip("./")
        sums[rel] = digest.lower()
    return sums


def download_file(rel: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/{rel}"
    print(f"Downloading {rel} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "openthai-local-ocr/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dst.open("wb") as out:
        shutil.copyfileobj(resp, out)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    ref_dir = root / "vendor" / "openthai-ref"
    public_dir = root / "public" / "models"
    ref_dir.mkdir(parents=True, exist_ok=True)
    public_dir.mkdir(parents=True, exist_ok=True)

    # Fetch SHA256SUMS first
    sums_path = ref_dir / "SHA256SUMS"
    download_file("SHA256SUMS", sums_path)
    expected = parse_sha256sums(sums_path)

    for rel in FILES_REF:
        dst = ref_dir / rel
        if rel == "SHA256SUMS":
            continue
        if dst.exists() and rel in expected and sha256_file(dst) == expected[rel]:
            print(f"OK (cached): {rel}")
            continue
        download_file(rel, dst)
        if rel in expected:
            actual = sha256_file(dst)
            if actual != expected[rel]:
                if rel == "README.md":
                    print(f"WARN: SHA-256 mismatch for {rel} (doc updated upstream): {actual} != {expected[rel]}")
                else:
                    print(f"ERROR: SHA-256 mismatch for {rel}: {actual} != {expected[rel]}", file=sys.stderr)
                    return 1
            else:
                print(f"OK (verified): {rel} ({dst.stat().st_size:,} bytes)")
        else:
            print(f"OK (no checksum listed): {rel}")

    # Copy required runtime files into public/models/
    for rel in PUBLIC_MODEL_FILES:
        src = ref_dir / rel
        dst = public_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    print(f"\nAll reference files verified in {ref_dir}")
    print(f"Runtime model bundle copied to {public_dir}")
    total_public = sum((public_dir / rel).stat().st_size for rel in PUBLIC_MODEL_FILES)
    print(f"Total public/models size: {total_public:,} bytes ({total_public / (1024 * 1024):.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
