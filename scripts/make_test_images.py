#!/usr/bin/env python3
"""Generate Thai + English printed-text test images for Python vs TypeScript OCR parity testing."""

from __future__ import annotations

import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

FONT_REGULAR = "/usr/share/fonts/opentype/tlwg/Loma.otf"
FONT_BOLD = "/usr/share/fonts/opentype/tlwg/Loma-Bold.otf"
FONT_SERIF = "/usr/share/fonts/truetype/freefont/FreeSerif.ttf"


def make_image(
    path: Path,
    size: tuple[int, int],
    lines: list[tuple[str, int, int, str, int, tuple[int, int, int]]],
    bg: tuple[int, int, int] = (255, 255, 255),
    gradient: bool = False,
) -> None:
    w, h = size
    img = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(img)
    if gradient:
        for x in range(w):
            t = x / max(1, w - 1)
            r = int(15 + 35 * t)
            g = int(76 + 50 * t)
            b = int(70 + 60 * t)
            draw.line([(x, 0), (x, h)], fill=(r, g, b))
    for text, x, y, font_path, fsize, color in lines:
        font = ImageFont.truetype(font_path, fsize)
        draw.text((x, y), text, font=font, fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "tests" / "fixtures"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = []

    p1 = out_dir / "01_thai_standard.png"
    make_image(
        p1,
        (980, 320),
        [
            ("ประกาศสำนักงานเทคโนโลยีสารสนเทศ", 48, 36, FONT_BOLD, 34, (20, 20, 20)),
            ("ระบบอ่านข้อความภาษาไทยอัตโนมัติในเบราว์เซอร์", 48, 108, FONT_REGULAR, 28, (25, 25, 25)),
            ("OpenThai 2.2 OCR Text - Local First Mode", 48, 174, FONT_REGULAR, 26, (30, 30, 30)),
            ("วันที่ 27 พฤศจิกายน 2569 เวลา 09:30 น.", 48, 236, FONT_REGULAR, 26, (30, 30, 30)),
        ],
    )
    meta.append({"file": p1.name, "label": "Thai + English Standard Notice (PNG)"})

    p2 = out_dir / "02_thai_digits.png"
    make_image(
        p2,
        (900, 260),
        [
            ("เลขที่คำสั่ง ๑๕๙ / ๒๕๖๙", 48, 40, FONT_SERIF, 36, (15, 15, 15)),
            ("จำนวนเงิน ๙,๕๙๕ บาท ถ้วน", 48, 112, FONT_SERIF, 34, (15, 15, 15)),
            ("รวมรายการทั้งหมด ๕๙ รายการ", 48, 180, FONT_SERIF, 32, (15, 15, 15)),
        ],
    )
    meta.append({"file": p2.name, "label": "Thai Digits ๕/๙ Test (PNG)"})

    p3 = out_dir / "03_color_banner.png"
    make_image(
        p3,
        (960, 220),
        [
            ("ยินดีต้อนรับสู่ระบบประมวลผลเอกสารไทย", 48, 48, FONT_BOLD, 34, (248, 252, 252)),
            ("ทำงานแบบ Offline 100% บนเครื่องของคุณ", 48, 126, FONT_REGULAR, 28, (235, 248, 245)),
        ],
        gradient=True,
    )
    meta.append({"file": p3.name, "label": "Light Text on Dark Gradient (PNG)"})

    p4 = out_dir / "04_mixed_format.jpg"
    make_image(
        p4,
        (920, 240),
        [
            ("ใบเสร็จรับเงิน / Receipt No. 2026-0089", 44, 38, FONT_BOLD, 30, (20, 20, 20)),
            ("ค่าบริการจัดทำเอกสาร จำนวน 1,250.00 บาท", 44, 108, FONT_REGULAR, 27, (25, 25, 25)),
            ("ขอบคุณที่ใช้บริการ Thank you", 44, 170, FONT_REGULAR, 26, (25, 25, 25)),
        ],
    )
    meta.append({"file": p4.name, "label": "Thai + English Receipt (JPG)"})

    p5 = out_dir / "05_thai_webp.webp"
    make_image(
        p5,
        (900, 220),
        [
            ("ทดสอบไฟล์ภาพรูปแบบ WEBP ภาษาไทย", 44, 46, FONT_BOLD, 30, (18, 18, 18)),
            ("ความเป็นส่วนตัวสูงสุด ไม่ส่งภาพออกไปยังเซิร์ฟเวอร์", 44, 124, FONT_REGULAR, 26, (25, 25, 25)),
        ],
    )
    meta.append({"file": p5.name, "label": "Thai Text WEBP Format"})

    (out_dir / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated {len(meta)} test images in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
