# Testing & Parity Validation Report

เปรียบเทียบผลลัพธ์ระหว่าง **Python Reference Runtime** (`vendor/openthai-ref/runtime/line_engine.py`, `onnxruntime` 1.32.0 CPU) และ **TypeScript Browser Runtime** (`src/ocr/pipeline.ts`, `onnxruntime-web` WASM single-thread) บนชุดภาพทดสอบภาษาไทย 5 รูปแบบ โดยใช้ไฟล์โมเดล `.onnx` ชุดเดียวกัน (`SHA256SUMS` verified)

## 1. ผล Unit Tests (`npm test`)
- **Test file**: `tests/unit/ocr-modules.test.ts`
- **ผลลัพธ์**: **15 / 15 passed (58 ms)**
- ครอบคลุม: `config`, `decoder` (`canonical`, `fixScripts`, `applyDecimalComma`, `invalidShare`, `dropReason`, `ctcDecodeDetail`), `selector-judge` (`mixedCount`, `onlyNines`), `image-ops`, `preprocessor` (`flattenGray`, `prepareDetectorInput`), `detector` (`extractComponentContours`, `miniBox`, `boxScore`, `unclipQuad`, `orderPoints`), `reading-order` (`lineHeight`, `pageSkew`, `readingOrder`, `findFragments`), และ `formatter` (`computeWords`, `joinRows`)

## 2. ผล Parity เทียบ Python ต้นฉบับ (`npm run parity`)

| ไฟล์ทดสอบ | รูปแบบ | Exact Match | CER vs Python | Lines (PY/TS) | Avg Box IoU | Conf MAE | PY Time | TS WASM Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `01_thai_standard.png` | Thai+EN Notice (PNG) | **YES** | **0.00%** | 4 / 4 | 0.9750 | 0.0087 | 509.5 ms | 1959.2 ms (cold) |
| `02_thai_digits.png` | Thai Digits `๕`/`๙` (`judge9`) | **YES** | **0.00%** | 3 / 3 | 0.9848 | 0.0105 | 218.7 ms | 780.4 ms |
| `03_color_banner.png` | Light on Dark Gradient (`_flatten`) | **YES** | **0.00%** | 2 / 2 | 0.9719 | 0.0117 | 186.7 ms | 677.5 ms |
| `04_mixed_format.jpg` | Thai+EN Receipt (JPG) | **YES** | **0.00%** | 3 / 3 | 0.9702 | 0.0116 | 261.9 ms | 798.2 ms |
| `05_thai_webp.webp` | Thai WEBP Format | **YES** | **0.00%** | 2 / 2 | 0.9931 | 0.0107 | 184.6 ms | 648.0 ms |

### ค่าเฉลี่ยรวม
- **Mean CER vs Python**: **0.00%** (ทุกตัวอักษร วรรณยุกต์ และเลขไทยตรงกัน 100%)
- **Mean Bounding Box IoU**: **0.9782** (สูงกว่าเกณฑ์ 0.95)
- **Mean Confidence MAE**: **0.0104**

> [!NOTE]
> ความต่างของ Confidence ~0.01 มาจากการใช้ Pure TypeScript `resizeBilinear` / `warpPerspectiveCubic` เทียบกับ OpenCV C++ SIMD implementation แต่ไม่กระทบผลการอ่านข้อความ (CER = 0.00%)
