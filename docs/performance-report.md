# Performance Report — OpenThai 2.2 Local Browser OCR

## 1. ขนาดโมเดลและ Assets
| ส่วนประกอบ | ขนาด | แหล่งเก็บ |
|---|---:|---|
| Model Bundle (`det`, `rec`, `rec2`, `judge9`, `rec_dict`, `config`, `det.yml`, `NOTICE`, `SHA256SUMS`) | **7.88 MiB** (8,261,248 B) | `public/models/` + IndexedDB + SW Cache |
| ORT WASM Runtime | Copied locally | `public/ort/` + SW Cache |

## 2. การวัดเวลา (Single-thread WASM CPU vs Python ONNX Runtime)
วัดจากสคริปต์ `scripts/run_python_ref.py` และ `scripts/compare_parity.ts` บนเครื่องทดสอบเดียวกัน:

- **Model Load Time (4 sessions)**:
  - Python `onnxruntime`: **202.0 ms**
  - TS `onnxruntime-web` (WASM): **781.2 ms** (โหลดครั้งเดียวและนำกลับมาใช้ตลอด session)
- **Inference Latency ต่อภาพ**:
  - Cold Run (`01_thai_standard.png`, 980×320, 4 lines): TS **1959.2 ms** (det 1269.5 ms, rec 685.7 ms, judge9 0.2 ms)
  - Warm Run (`02_thai_digits.png`, 900×260, 3 lines + `judge9`): TS **780.4 ms** (det 517.4 ms, rec 219.6 ms, judge9 42.6 ms)
  - Warm Run (`03_color_banner.png`, 960×220, 2 lines): TS **677.5 ms** (det 444.6 ms, rec 232.6 ms)
  - Warm Run (`04_mixed_format.jpg`, 920×240, 3 lines): TS **798.2 ms** (det 444.5 ms, rec 353.3 ms)
  - Warm Run (`05_thai_webp.webp`, 900×220, 2 lines): TS **648.0 ms** (det 395.0 ms, rec 252.8 ms)

## 3. การจัดการ Memory และ Optimization ที่ใช้แล้ว
1. **Single Load & Reuse**: Web Worker เก็บ singleton `LineOcrPipeline` ไม่โหลดโมเดลซ้ำเมื่อเปลี่ยนภาพ
2. **Low-Memory ORT Options**: ตั้ง `enableCpuMemArena: false` และ `enableMemPattern: false` ตาม `config.json` (`ort_low_memory: true`) เพื่อป้องกัน WASM heap โตไม่หยุดจาก dynamic shapes
3. **Explicit Tensor Disposal**: เรียก `tensor.dispose()` ใน `finally` block หลังทุก `session.run()`
4. **Transferable ArrayBuffer**: ส่ง `ImageData.data.buffer` เข้า Web Worker แบบ zero-copy transfer ไม่ Block Main Thread
5. **Pre-flatten Resize & Aspect-ratio Sorted Batching**: Resize ภาพบรรทัดเป็นความสูง 48px ก่อนทำ `_flatten` และเรียงตาม aspect ratio เพื่อลด padding ภายใน batch
6. **Multi-threaded WASM**: เปิดใช้งานอัตโนมัติ (สูงสุด 4 threads) เมื่อ `crossOriginIsolated === true` (ตั้ง COOP/COEP headers ใน `next.config.mjs`)

## 4. สถานะ WebGPU
- ระบบมีตัวเลือก `WebGPU (Experimental)` พร้อม automatic fallback กลับเป็น `WASM` ทันทีเมื่ออุปกรณ์ไม่รองรับหรือเกิดข้อผิดพลาด
- **หมายเหตุ**: Environment remote VM นี้ไม่มี GPU จริง จึงยังไม่ได้ benchmark WebGPU บนฮาร์ดแวร์จริง ผู้ใช้สามารถเลือกทดลองในเบราว์เซอร์ที่รองรับ WebGPU (Chrome/Edge) บนเครื่องส่วนตัวได้
