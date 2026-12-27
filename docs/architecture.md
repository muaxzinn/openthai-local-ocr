# Architecture Documentation — OpenThai 2.2 Local-First Browser OCR

## 1. High-Level Architecture

แอปพลิเคชันทำงานบนเครื่องผู้ใช้ 100% (Local-first, no backend OCR, no external API) แยก Main Thread (UI & Canvas visualization) ออกจาก Web Worker (Image processing + ONNX Runtime Web inference)

```text
Main Thread (Next.js / React / Vanilla CSS)
  ├── DropZone & Controls (Upload / Drag & Drop / Clear / Reset / EP Selector)
  ├── ImageCanvasOverlay (Image preview + toggleable Bounding Boxes & Word Boxes)
  ├── ResultPanel (Extracted Thai Text, Copy, Confidence, Processing Time)
  └── CacheStatusBar (Online/Offline Ready, Cache Size, Clear Cache)
        │
        │  postMessage (ImageData / RGBA buffer transfer, Progress events, OCRResult)
        ▼
Web Worker (src/workers/ocr.worker.ts)
  ├── 1. ModelLoader          (src/ocr/model-loader.ts)   — IndexedDB + Cache Storage + ORT session singleton
  ├── 2. ImagePreprocessor    (src/ocr/preprocessor.ts)   — Border pad, Resize, BGR normalize, _flatten
  ├── 3. TextDetector         (src/ocr/detector.ts)       — det.onnx + DBPostProcess + split_one
  ├── 4. TextCropper          (src/ocr/cropper.ts)        — Perspective warp, rot90, deskew, _nine_window
  ├── 5. TextRecognizer       (src/ocr/recognizer.ts)     — rec.onnx batching (H=48, batch=16, sorted ratios)
  ├── 6. ModelSelectorJudge   (src/ocr/selector-judge.ts) — _mixed → rec2.onnx, ๕ → judge9.onnx
  ├── 7. TextDecoder          (src/ocr/decoder.ts)        — CTC greedy + thai_norm + fix_scripts + decimal_comma + _drop_reason
  ├── 8. ReadingOrderProcessor(src/ocr/reading-order.ts)  — skew, XY-cut columns, list guard, fragments, _attach_marks
  └── 9. OcrResultFormatter   (src/ocr/formatter.ts)      — unrotate/inverse-transform boxes, _words, join, timing
```

## 2. Design Decisions

1. **Zero External Dependencies at Runtime**:
   - ไฟล์โมเดล (`public/models/`) และ `onnxruntime-web` WASM runtime (`public/ort/`) ถูกเสิร์ฟจาก localhost โดยตรงและแคชลง Service Worker / IndexedDB
   - ไม่ใช้ Google Fonts CDN เพื่อรับประกันว่าไม่มี network request ออกภายนอกเลยขณะ offline
2. **WASM CPU Default + Opt-in WebGPU**:
   - Default provider = `wasm` (single/multi-threaded ตาม `crossOriginIsolated`)
   - มีตัวเลือก `webgpu` (Experimental) พร้อม automatic fallback เป็น `wasm` เมื่ออุปกรณ์ไม่รองรับหรือ session init/run ล้มเหลว
3. **Pure TypeScript Geometry + `clipper-lib` (Optional)**:
   - ใช้ Pure TypeScript สำหรับ bilinear/bicubic resize, perspective warp (`warpPerspective`), contour tracing (Suzuki-Abe-style border following / connected boundary), rotating calipers `minAreaRect`, polygon offsetting (equivalent to `pyclipper.PyclipperOffset` `JT_ROUND`), median blur สำหรับ `_flatten`, และ affine rotation สำหรับ `_deskew`
   - ข้อดี: Bundle เล็กมาก (~50 KB แทน OpenCV.js 8–10 MB), ทดสอบใน Node/Vitest ได้ทันทีโดยไม่ต้องพึ่ง Browser DOM/Canvas, และสามารถตรวจ Parity เทียบกับ Python OpenCV ได้โดยตรง
4. **Channel Order Fidelity (BGR)**:
   - `ImageData` จาก Browser เป็น `RGBA` — `ImagePreprocessor` แปลงเป็น `BGR` (`uint8`) ให้เหมือน `cv2.imread(..., IMREAD_COLOR)` ใน Python ต้นฉบับ 100%
5. **Single Model Load & Reuse**:
   - Web Worker เก็บ singleton `LineOcrPipeline` เมื่อเปลี่ยนภาพจะไม่โหลดโมเดลหรือสร้าง `InferenceSession` ซ้ำ
6. **Memory Hygiene**:
   - เรียก `tensor.dispose()` ใน `finally` block หลังทุก `session.run()`
   - โอนย้าย buffer ของภาพ (`ArrayBuffer`) เข้า Worker แบบ transferable เพื่อลด copy overhead
