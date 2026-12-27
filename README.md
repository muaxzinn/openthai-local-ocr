# OpenThai 2.2 — Local-First Browser OCR

นำโมเดล **OpenThai 2.2 OCR Text** (`iapp/OpenThai2.2-OCR-Text-20261127`, Apache-2.0) มาพอร์ตเป็น **TypeScript** เพื่อทำงานภายใน **Browser บนเครื่องของคุณ 100%** ด้วย **ONNX Runtime Web (WASM CPU / WebGPU Experimental)** และ **Web Worker**

- ไม่ฝึกโมเดลใหม่ ไม่ Fine-tune และไม่แก้ไขน้ำหนักโมเดล
- **Local-First & Private**: ไม่มี Backend OCR, ไม่มี Login/Cloud, ไม่ส่งภาพออกนอกเครื่อง
- **Offline Ready**: ไฟล์โมเดล (~7.88 MiB) และ ORT WASM runtime เก็บไว้ภายในเครื่อง พร้อม IndexedDB + Service Worker Cache
- **Parity Verified**: ผ่านการทดสอบเทียบกับ Python Reference Runtime ต้นฉบับ (`Mean CER = 0.00%`, `Mean Box IoU = 0.9782`)

## ฟีเจอร์หน้าจอ (Minimal UI)
- Upload Image / Drag & Drop (PNG, JPG, JPEG, WEBP)
- Image Preview + Toggleable Bounding Box & Word Box Overlay
- OCR Button + Web Worker Processing Status & Progress
- Processing Time Breakdown (Total / Det / Rec) + Line Confidence Score
- Extracted Thai Text + Copy Text
- Clear Image / Reset / Clear Model Cache
- Backend Selector: **WASM CPU (Default)** / **WebGPU (Experimental with automatic fallback)**

## เริ่มใช้งานอย่างรวดเร็ว

```bash
# 1. ติดตั้ง Dependencies และคัดลอกไฟล์ ORT WASM
npm install
npm run copy:ort

# 2. ดาวน์โหลดโมเดลจาก Hugging Face และตรวจ SHA-256 (เฉพาะครั้งแรก)
npm run models:download

# 3. รันบนเครื่อง (Localhost)
npm run dev
# หรือแบบ Production Build
npm run build && npm run start
```

เปิดเบราว์เซอร์ที่ `http://127.0.0.1:3000`

## คำสั่งทดสอบ
```bash
npm run typecheck    # ตรวจสอบ TypeScript Strict Mode
npm test             # รัน Unit Tests ทั้ง 9 Modules (Vitest)
npm run parity       # เทียบผลลัพธ์จริง TS (ORT Web WASM) vs Python LineOCR
```

## โครงสร้างเอกสาร
- [Installation Guide](docs/installation.md)
- [Offline Usage Guide](docs/offline-guide.md)
- [Architecture Documentation](docs/architecture.md)
- [Research Specification](docs/research-spec.md)
- [ONNX Compatibility Report](docs/onnx-compatibility.md)
- [Testing & Parity Report](docs/testing-report.md)
- [Performance Report](docs/performance-report.md)

## License & Attribution
Apache-2.0 — คงไว้ซึ่งไฟล์ [`NOTICE`](NOTICE) จาก `iapp/OpenThai2.2-OCR-Text-20261127` (iApp Technology / PaddlePaddle PP-OCRv6_tiny / MonkeyOCRv2)
