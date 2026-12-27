# Installation Guide — OpenThai 2.2 Local Browser OCR

## ความต้องการของระบบ
- **Node.js** 20+ (ทดสอบแล้วบน Node.js 22)
- **Python** 3.10+ (ใช้เฉพาะตอนดาวน์โหลดโมเดล/ตรวจ ONNX/รัน Parity test)
- Browser สมัยใหม่ (Chrome, Edge, Firefox, Safari) ที่รองรับ WebAssembly และ Web Worker

## ขั้นตอนติดตั้ง

```bash
cd openthai-local-ocr

# 1. ติดตั้ง Node dependencies
npm install

# 2. คัดลอก onnxruntime-web WASM/MJS runtime ไปที่ public/ort/ (ไม่พึ่ง CDN)
npm run copy:ort

# 3. ดาวน์โหลดโมเดลต้นฉบับจาก Hugging Face และตรวจสอบ SHA256SUMS
npm run models:download

# 4. (Optional) ติดตั้ง Python Reference Environment สำหรับตรวจ ONNX และ Parity Test
python3 -m venv .venv-ref
.venv-ref/bin/pip install onnx onnxruntime numpy opencv-python-headless pyclipper pillow
```

## การรันแอปพลิเคชัน

```bash
# Development Mode
npm run dev

# Production Mode (แนะนำสำหรับใช้งานจริงและทดสอบ Offline)
npm run build
npm run start
```

จากนั้นเปิดเบราว์เซอร์ที่ `http://127.0.0.1:3000`
