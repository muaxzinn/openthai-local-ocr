# Offline Usage Guide — OpenThai 2.2 Local Browser OCR

ระบบได้รับการออกแบบให้ทำงาน **Offline 100%** หลังติดตั้งและโหลดหน้าเว็บครั้งแรกเสร็จสิ้น โดยไม่มีการเรียก CDN, External Fonts หรือ External API

## กลไกการทำงานแบบ Offline
1. **Local Model Bundle (`public/models/`)**: โมเดล `det.onnx`, `rec.onnx`, `rec2.onnx`, `judge9.onnx`, `rec_dict.txt`, `config.json`, `det.yml` (รวม ~7.88 MiB) เสิร์ฟจาก `localhost` โดยตรง
2. **Local ORT WASM Runtime (`public/ort/`)**: ไฟล์ `ort-wasm*.wasm` และ `.mjs` คัดลอกไว้ในเครื่องผ่าน `npm run copy:ort`
3. **IndexedDB Cache (`src/ocr/model-loader.ts`)**: แคชไฟล์โมเดลและ config ทั้งหมดไว้ใน IndexedDB (`openthai-ocr-cache-v1`) เพื่อให้โหลดซ้ำได้ทันทีโดยไม่ต้อง fetch ใหม่
4. **Service Worker (`public/sw.js`)**: Precache app shell และ model assets รวมถึง runtime cache สำหรับ `/ort/*` และ `/_next/static/*` (เฉพาะ same-origin เท่านั้น)

## วิธีทดสอบ Offline ด้วยตัวเอง
1. รัน Production server: `npm run build && npm run start`
2. เปิด `http://127.0.0.1:3000` รอจนแถบสถานะขึ้น **`Offline Ready`** และ **`WASM · Cached`**
3. ตัดอินเทอร์เน็ต (หรือเปิด Chrome DevTools → Network → Offline)
4. กด Reload หน้าเว็บ → อัปโหลดภาพภาษาไทย → กด **Run OCR**
5. ตรวจสอบว่าอ่านข้อความภาษาไทยได้ปกติโดยไม่มี network error ภายนอก

## การล้าง Cache
สามารถกดปุ่ม **Clear Model Cache** ที่มุมขวาล่างของหน้าเว็บ เพื่อล้างไฟล์ที่เก็บไว้ใน IndexedDB ได้ตลอดเวลา
