# ONNX Operator & Browser Compatibility Analysis

ตรวจสอบจากไฟล์ binary `.onnx` จริงใน `vendor/openthai-ref/` ด้วยสคริปต์ `scripts/inspect_onnx.py` (ดูข้อมูลดิบได้ที่ `docs/onnx-inspection.json`)

## 1. Tensor Specification ของทุกโมเดล

| โมเดล | ขนาด | Opset / IR | Input | Output | Nodes / Unique Ops |
|---|---:|---|---|---|---|
| `det.onnx` | 1,780,590 B | `ai.onnx:14` / IR 10 | `x`: `float32 [N, 3, H, W]` | `fetch_name_0`: `float32 [N, 1, H', W']` | 242 / 14 |
| `rec.onnx` | 2,392,837 B | `ai.onnx:17` / IR 8 | `x`: `float32 [n, 3, 48, w]` | `probs`: `float32 [n, t, 530]` | 149 / 16 |
| `rec2.onnx` | 2,392,837 B | `ai.onnx:17` / IR 8 | `x`: `float32 [n, 3, 48, w]` | `probs`: `float32 [n, t, 530]` | 149 / 16 |
| `judge9.onnx` | 1,689,357 B | `ai.onnx:17` / IR 8 | `x`: `float32 [n, 1, 48, 80]` | `p`: `float32 [n]` | 21 / 7 |
| `dewarp_mask.onnx` | 4,611,287 B | `ai.onnx:17` / IR 8 | `x`: `float32 [1, 3, 512, 512]` | `mask`: `float32 [1, 1, 512, 512]` | 631 / 10 |

## 2. Operator Inventory (รวม 27 Unique Ops)

`Add`, `AveragePool`, `Cast`, `Concat`, `Constant`, `Conv`, `ConvTranspose`, `Div`, `Erf`, `Flatten`, `Gather`, `Gemm`, `GlobalAveragePool`, `HardSigmoid`, `HardSwish`, `MatMul`, `MaxPool`, `Mul`, `ReduceMean`, `Relu`, `Resize`, `Shape`, `Sigmoid`, `Slice`, `Softmax`, `Squeeze`, `Transpose`

### หมายเหตุความเข้ากันได้กับ ONNX Runtime Web
- **WASM CPU (`wasm`)**: รองรับ Operator มาตรฐาน opset 14–17 ทั้ง 27 ตัว ไม่มี custom domain op และไม่มี RNN/Loop
- **WebGPU (`webgpu`, Experimental)**: Operator พื้นฐานส่วนใหญ่รองรับ แต่ **ยังไม่ควรตั้งเป็นค่าเริ่มต้น** เนื่องจาก:
  - `det.onnx` มี dynamic spatial shape (`[N, 3, H, W]`) และ `ConvTranspose` + `Resize`
  - `rec.onnx` / `rec2.onnx` มี dynamic width `w` (`[n, 3, 48, w]`) ซึ่งอาจทำให้เกิด shader recompilation บ่อยและ overhead สูงบน WebGPU
  - ใน environment VM นี้ไม่มี GPU จริง จึงต้องมี automatic fallback จาก `webgpu` → `wasm` เสมอ
- **Memory Management**: `det.onnx` และ `rec.onnx` รับ dynamic shapes — ใน Python `config.json` เปิด `ort_low_memory: true` (ปิด arena/mem_pattern) ฝั่ง Browser ต้องเรียก `tensor.dispose()` หลังจบทุก inference และหลีกเลี่ยงการค้าง buffer ขนาดใหญ่
- **IR Version Check**: `det.onnx` ใช้ `IR version 10` — ต้องใช้ `onnxruntime-web` รุ่นใหม่ (1.20+) ที่รองรับ IR 10 และ opset 17 เต็มรูปแบบ
