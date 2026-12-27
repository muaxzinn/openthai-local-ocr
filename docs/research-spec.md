# OpenThai 2.2 OCR Text — Research Specification

แหล่งข้อมูลต้นฉบับ: `https://huggingface.co/iapp/OpenThai2.2-OCR-Text-20261127` (branch `main`, release `2.2.1`, Apache-2.0)  
ไฟล์ต้นฉบับทั้งหมดเก็บไว้แบบ Read-only ที่ `vendor/openthai-ref/` และตรวจสอบตรงตาม `SHA256SUMS` ทุกไฟล์ (ยกเว้น `README.md` ที่มีการอัปเดตเอกสารบน Hugging Face)

## 1. สรุปโมเดลและไฟล์ที่ใช้งานจริง

| ไฟล์ | ขนาด (bytes) | หน้าที่ | เปิดใช้งานเริ่มต้น |
|---|---:|---|---|
| `det.onnx` | 1,780,590 | Text Detection (`PP-OCRv6_tiny_det`) | ใช่ |
| `rec.onnx` | 2,392,837 | Text Recognition หลัก (587K params) | ใช่ |
| `rec2.onnx` | 2,392,837 | Text Recognition ฟอนต์ไม่มีหัว (587K params) | ใช่ (`config.json: rec2.file`) |
| `judge9.onnx` | 1,689,357 | Classifier แยก `๕` vs `๙` (422K params) | ใช่ (`config.json: judge9.file`) |
| `dewarp/dewarp_mask.onnx` | 4,611,287 | Page mask (MonkeyOCRv2) | ไม่ (`config.json: pre.dewarp=false`) |
| `rec_dict.txt` | 1,783 | พจนานุกรม 528 ตัวอักษร | ใช่ |
| `config.json` | 520 | Overrides ของ runtime | ใช่ |
| `det.yml` | 883 | Pre/PostProcess config ของ Detector | ใช่ |
| `NOTICE` | 1,117 | Attribution & Apache-2.0 License | ใช่ |

รวมขนาดโมเดล runtime หลักที่คัดลอกไปยัง `public/models/`: **8,261,248 bytes (7.88 MiB)**

## 2. Effective Configuration (`DEFAULTS` + `det.yml` + `config.json`)

- **det**: `limit=1280`, `thresh=0.2` (from `det.yml`), `box_thresh=0.4` (from `det.yml`), `unclip=1.4` (from `det.yml`), `min_size=3`, `max_candidates=3000`, `v_pad=0.0`, `short_pad=0.0`, `rescan_below=0.0`, `split_gap=1.2`
- **rec**: `height=48`, `max_w=3200`, `batch=16`, `color="flatten"`, `drop_below=0.8`, `junk_below=0.9`, `junk_invalid=0.05`, `min_chars=2`, `min_chars_digits=1`, `min_chars_digits_height=0.62`, `min_chars_latin=true`
- **ori**: `enabled=true`, `sample=8`, `flip_below=0.8`, `flip_margin=0.15`, `deskew_above=2.5`
- **marks**: `enabled=true`, `max_gap=0.35`, `max_ext=0.9`, `max_height=0.9`, `margin=0.0`, `page_share=0.25`, `page_min=3`, `keep_base=true`
- **cols**: `list_rep=0.6`, `list_facing=0.0`, `list_max_w=10.0`, `list_enum=0.0`
- **rec2**: `file="rec2.onnx"`, `min_mixed=1`
- **judge9**: `file="judge9.onnx"`, `threshold=0.95`
- **join**: `thai_no_space=false`, `decimal_comma=true`, `paragraphs=false`, `paragraph_gap=1.0`
- **pre**: `dewarp=false`, `dewarp_dir="dewarp"`, `dewarp_backend="uvdoc"`
- **runtime**: `ort_low_memory=true`

## 3. รายละเอียด Pipeline อ้างอิงตามเลขบรรทัดใน `runtime/line_engine.py`

1. **Detection (`_detect_at`, L912–960)**:
   - เติมขอบขาว: `pad = max(8, int(0.05 * min(H0, W0)))`
   - Scale: `s = min(limit / max(h, w), 4.0)` ปัด `rh`, `rw` ให้เป็นทวีคูณของ `32` (ต่ำสุด `32`)
   - **Channel order**: ภาพโหลดด้วย `cv2.imread(..., IMREAD_COLOR)` = **BGR**! Normalize ด้วย `DET_MEAN = [0.485, 0.456, 0.406]`, `DET_STD = [0.229, 0.224, 0.225]` โดยไม่สลับเป็น RGB (ตาม L142–143, L924–925)
   - DBPostProcess: `bitmap = prob > 0.2`, contours → `_mini_box` (`minAreaRect` + `order_points` TL,TR,BR,BL) → filter `side >= 3` และ `_box_score >= 0.4` → `_unclip(box, 1.4)` (`JT_ROUND`, `ET_CLOSEDPOLYGON`, distance `area * ratio / length`) → `_mini_box` → filter `side >= 5` → map กลับพิกัดภาพจริงและ clip `[0, W0-1]`, `[0, H0-1]`
2. **Orientation & Deskew (L444–489, L1055–1074, L1360–1388)**:
   - `_sideways`: ถ้ามีกล่องแนวตั้ง (`h >= 2 * w`) ≥ 3 และมากกว่าแนวนอน (`w >= 2 * h`) เลือกสูงสุด 8 กล่องที่ยาวสุด ลองหมุน `k=1` (CCW) กับ `k=-1` (CW)
   - `page_skew`: median angle ของกล่องที่ยาว ≥ 3x สูง; ถ้า `abs(skew) >= 2.5°` ทำ `_deskew` (canvas ขยาย + fill ด้วย median border color) แล้ว detect ใหม่
   - `_upside_down`: ถ้า median confidence ของบรรทัด `len(text) >= 2` (≥ 3 บรรทัด) < `0.8` ลองกลับหัว 180° บนแนวนอนยาวสุด 8 บรรทัด และหมุนจริงถ้า mean confidence สูงขึ้น > `0.15`
3. **Split Gaps (`split_one`, L344–377)**:
   - ทำเฉพาะ `w >= 4 * h && h >= 4`
   - ใช้ `_flatten(gray) < 128` หาคอลัมน์ที่มีหมึก แยกเมื่อช่องว่าง ≥ `1.2 * h`, pad ซ้าย/ขวา `0.15 * h`
   - เก็บชิ้นย่อยเฉพาะเมื่อ `min(conf) >= drop_below` (0.8) และจำนวนตัวอักษรรวม (ไม่นับช่องว่าง) ≥ `0.9` ของบรรทัดเต็ม
4. **Crop & Flatten (`crop_line`, `_flatten`, `prep_crop`, L268–305, L963–981)**:
   - `warpPerspective` (`INTER_CUBIC`, `BORDER_REPLICATE`)
   - Resize ไปที่ความสูง `48` ก่อนทำ `_flatten`: `k = max(2, h // 6)`, median ของแถวขอบบน+ล่าง `k` แถว, medianBlur window `max(3, min(h | 1, 255))`, `d = |g - bg|`, scale 98th percentile (ขั้นต่ำ `24.0`), `255 - clip(d * 255 / hi)`
5. **Recognition & CTC (`recognize_detail`, `_ctc_detail`, L986–1031)**:
   - Sort crops ตาม aspect ratio (`w / h`), batch size `16`, `H = 48`, `max_w = 3200`, `W = min(max_w, max(16, ceil(H * max_ratio)))`
   - Padding ขวาเป็น `0.0` (= mid-grey หลัง `(im - 0.5) / 0.5`)
   - `chars = [""] + rec_dict_lines + [" "]` (530 classes: index 0 blank, 1..528 dict, 529 space)
   - Greedy argmax + collapse consecutive duplicates + drop blank `0`
   - เก็บ `(char, min(1, t * stride / width), min(1, end * stride / width), prob)` โดย `stride = W / T`
   - กล่องแนวตั้ง (`h >= 1.5 * w`): ลอง 0°, CCW 90°, CW 90° เลือก confidence สูงสุด
6. **Model Selector (`rec2.onnx`, L1352–1358) & Judge (`judge9.onnx`, L782–807, L1129–1150)**:
   - `_mixed(text)`: นับตัวอักษร Latin (`a-zA-Z`) ที่อยู่ในคำ (คั่นด้วย space) ที่มีอักษรไทย (`U+0E01–U+0E4E`) อย่างน้อย 1 ตัว
   - รัน `rec2` เฉพาะบรรทัดที่ `chars != null` และ `_mixed >= 1`, แทนที่เมื่อ `_mixed(alt) < _mixed(cur)`
   - `judge9`: รันหลัง `_attach_marks` บนทุก `๕` ในบรรทัด kept (ไม่เป็น fragment, ไม่เป็นแนวตั้ง, `"".join(ch) == raw_text`); `_nine_window` กว้าง `2.0 * h` กึ่งกลาง `(x0+x1)/2 * w`, border replicate, resize `(96, 48)`, crop `[:, 8:88]` → `48x80`, normalize `x / 127.5 - 1.0`, batch `64`, เปลี่ยนเป็น `๙` เมื่อ `p >= 0.95`
7. **Fragments & Floating Marks (`_fragments`, `_attach_marks`, L307–328, L1208–1338)**:
   - `_fragments`: ข้ามถ้า `len(boxes) < 3`; candidate สูง `< 0.35 * hmed`, ความยาวไม่นับ space ≤ 3, ทับแนว x และห่างแนว y ≤ `0.5 * hmed` จากกล่องสูง `≥ 0.6 * hmed`
   - `_attach_marks`: เฉพาะกล่องที่โดน drop/fragment ใกล้บรรทัด kept แนวดิ่ง `gap <= 0.35 * ha`, `ext <= 0.9 * ha`, `h <= 0.9 * ha`, ทับแนวนอน ≥ 50% ของ mark; ถ้า ≥ 25% ของบรรทัด (และ ≥ 3 บรรทัด) มี mark ลอย จะขยายทุกบรรทัดตาม median reach ด้วย
8. **Reading Order (`reading_order`, `_blocks`, `_banded_columns`, `_list_pair`, `_prose`, L491–777)**:
   - หมุนพิกัดด้วย `-angle`, Recursive XY-cut (depth ≤ 12, min_idx ≥ 6), ตรวจ vertical cut เฉพาะเมื่อทั้งสองฝั่งผ่าน `_prose`, ไม่ `_numbered_across`, ไม่ `_list_pair` (`list_rep=0.6`)
   - หากไม่มี horizontal gap จะลอง `_banded_columns` สำหรับหัวเรื่องเต็มหน้ากว้างคั่นคอลัมน์
   - จัดแถวจากกล่องสูง `≥ 0.6 * hmed` (`tol = 0.5 * hmed`) แล้วค่อยจับกลุ่มกล่องเล็กเข้าแถวใกล้สุด
9. **Normalization & Formatting (`thai_norm.py`, `fix_scripts`, `_drop_reason`, `_words`, L380–442, L689–695, L1082–1127)**:
   - `canonical()`: PUA `U+F700–F71A` → standard Thai, drop ZWSP/ZWNJ/ZWJ/WJ/SHY/BOM, NBSP → space, NFC (never NFKC), mark order (vowel → tone → nikhahit), compose sara am, `เเ`→`แ`, `ำำ`→`ำ`, collapse spaces
   - `fix_scripts()`: lone `W`/`w` หน้าพยัญชนะ/สระหน้าไทย → `พ`; `O`/`o`/`0` ติดเลขไทย → `๐`
   - `decimal_comma`: regex `(?<![\d.,])(\d{1,3}(?:,\d{3})*),(\d{2})(?![\d.,])` → `$1.$2`
   - `_drop_reason`: empty / `conf < 0.8` / `len(bare) < min_chars` (ยกเว้นตัวเลขหรือ Latin เดี่ยวที่ `hratio >= 0.62`) / `conf < 0.9 && invalid_share > 0.05`
   - `_words`: แบ่ง token ตาม space พร้อมขยายขอบด้วย `adv` (median glyph pitch)
   - Transform boxes และ word boxes กลับสู่พิกัดภาพต้นฉบับด้วย `inv(tf)`
