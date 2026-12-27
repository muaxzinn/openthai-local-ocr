import { describe, expect, it } from "vitest";
import { buildOcrConfig, parseDetYamlPostProcess, parseRecDict } from "@/ocr/config";
import {
  applyDecimalComma,
  baseText,
  canonical,
  ctcDecodeDetail,
  dropReason,
  fixScripts,
  invalidShare,
} from "@/ocr/decoder";
import { computeWords, joinRows } from "@/ocr/formatter";
import { bgrToGray, rgbaToBgr, rot90Image } from "@/ocr/image-ops";
import { boxScore, extractComponentContours, lineHeight, miniBox, orderPoints, unclipQuad } from "@/ocr/detector";
import { flattenGray, prepareDetectorInput } from "@/ocr/preprocessor";
import { findFragments, pageSkew, readingOrder } from "@/ocr/reading-order";
import { mixedCount, onlyNines } from "@/ocr/selector-judge";

describe("config", () => {
  it("parses det.yml PostProcess block and merges config.json", () => {
    const detYml = `
Global:
  model_name: PP-OCRv6_tiny_det
PostProcess:
  box_thresh: 0.4
  thresh: 0.2
  unclip_ratio: 1.4
PreProcess:
  transform_ops: []
`;
    expect(parseDetYamlPostProcess(detYml)).toEqual({
      box_thresh: 0.4,
      thresh: 0.2,
      unclip_ratio: 1.4,
    });
    const cfg = buildOcrConfig(detYml, { rec: { drop_below: 0.8 }, join: { decimal_comma: true } });
    expect(cfg.det.thresh).toBe(0.2);
    expect(cfg.det.box_thresh).toBe(0.4);
    expect(cfg.det.unclip).toBe(1.4);
    expect(cfg.rec.drop_below).toBe(0.8);
    expect(cfg.join.decimal_comma).toBe(true);
  });

  it("prepends blank and appends space in parseRecDict", () => {
    const dict = parseRecDict("ก\nข\nค\n");
    expect(dict).toEqual(["", "ก", "ข", "ค", " "]);
  });
});

describe("decoder (thai_norm + ctc + rules)", () => {
  it("canonicalizes Thai sara am, PUA marks, ZWSP, and repeated marks", () => {
    expect(canonical("น้ํา")).toBe("น้ำ");
    expect(canonical("นํ้า")).toBe("น้ำ");
    expect(canonical("เเม่")).toBe("แม่");
    expect(canonical("ทํา\u200bงาน\u00a0ดี  มาก")).toBe("ทำงาน ดี มาก");
    expect(canonical("\uF70A\u0E01")).toBe("่ก");
  });

  it("fixes look-alike Latin W and 0/O in Thai context", () => {
    expect(fixScripts("W.ศ. 2569")).toBe("พ.ศ. 2569");
    expect(fixScripts("๗o.๘๒")).toBe("๗๐.๘๒");
    expect(fixScripts("Word")).toBe("Word");
  });

  it("converts decimal commas when enabled", () => {
    expect(applyDecimalComma("88,226,21")).toBe("88,226.21");
    expect(applyDecimalComma("280,00")).toBe("280.00");
    expect(applyDecimalComma("1,234")).toBe("1,234");
  });

  it("computes invalidShare and dropReason accurately", () => {
    expect(invalidShare("ภาษาไทย")).toBe(0);
    expect(invalidShare("ูี้ซ์")).toBeGreaterThan(0.2);
    expect(baseText("น้ำ")).toBe("นา");

    const recCfg = buildOcrConfig(undefined, {
      rec: {
        drop_below: 0.8,
        junk_below: 0.9,
        junk_invalid: 0.05,
        min_chars: 2,
        min_chars_digits: 1,
        min_chars_digits_height: 0.62,
        min_chars_latin: true,
      },
    }).rec;
    expect(dropReason("", 0.99, recCfg)).toBe("empty");
    expect(dropReason("ไทย", 0.5, recCfg)).toBe("low_confidence");
    expect(dropReason("ก", 0.95, recCfg, 0.9)).toBe("too_short");
    expect(dropReason("5", 0.95, recCfg, 0.8)).toBeNull();
    expect(dropReason("5", 0.95, recCfg, 0.3)).toBe("too_short");
    expect(dropReason("M", 0.95, recCfg, 0.8)).toBeNull();
    expect(dropReason("ูี้ซ์", 0.85, recCfg, 0.9)).toBe("invalid_thai");
  });

  it("performs greedy CTC decoding with run collapsing and blank removal", () => {
    // 5 timesteps, 4 classes: ["", "ก", "ข", " "]
    const probs = new Float32Array([
      0.9, 0.05, 0.03, 0.02, // blank
      0.1, 0.8, 0.05, 0.05,  // ก
      0.1, 0.7, 0.1, 0.1,    // ก (repeat)
      0.8, 0.1, 0.05, 0.05,  // blank
      0.05, 0.05, 0.85, 0.05,// ข
    ]);
    const res = ctcDecodeDetail(probs, 0, 5, 4, ["", "ก", "ข", " "], 2, 10);
    expect(res.text).toBe("กข");
    expect(res.confidence).toBeCloseTo(0.825, 4);
    expect(res.chars?.length).toBe(2);
    expect(res.chars?.[0][1]).toBeCloseTo(0.2, 4);
    expect(res.chars?.[0][2]).toBeCloseTo(0.6, 4);
  });
});

describe("selector-judge", () => {
  it("counts Latin letters inside mixed Thai words only", () => {
    expect(mixedCount("สวัสดี world")).toBe(0);
    expect(mixedCount("lละพลNSะทU")).toBe(4);
    expect(mixedCount("ABC 123")).toBe(0);
  });

  it("only allows ๕ -> ๙ replacement in onlyNines", () => {
    expect(onlyNines("๑๕๖", "๑๙๖")).toBe(true);
    expect(onlyNines("๑๕๖", "๑๕๖")).toBe(true);
    expect(onlyNines("๑๕๖", "๑๔๖")).toBe(false);
    expect(onlyNines("๑๕", "๑๙๙")).toBe(false);
  });
});

describe("image-ops, preprocessor, detector", () => {
  it("converts RGBA -> BGR -> Gray and rotates 90 deg", () => {
    const rgba = new Uint8ClampedArray([
      255, 0, 0, 255, // red
      0, 255, 0, 255, // green
    ]);
    const bgr = rgbaToBgr(rgba, 2, 1);
    expect(Array.from(bgr.data)).toEqual([0, 0, 255, 0, 255, 0]);
    const gray = bgrToGray(bgr);
    expect(gray.data[0]).toBe(76);  // 0.299 * 255
    expect(gray.data[1]).toBe(150); // 0.587 * 255
    const rot = rot90Image(bgr, 1);
    expect(rot.width).toBe(1);
    expect(rot.height).toBe(2);
  });

  it("flattens grayscale and produces detector tensor with multiples of 32", () => {
    const data = new Uint8Array(100 * 40).fill(240);
    for (let x = 20; x < 80; x++) {
      for (let y = 12; y < 28; y++) data[y * 100 + x] = 30;
    }
    const flat = flattenGray({ width: 100, height: 40, channels: 1, data });
    expect(flat.data[20 * 100 + 50]).toBeLessThan(80); // dark text stays dark

    const bgr = rgbaToBgr(new Uint8ClampedArray(60 * 40 * 4).fill(255), 60, 40);
    const detIn = prepareDetectorInput(bgr, 1280);
    expect(detIn.dims[0]).toBe(1);
    expect(detIn.dims[1]).toBe(3);
    expect(detIn.dims[2] % 32).toBe(0);
    expect(detIn.dims[3] % 32).toBe(0);
  });

  it("extracts contours, minAreaRect, unclip, and boxScore", () => {
    const w = 40;
    const h = 20;
    const prob = new Float32Array(w * h);
    const bitmap = new Uint8Array(w * h);
    for (let y = 6; y < 14; y++) {
      for (let x = 8; x < 32; x++) {
        prob[y * w + x] = 0.9;
        bitmap[y * w + x] = 1;
      }
    }
    const contours = extractComponentContours(bitmap, w, h);
    expect(contours.length).toBe(1);
    const { box, minSide } = miniBox(contours[0]);
    expect(minSide).toBeGreaterThanOrEqual(6);
    expect(boxScore(prob, w, h, box)).toBeGreaterThan(0.8);
    const big = unclipQuad(box, 1.4);
    expect(big).not.toBeNull();
    expect(orderPoints(box)[0][0]).toBeLessThanOrEqual(orderPoints(box)[1][0]);
  });
});

describe("reading-order & formatter", () => {
  it("groups boxes into reading order top-to-bottom, left-to-right", () => {
    const boxes = [
      [[200, 100], [300, 100], [300, 120], [200, 120]],
      [[10, 10], [120, 10], [120, 30], [10, 30]],
      [[10, 102], [110, 102], [110, 122], [10, 122]],
    ] as [number, number][][];
    expect(lineHeight(boxes as any)).toBeCloseTo(20, 1);
    expect(pageSkew(boxes as any)).toBeCloseTo(0, 2);
    const rows = readingOrder(boxes as any, 0, true);
    expect(rows).toEqual([[1], [2, 0]]);
  });

  it("detects detached fragment boxes", () => {
    const boxes = [
      [[10, 100], [200, 100], [200, 130], [10, 130]],
      [[10, 160], [200, 160], [200, 190], [10, 190]],
      [[50, 92], [58, 92], [58, 99], [50, 99]],
    ] as any;
    const rec = new Map([
      [0, { text: "ทดสอบบรรทัดหนึ่ง", confidence: 0.99 }],
      [1, { text: "ทดสอบบรรทัดสอง", confidence: 0.99 }],
      [2, { text: "้", confidence: 0.5 }],
    ]);
    expect(findFragments(boxes, rec).has(2)).toBe(true);
  });

  it("formats word boxes and joins rows", () => {
    const words = computeWords(
      [
        ["ก", 0.05, 0.2, 0.95],
        [" ", 0.25, 0.35, 0.9],
        ["ข", 0.4, 0.6, 0.92],
      ],
      [[0, 0], [100, 0], [100, 20], [0, 20]],
      "ก ข",
      0.94,
    );
    expect(words.length).toBe(2);
    expect(words[0].text).toBe("ก");
    expect(words[1].text).toBe("ข");
    expect(
      joinRows(["ทดสอบ", "ระบบ"], [null, null], 20, {
        thai_no_space: true,
        decimal_comma: true,
        paragraphs: false,
        paragraph_gap: 1,
      }),
    ).toBe("ทดสอบระบบ");
  });
});
