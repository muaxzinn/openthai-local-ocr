import { cropLine, nineWindow } from "./cropper";
import { prepareJudge9Batch } from "./preprocessor";
import { recognizeDetail } from "./recognizer";
import type { CharSpan, ImageBuffer, OcrConfig, QuadBox, RecResult, TensorRunner } from "./types";

/**
 * Module 6: ModelSelectorJudge
 * Exact port of:
 * - _mixed() (line_engine.py L800-807)
 * - _only_nines() (line_engine.py L796-797)
 * - rec2 selection in _read_boxes() (line_engine.py L1352-1357)
 * - _nine_pass() (line_engine.py L1129-1150)
 */

/** Latin letters inside words that also hold Thai letters (U+0E01-U+0E4E). */
export function mixedCount(text: string): number {
  let n = 0;
  for (const tok of text.split(/\s+/)) {
    if (!tok) continue;
    let hasThai = false;
    let latin = 0;
    for (let i = 0; i < tok.length; i++) {
      const ch = tok[i];
      if (ch >= "\u0e01" && ch <= "\u0e4e") hasThai = true;
      else if ((ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z")) latin += 1;
    }
    if (hasThai) n += latin;
  }
  return n;
}

/** True iff `newText` differs from `oldText` ONLY by changing ๕ -> ๙. */
export function onlyNines(oldText: string, newText: string): boolean {
  if (oldText.length !== newText.length) return false;
  for (let i = 0; i < oldText.length; i++) {
    if (oldText[i] === newText[i]) continue;
    if (oldText[i] === "๕" && newText[i] === "๙") continue;
    return false;
  }
  return true;
}

/** Re-read lines with Latin-in-Thai look-alikes using rec2.onnx; keep only if mixed count decreases. */
export async function applyRec2Selector(
  rawCrops: ImageBuffer[],
  results: RecResult[],
  rec2Model: TensorRunner | null,
  chars: string[],
  cfg: OcrConfig,
): Promise<RecResult[]> {
  if (!rec2Model) return results;
  const minMixed = cfg.rec2.min_mixed;
  const suspectIndices: number[] = [];
  for (let n = 0; n < results.length; n++) {
    if (results[n].chars !== null && mixedCount(results[n].text) >= minMixed) {
      suspectIndices.push(n);
    }
  }
  if (suspectIndices.length === 0) return results;

  const altCrops = suspectIndices.map((n) => rawCrops[n]);
  const altResults = await recognizeDetail(altCrops, rec2Model, chars, cfg.rec);
  const out = results.slice();
  for (let j = 0; j < suspectIndices.length; j++) {
    const n = suspectIndices[j];
    if (mixedCount(altResults[j].text) < mixedCount(out[n].text)) {
      out[n] = altResults[j];
    }
  }
  return out;
}

/**
 * Inspect every ๕ in non-fragment, horizontal kept lines using judge9.onnx.
 * Returns map: lineIndex -> { text, chars } with confident ๕ -> ๙ replacements.
 */
export async function runJudge9Pass(
  img: ImageBuffer,
  boxes: QuadBox[],
  rec: Map<number, { text: string; confidence: number }>,
  charsMap: Map<number, CharSpan[] | null>,
  frag: Set<number>,
  judge9Model: TensorRunner | null,
  threshold: number,
): Promise<Map<number, { text: string; chars: CharSpan[] }>> {
  const out = new Map<number, { text: string; chars: CharSpan[] }>();
  if (!judge9Model) return out;

  const positions: Array<{ lineIdx: number; charIdx: number }> = [];
  const windows: ImageBuffer[] = [];

  for (const [i, { text }] of rec.entries()) {
    const ch = charsMap.get(i);
    if (frag.has(i) || !text.includes("๕") || !ch || ch.map((c) => c[0]).join("") !== text) {
      continue;
    }
    const line = cropLine(img, boxes[i], 0);
    if (line.height >= 1.5 * line.width) continue;
    for (let k = 0; k < ch.length; k++) {
      if (ch[k][0] === "๕") {
        positions.push({ lineIdx: i, charIdx: k });
        windows.push(nineWindow(line, ch[k][1], ch[k][2]));
      }
    }
  }

  for (let b = 0; b < positions.length; b += 64) {
    const batchPos = positions.slice(b, b + 64);
    const batchWin = windows.slice(b, b + 64);
    const { tensor, dims } = prepareJudge9Batch(batchWin);
    const res = await judge9Model.runFloat32(tensor, dims);
    for (let n = 0; n < batchPos.length; n++) {
      if (res.data[n] >= threshold) {
        const { lineIdx, charIdx } = batchPos[n];
        const prev = out.get(lineIdx)?.chars ?? charsMap.get(lineIdx)!.slice();
        const next = prev.slice();
        const old = next[charIdx];
        next[charIdx] = ["๙", old[1], old[2], old[3]];
        out.set(lineIdx, {
          text: next.map((c) => c[0]).join(""),
          chars: next,
        });
      }
    }
  }

  return out;
}
