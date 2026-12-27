import { canonical, fixScripts, isThaiChar } from "./decoder";
import { applyMat3ToQuad, mean, median } from "./image-ops";
import type { CharSpan, Mat3, OcrConfig, QuadBox, WordEntry } from "./types";

/**
 * Module 9: OcrResultFormatter
 * Exact port of:
 * - _advance() (line_engine.py L430-441)
 * - _words() (line_engine.py L380-427)
 * - _join() (line_engine.py L1390-1407)
 * - box rounding & back-transform in read() (line_engine.py L1099-1117)
 */

const NONSPACING_MARK_RE = /^\p{Mn}$/u;

export function round1(v: number): number {
  return Math.round(v * 10) / 10;
}

export function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

export function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

export function roundQuad(box: QuadBox): QuadBox {
  return [
    [round1(box[0][0]), round1(box[0][1])],
    [round1(box[1][0]), round1(box[1][1])],
    [round1(box[2][0]), round1(box[2][1])],
    [round1(box[3][0]), round1(box[3][1])],
  ];
}

export function transformAndRoundQuad(back: Mat3, box: QuadBox): QuadBox {
  return roundQuad(applyMat3ToQuad(back, box));
}

function glyphAdvance(tokens: CharSpan[][]): number {
  const steps: number[] = [];
  for (const tok of tokens) {
    const xs: number[] = [];
    for (const c of tok) {
      if (c[0] && !NONSPACING_MARK_RE.test(c[0])) {
        xs.push(c[1]);
      }
    }
    for (let i = 1; i < xs.length; i++) {
      if (xs[i] > xs[i - 1]) steps.push(xs[i] - xs[i - 1]);
    }
  }
  if (steps.length > 0) return median(steps);
  if (tokens.length === 0) return 0;
  const totalChars = tokens.reduce((acc, t) => acc + t.length, 0);
  const first = tokens[0][0][1];
  const last = tokens[tokens.length - 1][tokens[tokens.length - 1].length - 1][2];
  return (last - first) / Math.max(totalChars, 1);
}

export function computeWords(
  chars: CharSpan[] | null,
  box: QuadBox,
  text: string,
  conf: number,
): WordEntry[] {
  const whole: WordEntry[] = [{ text, confidence: round4(conf), box }];
  if (!chars || chars.length === 0) return whole;

  const tokens: CharSpan[][] = [];
  let cur: CharSpan[] = [];
  const gaps: number[] = [];

  for (const ch of chars) {
    if (ch[0] === "" || /^\s+$/.test(ch[0])) {
      if (cur.length > 0) {
        tokens.push(cur);
        gaps.push((ch[1] + ch[2]) / 2);
        cur = [];
      } else if (gaps.length > 0) {
        gaps[gaps.length - 1] = (gaps[gaps.length - 1] + (ch[1] + ch[2]) / 2) / 2;
      }
    } else {
      cur.push(ch);
    }
  }
  if (cur.length > 0) tokens.push(cur);
  if (tokens.length === 0) return whole;

  const adv = glyphAdvance(tokens);
  const [b0, b1, b2, b3] = box;
  const topDx = b1[0] - b0[0];
  const topDy = b1[1] - b0[1];
  const botDx = b2[0] - b3[0];
  const botDy = b2[1] - b3[1];

  const out: WordEntry[] = [];
  for (let n = 0; n < tokens.length; n++) {
    const tok = tokens[n];
    const t = fixScripts(canonical(tok.map((c) => c[0]).join("")));
    if (!t) continue;
    const first = tok[0][1];
    const last = tok[tok.length - 1][2];
    const x0 = n > 0 ? Math.min(first, Math.max(gaps[n - 1] + 0.2 * adv, first - 0.5 * adv)) : Math.max(0.0, first - adv);
    const x1 =
      n < gaps.length && n < tokens.length - 1
        ? Math.max(last, Math.min(gaps[n] - 0.2 * adv, last + 0.5 * adv))
        : Math.min(1.0, last + 0.5 * adv);
    const quad: QuadBox = [
      [b0[0] + x0 * topDx, b0[1] + x0 * topDy],
      [b0[0] + x1 * topDx, b0[1] + x1 * topDy],
      [b3[0] + x1 * botDx, b3[1] + x1 * botDy],
      [b3[0] + x0 * botDx, b3[1] + x0 * botDy],
    ];
    out.push({
      text: t,
      confidence: round4(mean(tok.map((c) => c[3]))),
      box: quad,
    });
  }
  return out.length > 0 ? out : whole;
}

export function joinRows(
  rows: string[],
  geom: Array<[number, number] | null>,
  hline: number,
  cfg: OcrConfig["join"],
): string {
  if (cfg.paragraphs && geom.length === rows.length && !cfg.thai_no_space) {
    const out: string[] = [];
    let prev: [number, number] | null = null;
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      const g = geom[i];
      if (out.length > 0 && prev && g && (g[0] - prev[1] > cfg.paragraph_gap * hline || g[1] < prev[0])) {
        out.push("");
      }
      out.push(r);
      prev = g ?? prev;
    }
    return out.join("\n");
  }
  if (!cfg.thai_no_space) return rows.join("\n");
  if (rows.length === 0) return "";
  let out = rows[0];
  for (let i = 1; i < rows.length; i++) {
    const r = rows[i];
    const noBreak = out.length > 0 && r.length > 0 && isThaiChar(out[out.length - 1]) && isThaiChar(r[0]);
    out += (noBreak ? "" : "\n") + r;
  }
  return out;
}
