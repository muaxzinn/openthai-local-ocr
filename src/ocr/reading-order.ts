import { lineHeight } from "./detector";
import { dist, mean, median } from "./image-ops";
import type { OcrConfig, QuadBox } from "./types";

/**
 * Module 8: ReadingOrderProcessor
 * Exact port of:
 * - _fragments() (line_engine.py L307-328)
 * - _vertical() (line_engine.py L331-335)
 * - page_skew() (line_engine.py L480-488)
 * - reading_order() (line_engine.py L491-548)
 * - _gaps(), _blocks(), _banded_columns(), _next_to(), _numbered_across(), _start_rep(), _list_pair(), _prose() (L551-776)
 */

type Extent = [number, number, number, number]; // [x0, x1, y0, y1]

const DIGITS = new Set("0123456789๐๑๒๓๔๕๖๗๘๙");
const THAI_TO_ARABIC: Record<string, string> = {
  "๐": "0", "๑": "1", "๒": "2", "๓": "3", "๔": "4",
  "๕": "5", "๖": "6", "๗": "7", "๘": "8", "๙": "9",
};
const ENUM_RE = /^\s*\(?([0-9๐-๙]{1,4})\s*[.)]/;
const DIGIT_RUN_RE = /[0-9\u0E50-\u0E59]+/g;

export function isVerticalBox(box: QuadBox, ratio: number): -1 | 0 | 1 {
  const w = dist(box[0], box[1]);
  const h = dist(box[0], box[3]);
  if (h >= ratio * Math.max(w, 1.0)) return 1;
  if (w >= ratio * Math.max(h, 1.0)) return -1;
  return 0;
}

export function pageSkew(boxes: QuadBox[]): number {
  const angles: number[] = [];
  for (const b of boxes) {
    const dx = b[1][0] - b[0][0];
    const dy = b[1][1] - b[0][1];
    const h = dist(b[0], b[3]);
    if (Math.hypot(dx, dy) >= 3 * Math.max(h, 1.0)) {
      angles.push((Math.atan2(dy, dx) * 180) / Math.PI);
    }
  }
  return angles.length > 0 ? median(angles) : 0.0;
}

export function findFragments(
  boxes: QuadBox[],
  rec: Map<number, { text: string; confidence: number }>,
): Set<number> {
  if (boxes.length < 3) return new Set();
  const hs = boxes.map((b) => dist(b[0], b[3]));
  const hmed = lineHeight(boxes);
  const out = new Set<number>();

  for (let i = 0; i < boxes.length; i++) {
    const txt = (rec.get(i)?.text ?? "").replaceAll(" ", "");
    if (hs[i] >= 0.35 * hmed || txt.length > 3) continue;
    const b = boxes[i];
    const x0 = Math.min(...b.map((p) => p[0]));
    const x1 = Math.max(...b.map((p) => p[0]));
    const y0 = Math.min(...b.map((p) => p[1]));
    const y1 = Math.max(...b.map((p) => p[1]));
    for (let j = 0; j < boxes.length; j++) {
      if (j === i || hs[j] < 0.6 * hmed) continue;
      const c = boxes[j];
      const cx0 = Math.min(...c.map((p) => p[0]));
      const cx1 = Math.max(...c.map((p) => p[0]));
      const cy0 = Math.min(...c.map((p) => p[1]));
      const cy1 = Math.max(...c.map((p) => p[1]));
      if (cx0 <= x1 && x0 <= cx1 && Math.min(Math.abs(y0 - cy1), Math.abs(cy0 - y1)) <= 0.5 * hmed) {
        out.add(i);
        break;
      }
    }
  }
  return out;
}

function findGaps(intervals: Array<[number, number]>, minGap: number): Array<[number, number]> {
  if (intervals.length === 0) return [];
  const sorted = intervals.slice().sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  const out: Array<[number, number]> = [];
  let reach = sorted[0][1];
  for (let i = 1; i < sorted.length; i++) {
    const [lo, hi] = sorted[i];
    if (lo - reach >= minGap) out.push([reach, lo]);
    reach = Math.max(reach, hi);
  }
  return out;
}

function parseEnum(text: string): number | null {
  const m = ENUM_RE.exec(text);
  if (!m) return null;
  const normalized = Array.from(m[1])
    .map((ch) => THAI_TO_ARABIC[ch] ?? ch)
    .join("");
  return Number.parseInt(normalized, 10);
}

function numberedAcross(
  lcol: number[],
  rcol: number[],
  ext: Extent[],
  hmed: number,
  texts?: string[],
): boolean {
  if (!texts) return false;
  let pairs = 0;
  for (const i of lcol) {
    const a = parseEnum(texts[i]);
    if (a === null) continue;
    const cy = (ext[i][2] + ext[i][3]) / 2;
    if (rcol.some((j) => parseEnum(texts[j]) === a + 1 && Math.abs((ext[j][2] + ext[j][3]) / 2 - cy) <= 0.5 * hmed)) {
      pairs += 1;
    }
  }
  return pairs >= 0.5 * Math.min(lcol.length, rcol.length);
}

function startRep(lines: string[]): number {
  const starts = lines
    .map((x) => x.trim())
    .filter(Boolean)
    .map((x) => x.replace(DIGIT_RUN_RE, "D").slice(0, 3));
  if (starts.length === 0) return 0.0;
  const counts = new Map<string, number>();
  for (const s of starts) counts.set(s, (counts.get(s) ?? 0) + 1);
  const top2 = Array.from(counts.values())
    .sort((a, b) => b - a)
    .slice(0, 2);
  return top2.reduce((a, b) => a + b, 0) / starts.length;
}

function isListPair(
  lcol: number[],
  rcol: number[],
  ext: Extent[],
  hmed: number,
  texts?: string[],
  rules?: OcrConfig["cols"],
): boolean {
  if (!rules || !(rules.list_rep || rules.list_facing || rules.list_enum) || lcol.length === 0 || rcol.length === 0) {
    return false;
  }
  if (rules.list_rep && texts) {
    const rep = mean([
      startRep(lcol.map((i) => texts[i])),
      startRep(rcol.map((i) => texts[i])),
    ]);
    if (rep >= rules.list_rep) return true;
  }
  const [small, other] = lcol.length <= rcol.length ? [lcol, rcol] : [rcol, lcol];
  const otherCy = other.map((j) => (ext[j][2] + ext[j][3]) / 2);
  const face =
    small.filter((i) => {
      const cy = (ext[i][2] + ext[i][3]) / 2;
      return otherCy.some((c) => Math.abs(cy - c) <= 0.5 * hmed);
    }).length / small.length;
  const wide =
    Math.max(
      median(lcol.map((i) => ext[i][1] - ext[i][0])),
      median(rcol.map((i) => ext[i][1] - ext[i][0])),
    ) / hmed;
  if (rules.list_facing && face >= rules.list_facing && wide < rules.list_max_w) return true;
  if (rules.list_enum && texts && face >= 0.6) {
    return lcol.filter((i) => parseEnum(texts[i]) !== null).length / lcol.length >= rules.list_enum;
  }
  return false;
}

function isProse(col: number[], ext: Extent[], hmed: number, texts?: string[]): boolean {
  if (col.length < 12) return false;
  const widths = col.map((i) => ext[i][1] - ext[i][0]);
  const span = Math.max(...col.map((i) => ext[i][1])) - Math.min(...col.map((i) => ext[i][0]));
  if (median(widths) < 7 * hmed || widths.filter((w) => w >= 0.75 * span).length / widths.length < 0.35) {
    return false;
  }
  if (texts) {
    let total = 0;
    let digits = 0;
    const unique = new Set<string>();
    for (const i of col) {
      const t = texts[i];
      unique.add(t.trim());
      for (const ch of t) {
        if (/\s/.test(ch)) continue;
        total += 1;
        if (DIGITS.has(ch)) digits += 1;
      }
    }
    if (total > 0 && digits > 0.3 * total) return false;
    if (unique.size < 0.8 * col.length) return false;
  }
  return true;
}

function nextToGutter(side: number[], ext: Extent[], hmed: number, gutterOnRight: boolean): number[] {
  if (side.length === 0) return side;
  const g = findGaps(
    side.map((i) => [ext[i][0], ext[i][1]]),
    0.8 * hmed,
  );
  if (g.length === 0) return side;
  return gutterOnRight
    ? side.filter((i) => ext[i][0] >= g[g.length - 1][1])
    : side.filter((i) => ext[i][1] <= g[0][0]);
}

function bandedColumns(
  idx: number[],
  ext: Extent[],
  hmed: number,
  texts: string[] | undefined,
  depth: number,
  rules: OcrConfig["cols"] | undefined,
): number[][] | null {
  const x0 = Math.min(...idx.map((i) => ext[i][0]));
  const x1 = Math.max(...idx.map((i) => ext[i][1]));
  const wide = idx.filter((i) => ext[i][1] - ext[i][0] >= 0.55 * (x1 - x0));
  if (wide.length > 0.15 * idx.length) return null;
  const wideSet = new Set(wide);
  const rest = idx.filter((i) => !wideSet.has(i));
  if (rest.length < 24) return null;

  const lo = Math.floor(x0 + 0.15 * (x1 - x0));
  const n = Math.floor(0.7 * (x1 - x0)) + 1;
  const cover = new Int32Array(n);
  for (const i of rest) {
    const a = Math.max(0, Math.floor(ext[i][0]) - lo);
    const b = Math.min(n, Math.ceil(ext[i][1]) - lo);
    for (let x = a; x < b; x++) cover[x] += 1;
  }

  const maxCover = Math.max(1, Math.floor(0.03 * rest.length));
  const runs: Array<[number, number]> = [];
  let s: number | null = null;
  for (let x = 0; x <= n; x++) {
    const free = x < n && cover[x] <= maxCover;
    if (free && s === null) s = x;
    else if (!free && s !== null) {
      if (x - s >= 0.4 * hmed) runs.push([lo + s, lo + x]);
      s = null;
    }
  }

  let best: { width: number; g0: number; g1: number } | null = null;
  for (let k = 0; k < runs.length; k++) {
    const [g0, g1] = runs[k];
    const left = rest.filter((i) => ext[i][1] <= g0);
    const right = rest.filter((i) => ext[i][0] >= g1);
    const lcol = left.filter((i) => k === 0 || ext[i][0] >= runs[k - 1][1]);
    const rcol = right.filter((i) => k === runs.length - 1 || ext[i][1] <= runs[k + 1][0]);
    if (
      isProse(lcol, ext, hmed, texts) &&
      isProse(rcol, ext, hmed, texts) &&
      !numberedAcross(lcol, rcol, ext, hmed, texts) &&
      !isListPair(lcol, rcol, ext, hmed, texts, rules) &&
      (!best || g1 - g0 > best.width)
    ) {
      best = { width: g1 - g0, g0, g1 };
    }
  }
  if (!best) return null;

  const { g0, g1 } = best;
  const mid = rest.filter((i) => ext[i][0] < g0 && ext[i][1] > g1);
  const midSet = new Set(mid);
  const cy = (i: number) => (ext[i][2] + ext[i][3]) / 2;
  const cx = (i: number) => (ext[i][0] + ext[i][1]) / 2;
  const seps = wide.concat(mid).sort((a, b) => cy(a) - cy(b));
  const out: number[][] = [];
  const midX = (g0 + g1) / 2;

  for (let b = 0; b <= seps.length; b++) {
    const yLo = b > 0 ? cy(seps[b - 1]) : -Infinity;
    const yHi = b < seps.length ? cy(seps[b]) : Infinity;
    const band = rest.filter((i) => !midSet.has(i) && cy(i) > yLo && cy(i) <= yHi);
    for (const side of [band.filter((i) => cx(i) < midX), band.filter((i) => cx(i) >= midX)]) {
      if (side.length > 0) out.push(...splitBlocks(side, ext, hmed, texts, depth + 1, rules));
    }
    if (b < seps.length) out.push([seps[b]]);
  }
  return out;
}

function splitBlocks(
  idx: number[],
  ext: Extent[],
  hmed: number,
  texts: string[] | undefined,
  depth = 0,
  rules: OcrConfig["cols"] | undefined = undefined,
): number[][] {
  if (idx.length < 6 || depth > 12) return [idx];

  const vGaps = findGaps(
    idx.map((i) => [ext[i][0], ext[i][1]]),
    0.8 * hmed,
  );
  let bestCut: { width: number; left: number[]; right: number[] } | null = null;
  for (const [g0, g1] of vGaps) {
    const left = idx.filter((i) => ext[i][1] <= g0);
    const right = idx.filter((i) => ext[i][0] >= g1);
    const lcol = nextToGutter(left, ext, hmed, true);
    const rcol = nextToGutter(right, ext, hmed, false);
    if (
      isProse(lcol, ext, hmed, texts) &&
      isProse(rcol, ext, hmed, texts) &&
      !numberedAcross(lcol, rcol, ext, hmed, texts) &&
      !isListPair(lcol, rcol, ext, hmed, texts, rules) &&
      (!bestCut || g1 - g0 > bestCut.width)
    ) {
      bestCut = { width: g1 - g0, left, right };
    }
  }
  if (bestCut) {
    return [
      ...splitBlocks(bestCut.left, ext, hmed, texts, depth + 1, rules),
      ...splitBlocks(bestCut.right, ext, hmed, texts, depth + 1, rules),
    ];
  }

  const hGaps = findGaps(
    idx.map((i) => [ext[i][2], ext[i][3]]),
    0.8 * hmed,
  );
  if (hGaps.length === 0) {
    return bandedColumns(idx, ext, hmed, texts, depth, rules) ?? [idx];
  }
  let bestH = hGaps[0];
  for (const g of hGaps) {
    if (g[1] - g[0] > bestH[1] - bestH[0]) bestH = g;
  }
  const top = idx.filter((i) => ext[i][3] <= bestH[0]);
  const bottom = idx.filter((i) => ext[i][2] >= bestH[1]);
  return [
    ...splitBlocks(top, ext, hmed, texts, depth + 1, rules),
    ...splitBlocks(bottom, ext, hmed, texts, depth + 1, rules),
  ];
}

/** Group boxes into reading-order rows, column by column for prose pages. */
export function readingOrder(
  boxes: QuadBox[],
  angle: number | null = null,
  columns = true,
  texts?: string[],
  rules?: OcrConfig["cols"],
): number[][] {
  if (boxes.length === 0) return [];
  const aDeg = angle === null ? pageSkew(boxes) : angle;
  const a = (-aDeg * Math.PI) / 180;
  const ca = Math.cos(a);
  const sa = Math.sin(a);

  const ext: Extent[] = boxes.map((b) => {
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const [x, y] of b) {
      const rx = ca * x - sa * y;
      const ry = sa * x + ca * y;
      if (rx < minX) minX = rx;
      if (rx > maxX) maxX = rx;
      if (ry < minY) minY = ry;
      if (ry > maxY) maxY = ry;
    }
    return [minX, maxX, minY, maxY];
  });

  const hmed = lineHeight(boxes);
  const idx = boxes.map((_, i) => i);
  let blocks = columns ? splitBlocks(idx, ext, hmed, texts, 0, rules) : [idx];

  if (columns && a !== 0) {
    const flat: Extent[] = boxes.map((b) => [
      Math.min(...b.map((p) => p[0])),
      Math.max(...b.map((p) => p[0])),
      Math.min(...b.map((p) => p[1])),
      Math.max(...b.map((p) => p[1])),
    ]);
    const alt = splitBlocks(idx, flat, hmed, texts, 0, rules);
    if (alt.length > blocks.length) blocks = alt;
  }

  const cy = ext.map((e) => (e[2] + e[3]) / 2);
  const rx = ext.map((e) => (e[0] + e[1]) / 2);
  const hs = boxes.map((b) => Math.max(dist(b[0], b[3]), 1.0));
  const tol = 0.5 * hmed;
  const rows: number[][] = [];

  for (const blk of blocks) {
    const fullCand = blk.filter((i) => hs[i] >= 0.6 * hmed);
    const full = fullCand.length > 0 ? fullCand : blk.slice();
    const fullSet = new Set(full);
    const small = blk.filter((i) => !fullSet.has(i));

    const brows: number[][] = [];
    for (const i of full.slice().sort((p, q) => cy[p] - cy[q])) {
      if (brows.length > 0 && Math.abs(cy[i] - mean(brows[brows.length - 1].map((j) => cy[j]))) <= tol) {
        brows[brows.length - 1].push(i);
      } else {
        brows.push([i]);
      }
    }

    const centre = brows.map((r) => mean(r.map((j) => cy[j])));
    for (const i of small) {
      let bestR = -1;
      let bestD = Infinity;
      for (let r = 0; r < centre.length; r++) {
        const d = Math.abs(cy[i] - centre[r]);
        if (d < bestD) {
          bestD = d;
          bestR = r;
        }
      }
      if (bestR !== -1 && bestD <= tol + 0.5 * hs[i]) {
        brows[bestR].push(i);
      } else {
        brows.push([i]);
        centre.push(cy[i]);
      }
    }

    const order = brows.map((_, r) => r).sort((p, q) => centre[p] - centre[q]);
    for (const r of order) {
      rows.push(brows[r].slice().sort((p, q) => rx[p] - rx[q]));
    }
  }

  return rows;
}
