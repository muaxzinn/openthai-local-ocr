import { cropLine, deskewImage } from "./cropper";
import { applyDecimalComma, baseText, canonical, dropReason, extractDigits, fixScripts } from "./decoder";
import { detectBoxes, lineHeight, splitOne } from "./detector";
import { computeWords, joinRows, round2, round4, transformAndRoundQuad } from "./formatter";
import {
  clamp,
  dist,
  IDENTITY_MAT3,
  mat3Inv,
  mat3Mul,
  mean,
  median,
  rot90Image,
  rot90Matrix,
} from "./image-ops";
import { findFragments, isVerticalBox, pageSkew, readingOrder } from "./reading-order";
import { recognizeDetail, recognizeSimple } from "./recognizer";
import { applyRec2Selector, onlyNines, runJudge9Pass } from "./selector-judge";
import type {
  CharSpan,
  DroppedLineEntry,
  ExecutionProviderMode,
  ImageBuffer,
  LineEntry,
  Mat3,
  OcrConfig,
  OcrResult,
  QuadBox,
  RecResult,
  TensorRunner,
} from "./types";

/**
 * Full OpenThai 2.2 OCR Pipeline orchestrating all 9 modules.
 * Mirrors LineOCR.read() in vendor/openthai-ref/runtime/line_engine.py (lines 1042-1389).
 */

export interface PipelineModels {
  det: TensorRunner;
  rec: TensorRunner;
  rec2: TensorRunner | null;
  judge9: TensorRunner | null;
  chars: string[];
  config: OcrConfig;
  provider: ExecutionProviderMode;
}

interface PageState {
  rows: number[][];
  angle: number;
  rec: Map<number, { text: string; confidence: number }>;
  chars: Map<number, CharSpan[] | null>;
  boxes: QuadBox[];
}

export class LineOcrPipeline {
  private readonly models: PipelineModels;

  constructor(models: PipelineModels) {
    this.models = models;
  }

  get provider(): ExecutionProviderMode {
    return this.models.provider;
  }

  async read(
    image: ImageBuffer,
    onStage?: (stage: string) => void,
  ): Promise<OcrResult> {
    const cfg = this.models.config;
    const tStart = performance.now();
    let img = image;

    onStage?.("กำลังตรวจจับตำแหน่งข้อความ (Detection)...");
    const t0 = performance.now();
    let boxes = await detectBoxes(img, this.models.det, cfg.det);
    if (boxes.length === 0 && img.height <= 200 && img.width >= 1.5 * img.height) {
      boxes = [[[0, 0], [img.width - 1, 0], [img.width - 1, img.height - 1], [0, img.height - 1]]];
    }

    let rotation = 0;
    let skew = 0.0;
    let tf: Mat3 = [...IDENTITY_MAT3];

    if (cfg.ori.enabled) {
      const k = await this.detectSideways(img, boxes);
      if (k !== 0) {
        tf = mat3Mul(rot90Matrix(k, img.height, img.width), tf);
        img = rot90Image(img, k);
        boxes = await detectBoxes(img, this.models.det, cfg.det);
        rotation = k === -1 ? 90 : 270;
      }
      skew = pageSkew(boxes);
      if (Math.abs(skew) >= cfg.ori.deskew_above) {
        onStage?.(`กำลังปรับความเอียง (${skew.toFixed(1)}°)...`);
        const dk = deskewImage(img, skew);
        img = dk.image;
        tf = mat3Mul(dk.matrix, tf);
        boxes = await detectBoxes(img, this.models.det, cfg.det);
      }
    }
    const t1 = performance.now();

    onStage?.(`กำลังอ่านข้อความ (${boxes.length} บรรทัด)...`);
    let page = await this.readPage(img, boxes);

    if (cfg.ori.enabled && rotation === 0 && (await this.isUpsideDown(img, page))) {
      onStage?.("ตรวจพบภาพกลับหัว กำลังหมุน 180°...");
      tf = mat3Mul(rot90Matrix(2, img.height, img.width), tf);
      img = rot90Image(img, 2);
      rotation = 180;
      boxes = await detectBoxes(img, this.models.det, cfg.det);
      page = await this.readPage(img, boxes);
    }

    const frag = findFragments(page.boxes, page.rec);
    if (cfg.marks.enabled) {
      const absorbed = await this.attachMarks(img, page, frag);
      for (const j of absorbed) frag.add(j);
    }
    const t2 = performance.now();

    let judge9Ms = 0;
    let nineMap = new Map<number, { text: string; chars: CharSpan[] }>();
    if (this.models.judge9) {
      const tj0 = performance.now();
      onStage?.("กำลังตรวจสอบเลขไทย ๕ / ๙ (Judge9)...");
      nineMap = await runJudge9Pass(
        img,
        page.boxes,
        page.rec,
        page.chars,
        frag,
        this.models.judge9,
        cfg.judge9.threshold,
      );
      judge9Ms = performance.now() - tj0;
    }

    const back = mat3Inv(tf);
    const lines: LineEntry[] = [];
    const dropped: DroppedLineEntry[] = [];
    const rowTexts: string[] = [];
    const rowGeom: Array<[number, number] | null> = [];
    const hmed = page.boxes.length > 0 ? lineHeight(page.boxes) : 1.0;

    for (let ri = 0; ri < page.rows.length; ri++) {
      const row = page.rows[ri];
      const parts: string[] = [];
      for (const i of row) {
        const recItem = page.rec.get(i)!;
        let text = fixScripts(canonical(recItem.text));
        if (cfg.join.decimal_comma) text = applyDecimalComma(text);
        if (frag.has(i)) continue;

        const hratio = dist(page.boxes[i][0], page.boxes[i][3]) / hmed;
        const reason = dropReason(text, recItem.confidence, cfg.rec, hratio);
        const origBox = transformAndRoundQuad(back, page.boxes[i]);

        if (reason) {
          dropped.push({
            text,
            confidence: round4(recItem.confidence),
            row: ri,
            box: origBox,
            reason,
          });
          continue;
        }

        let chars = page.chars.get(i) ?? null;
        const j9 = nineMap.get(i);
        if (j9) {
          let newText = fixScripts(canonical(j9.text));
          if (cfg.join.decimal_comma) newText = applyDecimalComma(newText);
          if (onlyNines(text, newText)) {
            text = newText;
            chars = j9.chars;
          }
        }

        parts.push(text);
        const words = computeWords(chars, page.boxes[i], text, recItem.confidence).map((w) => ({
          text: w.text,
          confidence: w.confidence,
          box: transformAndRoundQuad(back, w.box),
        }));

        lines.push({
          text,
          confidence: round4(recItem.confidence),
          row: ri,
          box: origBox,
          words,
        });
      }

      if (parts.length > 0) {
        rowTexts.push(parts.join(" "));
        const ys: number[] = [];
        for (const j of row) {
          if (frag.has(j)) continue;
          for (const p of page.boxes[j]) ys.push(p[1]);
        }
        rowGeom.push(ys.length > 0 ? [Math.min(...ys), Math.max(...ys)] : null);
      }
    }

    const straightened = Math.abs(skew) >= cfg.ori.deskew_above ? skew : 0.0;
    const tEnd = performance.now();

    return {
      text: joinRows(rowTexts, rowGeom, hmed, cfg.join),
      lines,
      dropped,
      text_angle: round2(page.angle + straightened),
      rotation,
      dewarp: null,
      timing: {
        det_ms: round1(t1 - t0),
        rec_ms: round1(t2 - t1),
        judge9_ms: round1(judge9Ms),
        total_ms: round1(tEnd - tStart),
        n_lines: page.rec.size,
      },
      provider: this.models.provider,
    };
  }

  private async readBoxes(img: ImageBuffer, boxes: QuadBox[]): Promise<RecResult[]> {
    if (boxes.length === 0) return [];
    const raw = boxes.map((b) => cropLine(img, b, 0));
    const tall: number[] = [];
    for (let i = 0; i < raw.length; i++) {
      if (raw[i].height >= 1.5 * raw[i].width) tall.push(i);
    }
    const extra: ImageBuffer[] = [];
    for (const k of [1, -1]) {
      for (const n of tall) extra.push(rot90Image(raw[n], k));
    }

    const allRes = await recognizeDetail(
      raw.concat(extra),
      this.models.rec,
      this.models.chars,
      this.models.config.rec,
    );
    let out = allRes.slice(0, raw.length);

    for (let j = 0; j < tall.length; j++) {
      const n = tall[j];
      const alt1 = allRes[raw.length + j];
      const alt2 = allRes[raw.length + tall.length + j];
      for (const alt of [alt1, alt2]) {
        if (alt.confidence > out[n].confidence) {
          out[n] = { text: alt.text, confidence: alt.confidence, chars: null };
        }
      }
    }

    if (this.models.rec2) {
      out = await applyRec2Selector(raw, out, this.models.rec2, this.models.chars, this.models.config);
    }
    return out;
  }

  private async readPage(img: ImageBuffer, boxes: QuadBox[]): Promise<PageState> {
    const cfg = this.models.config;
    const groups = boxes.map((b) => splitOne(img, b, cfg.det.split_gap));
    const changed = boxes.map((b, i) => groups[i].length > 1 || groups[i][0] !== b);
    const pieces = groups.flat();
    const whole = boxes.filter((_, i) => changed[i]);

    const res = await this.readBoxes(img, pieces.concat(whole));
    const finalBoxes: QuadBox[] = [];
    const out: RecResult[] = [];
    let k = 0;
    let e = pieces.length;

    for (let i = 0; i < boxes.length; i++) {
      const g = groups[i];
      const r = res.slice(k, k + g.length);
      k += g.length;
      if (changed[i]) {
        const alt = res[e++];
        const nPieces = r.reduce((acc, x) => acc + x.text.replaceAll(" ", "").length, 0);
        const minConf = Math.min(...r.map((x) => x.confidence));
        if (minConf < cfg.rec.drop_below || nPieces < 0.9 * alt.text.replaceAll(" ", "").length) {
          finalBoxes.push(boxes[i]);
          out.push(alt);
          continue;
        }
      }
      finalBoxes.push(...g);
      out.push(...r);
    }

    const angle = pageSkew(finalBoxes);
    const rows = readingOrder(
      finalBoxes,
      angle,
      true,
      out.map((x) => x.text),
      cfg.cols,
    );
    const recMap = new Map<number, { text: string; confidence: number }>();
    const charsMap = new Map<number, CharSpan[] | null>();
    for (let i = 0; i < out.length; i++) {
      recMap.set(i, { text: out[i].text, confidence: out[i].confidence });
      charsMap.set(i, out[i].chars);
    }
    return { rows, angle, rec: recMap, chars: charsMap, boxes: finalBoxes };
  }

  private async detectSideways(img: ImageBuffer, boxes: QuadBox[]): Promise<-1 | 0 | 1> {
    const votes = boxes.map((b) => isVerticalBox(b, 2.0));
    const vert = boxes.filter((_, i) => votes[i] === 1);
    const horizCount = votes.filter((v) => v === -1).length;
    if (vert.length < 3 || vert.length <= horizCount) return 0;

    vert.sort((a, b) => dist(b[0], b[3]) - dist(a[0], a[3]));
    const sample = vert.slice(0, this.models.config.ori.sample).map((b) => cropLine(img, b, 0));
    const ccwCrops = sample.map((c) => rot90Image(c, 1));
    const cwCrops = sample.map((c) => rot90Image(c, -1));
    const res = await recognizeSimple(
      ccwCrops.concat(cwCrops),
      this.models.rec,
      this.models.chars,
      this.models.config.rec,
    );
    let ccw = 0;
    let cw = 0;
    for (let i = 0; i < sample.length; i++) {
      ccw += res[i].confidence;
      cw += res[sample.length + i].confidence;
    }
    return ccw > cw ? 1 : -1;
  }

  private async isUpsideDown(img: ImageBuffer, page: PageState): Promise<boolean> {
    const oc = this.models.config.ori;
    const confs: number[] = [];
    for (const item of page.rec.values()) {
      if (item.text.length >= 2) confs.push(item.confidence);
    }
    if (confs.length < 3 || median(confs) >= oc.flip_below) return false;

    const idx = Array.from(page.rec.keys())
      .filter((i) => isVerticalBox(page.boxes[i], 2.0) === -1)
      .sort((a, b) => dist(page.boxes[b][0], page.boxes[b][1]) - dist(page.boxes[a][0], page.boxes[a][1]))
      .slice(0, oc.sample);
    if (idx.length < 3) return false;

    const up = mean(idx.map((i) => page.rec.get(i)!.confidence));
    const flipped = idx.map((i) => rot90Image(cropLine(img, page.boxes[i], 0), 2));
    const res = await recognizeSimple(flipped, this.models.rec, this.models.chars, this.models.config.rec);
    return mean(res.map((r) => r.confidence)) > up + oc.flip_margin;
  }

  private async attachMarks(img: ImageBuffer, page: PageState, frag: Set<number>): Promise<Set<number>> {
    const mc = this.models.config.marks;
    const rc = this.models.config.rec;
    const boxes = page.boxes;
    const n = boxes.length;
    if (n === 0) return new Set();

    const hmedAll = lineHeight(boxes);
    const junk = boxes.map((b, i) => {
      if (frag.has(i)) return true;
      const item = page.rec.get(i)!;
      const hratio = dist(b[0], b[3]) / hmedAll;
      return dropReason(fixScripts(canonical(item.text)), item.confidence, rc, hratio) !== null;
    });
    if (!junk.some(Boolean) || junk.every(Boolean)) return new Set();

    const keptBoxes = boxes.filter((_, i) => !junk[i]);
    const hmed = lineHeight(keptBoxes);

    type Frame = { o: [number, number]; u: [number, number]; v: [number, number]; wa: number; ha: number };
    const frames = new Map<number, Frame>();
    for (let a = 0; a < n; a++) {
      if (junk[a]) continue;
      const b = boxes[a];
      const wa = dist(b[1], b[0]);
      const ha = dist(b[3], b[0]);
      if (wa >= 1 && ha >= 0.5 * hmed) {
        frames.set(a, {
          o: b[0],
          u: [(b[1][0] - b[0][0]) / wa, (b[1][1] - b[0][1]) / wa],
          v: [(b[3][0] - b[0][0]) / ha, (b[3][1] - b[0][1]) / ha],
          wa,
          ha,
        });
      }
    }
    if (frames.size === 0) return new Set();

    const proj = (f: Frame, box: QuadBox): [number, number, number, number] => {
      let s0 = Infinity;
      let s1 = -Infinity;
      let t0 = Infinity;
      let t1 = -Infinity;
      for (const p of box) {
        const dx = p[0] - f.o[0];
        const dy = p[1] - f.o[1];
        const s = dx * f.u[0] + dy * f.u[1];
        const t = dx * f.v[0] + dy * f.v[1];
        if (s < s0) s0 = s;
        if (s > s1) s1 = s;
        if (t < t0) t0 = t;
        if (t > t1) t1 = t;
      }
      return [s0, s1, t0, t1];
    };

    const reach = new Map<number, [number, number]>();
    for (const a of frames.keys()) reach.set(a, [0, 0]);
    const owner = new Map<number, number>();

    for (let j = 0; j < n; j++) {
      if (!junk[j]) continue;
      let best: { gap: number; side: 0 | 1; a: number; ext: number } | null = null;
      for (const [a, f] of frames.entries()) {
        const [s0, s1, t0, t1] = proj(f, boxes[j]);
        if (t1 - t0 > mc.max_height * f.ha || Math.min(s1, f.wa) - Math.max(s0, 0) < 0.5 * (s1 - s0)) {
          continue;
        }
        let gap: number;
        let side: 0 | 1;
        let ext: number;
        if (t1 <= 0.5 * f.ha) {
          gap = Math.max(0, -t1);
          side = 0;
          ext = -t0;
        } else if (t0 >= 0.5 * f.ha) {
          gap = Math.max(0, t0 - f.ha);
          side = 1;
          ext = t1 - f.ha;
        } else {
          continue;
        }
        if (gap > mc.max_gap * f.ha || ext > mc.max_ext * f.ha) continue;
        if (!best || gap < best.gap || (gap === best.gap && side < best.side)) {
          best = { gap, side, a, ext };
        }
      }
      if (best) {
        owner.set(j, best.a);
        const r = reach.get(best.a)!;
        r[best.side] = Math.max(r[best.side], best.ext);
      }
    }
    if (owner.size === 0) return new Set();

    let floating = false;
    for (const side of [0, 1] as const) {
      const lifted = Array.from(frames.keys()).filter((a) => reach.get(a)![side] > 0);
      if (lifted.length < Math.max(mc.page_min, mc.page_share * frames.size)) continue;
      floating = true;
      const typ = median(lifted.map((a) => reach.get(a)![side] / frames.get(a)!.ha));
      for (const [a, fa] of frames.entries()) {
        if (reach.get(a)![side] > 0) continue;
        let room = typ * fa.ha;
        for (const b of frames.keys()) {
          if (b === a) continue;
          const [s0, s1, t0, t1] = proj(fa, boxes[b]);
          if (Math.min(s1, fa.wa) - Math.max(s0, 0) <= 0) continue;
          if (side === 0 && t1 <= 0.5 * fa.ha) room = Math.min(room, Math.max(0, -t1 * 0.9));
          else if (side === 1 && t0 >= 0.5 * fa.ha) room = Math.min(room, Math.max(0, (t0 - fa.ha) * 0.9));
        }
        reach.get(a)![side] = room;
      }
    }

    const grown: number[] = [];
    const newBoxes: QuadBox[] = [];
    for (const [a, fa] of frames.entries()) {
      const [up, down] = reach.get(a)!;
      if (up <= 0 && down <= 0) continue;
      const b: QuadBox = boxes[a].map((p) => [p[0], p[1]]) as QuadBox;
      if (up > 0) {
        const d = up + mc.margin * fa.ha;
        b[0] = [b[0][0] - fa.v[0] * d, b[0][1] - fa.v[1] * d];
        b[1] = [b[1][0] - fa.v[0] * d, b[1][1] - fa.v[1] * d];
      }
      if (down > 0) {
        const d = down + mc.margin * fa.ha;
        b[2] = [b[2][0] + fa.v[0] * d, b[2][1] + fa.v[1] * d];
        b[3] = [b[3][0] + fa.v[0] * d, b[3][1] + fa.v[1] * d];
      }
      for (let i = 0; i < 4; i++) {
        b[i] = [clamp(b[i][0], 0, img.width - 1), clamp(b[i][1], 0, img.height - 1)];
      }
      grown.push(a);
      newBoxes.push(b);
    }

    const done = new Set<number>();
    if (newBoxes.length > 0) {
      const reread = await this.readBoxes(img, newBoxes);
      for (let i = 0; i < grown.length; i++) {
        const a = grown[i];
        const r = reread[i];
        const newText = fixScripts(canonical(r.text));
        if (dropReason(newText, r.confidence, rc) !== null) continue;
        const oldText = fixScripts(canonical(page.rec.get(a)!.text));
        if (
          mc.keep_base &&
          (floating ? extractDigits(newText) !== extractDigits(oldText) : baseText(newText) !== baseText(oldText))
        ) {
          continue;
        }
        boxes[a] = newBoxes[i];
        page.rec.set(a, { text: r.text, confidence: r.confidence });
        page.chars.set(a, r.chars);
        done.add(a);
      }
    }

    const absorbed = new Set<number>();
    for (const [j, a] of owner.entries()) {
      if (done.has(a)) absorbed.add(j);
    }
    return absorbed;
  }
}

function round1(v: number): number {
  return Math.round(v * 10) / 10;
}
