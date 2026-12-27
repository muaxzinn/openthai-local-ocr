import { cropLine } from "./cropper";
import { bgrToGray, clamp, dist, median } from "./image-ops";
import { flattenGray, prepareDetectorInput } from "./preprocessor";
import type { ImageBuffer, OcrConfig, Point2D, QuadBox, TensorRunner } from "./types";

/**
 * Module 3: TextDetector
 * Exact port of:
 * - order_points() (line_engine.py L235-239)
 * - _mini_box() (line_engine.py L242-244)
 * - _box_score() (line_engine.py L247-254)
 * - _unclip() (line_engine.py L257-265)
 * - line_height() (line_engine.py L282-289)
 * - split_one() (line_engine.py L344-377)
 * - LineOCR.detect() / _detect_at() (line_engine.py L898-960)
 */

/** Order 4 corner points -> top-left, top-right, bottom-right, bottom-left. */
export function orderPoints(pts: Point2D[]): QuadBox {
  const byX = pts.slice().sort((a, b) => a[0] - b[0]);
  const left = byX.slice(0, 2).sort((a, b) => a[1] - b[1]);
  const right = byX.slice(2, 4).sort((a, b) => a[1] - b[1]);
  return [left[0], right[0], right[1], left[1]];
}

export function polygonArea(poly: Point2D[]): number {
  let area = 0;
  const n = poly.length;
  for (let i = 0; i < n; i++) {
    const [x1, y1] = poly[i];
    const [x2, y2] = poly[(i + 1) % n];
    area += x1 * y2 - x2 * y1;
  }
  return Math.abs(area) * 0.5;
}

export function polygonPerimeter(poly: Point2D[]): number {
  let len = 0;
  const n = poly.length;
  for (let i = 0; i < n; i++) {
    len += dist(poly[i], poly[(i + 1) % n]);
  }
  return len;
}

/** Andrew's monotone chain convex hull (CCW). */
export function convexHull(points: Point2D[]): Point2D[] {
  if (points.length <= 2) return points.slice();
  const pts = points.slice().sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  const cross = (o: Point2D, a: Point2D, b: Point2D) =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);

  const lower: Point2D[] = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper: Point2D[] = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

/** Minimum-area bounding rectangle via edge-aligned hull projections (exact equivalent of cv2.minAreaRect). */
export function miniBox(points: Point2D[]): { box: QuadBox; minSide: number } {
  if (points.length === 0) {
    return { box: [[0, 0], [0, 0], [0, 0], [0, 0]], minSide: 0 };
  }
  const hull = convexHull(points);
  if (hull.length === 1) {
    const p = hull[0];
    return { box: [p, p, p, p], minSide: 0 };
  }
  if (hull.length === 2) {
    const [p0, p1] = hull;
    return { box: orderPoints([p0, p1, p1, p0]), minSide: 0 };
  }

  let bestArea = Infinity;
  let bestCorners: Point2D[] = [];
  let bestMinSide = 0;

  for (let i = 0; i < hull.length; i++) {
    const a = hull[i];
    const b = hull[(i + 1) % hull.length];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const len = Math.hypot(dx, dy);
    if (len < 1e-9) continue;
    const ux = dx / len;
    const uy = dy / len;
    const vx = -uy;
    const vy = ux;

    let minU = Infinity;
    let maxU = -Infinity;
    let minV = Infinity;
    let maxV = -Infinity;

    for (let j = 0; j < hull.length; j++) {
      const p = hull[j];
      const u = p[0] * ux + p[1] * uy;
      const v = p[0] * vx + p[1] * vy;
      if (u < minU) minU = u;
      if (u > maxU) maxU = u;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }

    const w = maxU - minU;
    const h = maxV - minV;
    const area = w * h;
    if (area < bestArea) {
      bestArea = area;
      bestMinSide = Math.min(w, h);
      bestCorners = [
        [minU * ux + minV * vx, minU * uy + minV * vy],
        [maxU * ux + minV * vx, maxU * uy + minV * vy],
        [maxU * ux + maxV * vx, maxU * uy + maxV * vy],
        [minU * ux + maxV * vx, minU * uy + maxV * vy],
      ];
    }
  }

  return {
    box: orderPoints(bestCorners),
    minSide: bestMinSide,
  };
}

/**
 * Outward offset of a convex quad (TL, TR, BR, BL) by `d = area * ratio / perimeter`.
 * For a rectangle/quad rotated at any angle, outward normal edge offsetting matches
 * PyclipperOffset's expanded bounding box cleanly when followed by miniBox().
 */
export function unclipQuad(box: QuadBox, ratio: number): Point2D[] | null {
  const area = polygonArea(box);
  const length = polygonPerimeter(box);
  if (length <= 1e-9) return null;
  const d = (area * ratio) / length;

  // Ensure CCW orientation for outward normals
  const signedArea =
    (box[0][0] * box[1][1] - box[1][0] * box[0][1]) +
    (box[1][0] * box[2][1] - box[2][0] * box[1][1]) +
    (box[2][0] * box[3][1] - box[3][0] * box[2][1]) +
    (box[3][0] * box[0][1] - box[0][0] * box[3][1]);
  const poly: Point2D[] = signedArea < 0 ? [box[0], box[3], box[2], box[1]] : box.slice();

  // Emit rounded-join arc samples around each vertex matching pyclipper.JT_ROUND
  const out: Point2D[] = [];
  const n = poly.length;
  for (let i = 0; i < n; i++) {
    const prev = poly[(i - 1 + n) % n];
    const curr = poly[i];
    const next = poly[(i + 1) % n];

    const dx1 = curr[0] - prev[0];
    const dy1 = curr[1] - prev[1];
    const l1 = Math.hypot(dx1, dy1) || 1;
    // Right-hand outward normal for CCW edge in standard math (or left-hand in Y-down screen space)
    const nx1 = dy1 / l1;
    const ny1 = -dx1 / l1;

    const dx2 = next[0] - curr[0];
    const dy2 = next[1] - curr[1];
    const l2 = Math.hypot(dx2, dy2) || 1;
    const nx2 = dy2 / l2;
    const ny2 = -dx2 / l2;

    const a1 = Math.atan2(ny1, nx1);
    let a2 = Math.atan2(ny2, nx2);
    let diff = a2 - a1;
    while (diff > Math.PI) diff -= 2 * Math.PI;
    while (diff < -Math.PI) diff += 2 * Math.PI;

    const steps = Math.max(2, Math.ceil(Math.abs(diff) / (Math.PI / 8)));
    for (let s = 0; s <= steps; s++) {
      const ang = a1 + (diff * s) / steps;
      out.push([curr[0] + Math.cos(ang) * d, curr[1] + Math.sin(ang) * d]);
    }
  }
  return out;
}

/**
 * Mean probability inside a quad mask on the detector probability map.
 * Exact port of _box_score() (line_engine.py L247-254).
 */
export function boxScore(prob: Float32Array, pw: number, ph: number, box: QuadBox): number {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < 4; i++) {
    if (box[i][0] < minX) minX = box[i][0];
    if (box[i][0] > maxX) maxX = box[i][0];
    if (box[i][1] < minY) minY = box[i][1];
    if (box[i][1] > maxY) maxY = box[i][1];
  }
  const x0 = clamp(Math.floor(minX), 0, pw - 1);
  const x1 = clamp(Math.ceil(maxX), 0, pw - 1);
  const y0 = clamp(Math.floor(minY), 0, ph - 1);
  const y1 = clamp(Math.ceil(maxY), 0, ph - 1);

  let sum = 0;
  let count = 0;
  // Half-plane / ray-casting point-in-quad
  for (let y = y0; y <= y1; y++) {
    const row = y * pw;
    for (let x = x0; x <= x1; x++) {
      let inside = false;
      for (let i = 0, j = 3; i < 4; j = i++) {
        const xi = box[i][0];
        const yi = box[i][1];
        const xj = box[j][0];
        const yj = box[j][1];
        const intersect = yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-12) + xi;
        if (intersect) inside = !inside;
      }
      if (inside) {
        sum += prob[row + x];
        count += 1;
      }
    }
  }
  return count > 0 ? sum / count : 0;
}

/**
 * Extract boundary pixel clouds for every 4/8-connected foreground component in a binary bitmap.
 * Equivalent to cv2.findContours(bitmap, RETR_LIST, CHAIN_APPROX_SIMPLE) for minAreaRect extraction.
 */
export function extractComponentContours(bitmap: Uint8Array, w: number, h: number, maxComponents = 3000): Point2D[][] {
  const visited = new Uint8Array(w * h);
  const components: Point2D[][] = [];
  const stack: number[] = [];

  for (let sy = 0; sy < h && components.length < maxComponents; sy++) {
    const rowOff = sy * w;
    for (let sx = 0; sx < w && components.length < maxComponents; sx++) {
      const startIdx = rowOff + sx;
      if (bitmap[startIdx] === 0 || visited[startIdx]) continue;

      const boundary: Point2D[] = [];
      stack.length = 0;
      stack.push(startIdx);
      visited[startIdx] = 1;

      while (stack.length > 0) {
        const idx = stack.pop()!;
        const x = idx % w;
        const y = (idx - x) / w;

        // Check if pixel is on the boundary (at least one 4-neighbor is 0 or out of bounds)
        const isBoundary =
          x === 0 ||
          y === 0 ||
          x === w - 1 ||
          y === h - 1 ||
          bitmap[idx - 1] === 0 ||
          bitmap[idx + 1] === 0 ||
          bitmap[idx - w] === 0 ||
          bitmap[idx + w] === 0;
        if (isBoundary) {
          boundary.push([x, y]);
        }

        // 8-connectivity flood fill (matches OpenCV findContours connectivity)
        for (let dy = -1; dy <= 1; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= h) continue;
          const nRow = ny * w;
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nx = x + dx;
            if (nx < 0 || nx >= w) continue;
            const nIdx = nRow + nx;
            if (bitmap[nIdx] && !visited[nIdx]) {
              visited[nIdx] = 1;
              stack.push(nIdx);
            }
          }
        }
      }

      if (boundary.length >= 2) {
        components.push(boundary);
      }
    }
  }

  return components;
}

/** Typical text-line height: median over line-shaped boxes (width >= 2 * height). */
export function lineHeight(boxes: QuadBox[]): number {
  if (boxes.length === 0) return 1.0;
  const hs = boxes.map((b) => Math.max(dist(b[0], b[3]), 1.0));
  const lines = hs.filter((h, i) => dist(boxes[i][0], boxes[i][1]) >= 2 * h);
  return median(lines.length >= 3 ? lines : hs);
}

/**
 * Cut a line box at blank stretches >= ratio * its height, and trim blank ends.
 * Exact port of split_one() (line_engine.py L344-377).
 */
export function splitOne(img: ImageBuffer, b: QuadBox, ratio: number): QuadBox[] {
  if (!ratio) return [b];
  const c = cropLine(img, b, 0);
  const h = c.height;
  const w = c.width;
  if (w < 4 * h || h < 4) return [b];

  const g = c.channels === 3 ? bgrToGray(c) : c;
  const flat = flattenGray(g);

  const segs: Array<[number, number]> = [];
  let start: number | null = null;
  let blank = 0;

  for (let x = 0; x < w; x++) {
    let hasInk = false;
    for (let y = 0; y < h; y++) {
      if (flat.data[y * w + x] < 128) {
        hasInk = true;
        break;
      }
    }
    if (hasInk) {
      if (start === null) {
        start = x;
      } else if (blank >= ratio * h) {
        segs.push([start, x - blank]);
        start = x;
      }
      blank = 0;
    } else if (start !== null) {
      blank += 1;
    }
  }
  if (start !== null) {
    segs.push([start, w - blank]);
  }

  if (
    segs.length === 0 ||
    (segs.length === 1 && segs[0][0] < ratio * h && w - segs[0][1] < ratio * h)
  ) {
    return [b];
  }

  const topDx = b[1][0] - b[0][0];
  const topDy = b[1][1] - b[0][1];
  const botDx = b[2][0] - b[3][0];
  const botDy = b[2][1] - b[3][1];
  const pad = 0.15 * h;

  return segs.map(([x0, x1]) => {
    const t0 = Math.max(0.0, (x0 - pad) / w);
    const t1 = Math.min(1.0, (x1 + pad) / w);
    return [
      [b[0][0] + t0 * topDx, b[0][1] + t0 * topDy],
      [b[0][0] + t1 * topDx, b[0][1] + t1 * topDy],
      [b[3][0] + t1 * botDx, b[3][1] + t1 * botDy],
      [b[3][0] + t0 * botDx, b[3][1] + t0 * botDy],
    ];
  });
}

async function detectAt(
  img: ImageBuffer,
  detModel: TensorRunner,
  cfg: OcrConfig["det"],
  limit: number,
): Promise<QuadBox[]> {
  const prep = prepareDetectorInput(img, limit);
  const out = await detModel.runFloat32(prep.tensor, prep.dims);
  const ph = out.dims[2];
  const pw = out.dims[3];
  const prob = out.data;

  const bitmap = new Uint8Array(pw * ph);
  for (let i = 0; i < pw * ph; i++) {
    bitmap[i] = prob[i] > cfg.thresh ? 1 : 0;
  }

  const contours = extractComponentContours(bitmap, pw, ph, Math.floor(cfg.max_candidates));
  const sx = prep.paddedW / pw;
  const sy = prep.paddedH / ph;
  const boxes: QuadBox[] = [];

  for (const cnt of contours) {
    const first = miniBox(cnt);
    if (first.minSide < cfg.min_size) continue;
    if (boxScore(prob, pw, ph, first.box) < cfg.box_thresh) continue;
    const core = first.minSide;
    const big = unclipQuad(first.box, cfg.unclip);
    if (!big) continue;
    const second = miniBox(big);
    if (second.minSide < cfg.min_size + 2) continue;

    let grow = 0;
    if (cfg.short_pad && dist(second.box[0], second.box[1]) >= dist(second.box[0], second.box[3])) {
      grow = Math.max(0.0, cfg.short_pad * (1 + cfg.unclip) * core - second.minSide) / 2;
    }

    const mapped: QuadBox = second.box.map(([px, py]) => [
      clamp(px * sx - prep.pad, 0, prep.origW - 1),
      clamp(py * sy - prep.pad, 0, prep.origH - 1),
    ]) as QuadBox;

    if (grow > 0) {
      const vx = mapped[3][0] - mapped[0][0];
      const vy = mapped[3][1] - mapped[0][1];
      const vn = Math.max(Math.hypot(vx, vy), 1e-6);
      const ux = (vx / vn) * grow * sy;
      const uy = (vy / vn) * grow * sy;
      mapped[0] = [clamp(mapped[0][0] - ux, 0, prep.origW - 1), clamp(mapped[0][1] - uy, 0, prep.origH - 1)];
      mapped[1] = [clamp(mapped[1][0] - ux, 0, prep.origW - 1), clamp(mapped[1][1] - uy, 0, prep.origH - 1)];
      mapped[2] = [clamp(mapped[2][0] + ux, 0, prep.origW - 1), clamp(mapped[2][1] + uy, 0, prep.origH - 1)];
      mapped[3] = [clamp(mapped[3][0] + ux, 0, prep.origW - 1), clamp(mapped[3][1] + uy, 0, prep.origH - 1)];
    }

    if (cfg.v_pad) {
      const hh = (Math.max(dist(mapped[0], mapped[3]), 1.0) * cfg.v_pad) / 2;
      mapped[0] = [mapped[0][0], clamp(mapped[0][1] - hh, 0, prep.origH - 1)];
      mapped[1] = [mapped[1][0], clamp(mapped[1][1] - hh, 0, prep.origH - 1)];
      mapped[2] = [mapped[2][0], clamp(mapped[2][1] + hh, 0, prep.origH - 1)];
      mapped[3] = [mapped[3][0], clamp(mapped[3][1] + hh, 0, prep.origH - 1)];
    }

    const xs = mapped.map((p) => p[0]);
    const ys = mapped.map((p) => p[1]);
    if (Math.max(...xs) - Math.min(...xs) >= 2 && Math.max(...ys) - Math.min(...ys) >= 2) {
      boxes.push(mapped);
    }
  }

  return boxes;
}

/** Run detector with optional high-DPI rescan (mirrors LineOCR.detect()). */
export async function detectBoxes(
  img: ImageBuffer,
  detModel: TensorRunner,
  cfg: OcrConfig["det"],
): Promise<QuadBox[]> {
  let boxes = await detectAt(img, detModel, cfg, cfg.limit);
  if (cfg.rescan_below && cfg.limit && boxes.length > 0) {
    const H0 = img.height;
    const W0 = img.width;
    const pad = Math.max(8, Math.floor(0.05 * Math.min(H0, W0)));
    const s = Math.min(cfg.limit / Math.max(H0 + 2 * pad, W0 + 2 * pad), 4.0);
    const hdet = lineHeight(boxes) * s;
    if (s < 1.0 && hdet < cfg.rescan_below) {
      const limit = Math.min(cfg.rescan_max, (cfg.limit * cfg.rescan_target) / Math.max(hdet, 1.0));
      if (limit > cfg.limit * 1.15) {
        boxes = await detectAt(img, detModel, cfg, limit);
      }
    }
  }
  return boxes;
}
