import {
  bgrToGray,
  clamp,
  dist,
  getPerspectiveTransform,
  median,
  pyRound,
  resizeArea,
  resizeBilinear,
  rot90Image,
  warpPerspectiveCubic,
} from "./image-ops";
import type { ImageBuffer, Mat3, QuadBox } from "./types";

/**
 * Module 4: TextCropper
 * Exact port of:
 * - crop_line() (line_engine.py L268-279)
 * - _deskew() (line_engine.py L454-466)
 * - _nine_window() (line_engine.py L782-793)
 */

export function cropLine(img: ImageBuffer, box: QuadBox, turn = 1): ImageBuffer {
  const w = Math.max(1, Math.floor(Math.max(dist(box[0], box[1]), dist(box[2], box[3]))));
  const h = Math.max(1, Math.floor(Math.max(dist(box[0], box[3]), dist(box[1], box[2]))));
  const dst: QuadBox = [[0, 0], [w, 0], [w, h], [0, h]];
  const M = getPerspectiveTransform(box, dst);
  let out = warpPerspectiveCubic(img, M, w, h);
  if (turn && h / w >= 1.5) {
    out = rot90Image(out, turn);
  }
  return out;
}

/** Rotate page so lines leaning by `angle` degrees run level; canvas grows to fit. */
export function deskewImage(img: ImageBuffer, angleDeg: number): { image: ImageBuffer; matrix: Mat3 } {
  const { width: W, height: H, channels: c, data } = img;
  // OpenCV getRotationMatrix2D uses counter-clockwise positive angles in screen coords
  const rad = (angleDeg * Math.PI) / 180;
  const alpha = Math.cos(rad);
  const beta = Math.sin(rad);
  const cx = W / 2;
  const cy = H / 2;

  let m02 = (1 - alpha) * cx - beta * cy;
  let m12 = beta * cx + (1 - alpha) * cy;

  const absC = Math.abs(alpha);
  const absS = Math.abs(beta);
  const nW = Math.max(1, pyRound(H * absS + W * absC));
  const nH = Math.max(1, pyRound(H * absC + W * absS));

  m02 += nW / 2 - W / 2;
  m12 += nH / 2 - H / 2;

  const mat: Mat3 = [alpha, beta, m02, -beta, alpha, m12, 0, 0, 1];

  // Median border fill colour
  const fill = [255, 255, 255];
  for (let ch = 0; ch < c; ch++) {
    const samples: number[] = [];
    for (let x = 0; x < W; x++) {
      samples.push(data[x * c + ch]);
      samples.push(data[((H - 1) * W + x) * c + ch]);
    }
    for (let y = 0; y < H; y++) {
      samples.push(data[y * W * c + ch]);
      samples.push(data[(y * W + (W - 1)) * c + ch]);
    }
    fill[ch] = Math.floor(median(samples));
  }

  // Inverse mapping for affine warp (bilinear for speed + clean edges)
  const out = new Uint8Array(nW * nH * c);
  for (let y = 0; y < nH; y++) {
    for (let x = 0; x < nW; x++) {
      const tx = x - m02;
      const ty = y - m12;
      const sx = alpha * tx - beta * ty;
      const sy = beta * tx + alpha * ty;
      const dstIdx = (y * nW + x) * c;
      if (sx < 0 || sy < 0 || sx > W - 1 || sy > H - 1) {
        for (let ch = 0; ch < c; ch++) out[dstIdx + ch] = fill[ch];
        continue;
      }
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const x1 = Math.min(x0 + 1, W - 1);
      const y1 = Math.min(y0 + 1, H - 1);
      const wx = sx - x0;
      const wy = sy - y0;
      const p00 = (y0 * W + x0) * c;
      const p01 = (y0 * W + x1) * c;
      const p10 = (y1 * W + x0) * c;
      const p11 = (y1 * W + x1) * c;
      for (let ch = 0; ch < c; ch++) {
        const top = data[p00 + ch] * (1 - wx) + data[p01 + ch] * wx;
        const bot = data[p10 + ch] * (1 - wx) + data[p11 + ch] * wx;
        out[dstIdx + ch] = clamp(Math.round(top * (1 - wy) + bot * wy), 0, 255);
      }
    }
  }

  return {
    image: { width: nW, height: nH, channels: c, data: out },
    matrix: mat,
  };
}

/**
 * 48x80 grayscale window centred on a character spanning x0..x1 (shares of line width).
 * Exact port of _nine_window() from line_engine.py L782-793.
 */
export function nineWindow(line: ImageBuffer, x0: number, x1: number): ImageBuffer {
  const g = line.channels === 3 ? bgrToGray(line) : line;
  const h = g.height;
  const w = g.width;
  const cx = ((x0 + x1) / 2) * w;
  const half = (2.0 * h) / 2;
  const a = pyRound(cx - half);
  const b = pyRound(cx + half);
  const cropW = Math.max(1, b - a);
  const slice = new Uint8Array(h * cropW);

  for (let y = 0; y < h; y++) {
    const srcRow = y * w;
    const dstRow = y * cropW;
    for (let x = 0; x < cropW; x++) {
      // BORDER_REPLICATE
      const sx = clamp(a + x, 0, w - 1);
      slice[dstRow + x] = g.data[srcRow + sx];
    }
  }

  const slicedImg: ImageBuffer = { width: cropW, height: h, channels: 1, data: slice };
  const resized = h > 48 ? resizeArea(slicedImg, 96, 48) : resizeBilinear(slicedImg, 96, 48);

  // Center crop [:, 8:88] -> 48x80
  const out = new Uint8Array(48 * 80);
  for (let y = 0; y < 48; y++) {
    const srcStart = y * 96 + 8;
    out.set(resized.data.subarray(srcStart, srcStart + 80), y * 80);
  }
  return { width: 80, height: 48, channels: 1, data: out };
}
