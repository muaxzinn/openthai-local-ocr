import type { ImageBuffer, Mat3, Point2D, QuadBox } from "./types";

export const IDENTITY_MAT3: Mat3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];

export function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/** Python-like round-to-nearest-even (banker's rounding) for tighter parity with NumPy/OpenCV. */
export function pyRound(x: number): number {
  const f = Math.floor(x);
  const diff = x - f;
  if (diff < 0.5) return f;
  if (diff > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}

export function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = values.slice().sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 === 1 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

export function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < values.length; i++) sum += values[i];
  return sum / values.length;
}

export function dist(a: Point2D, b: Point2D): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

export function mat3Mul(a: Mat3, b: Mat3): Mat3 {
  return [
    a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
    a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
    a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
    a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
    a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
    a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
    a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
    a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
    a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
  ];
}

export function mat3Inv(m: Mat3): Mat3 {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return [...IDENTITY_MAT3];
  const inv = 1 / det;
  return [A * inv, D * inv, G * inv, B * inv, E * inv, H * inv, C * inv, F * inv, I * inv];
}

export function applyMat3ToQuad(m: Mat3, box: QuadBox): QuadBox {
  const transform = (p: Point2D): Point2D => {
    const w = m[6] * p[0] + m[7] * p[1] + m[8];
    const inv = Math.abs(w) > 1e-12 ? 1 / w : 1;
    return [
      (m[0] * p[0] + m[1] * p[1] + m[2]) * inv,
      (m[3] * p[0] + m[4] * p[1] + m[5]) * inv,
    ];
  };
  return [transform(box[0]), transform(box[1]), transform(box[2]), transform(box[3])];
}

/** 3x3 coordinate matrix matching np.rot90(img, k) from line_engine.py L444-451. */
export function rot90Matrix(k: number, height: number, width: number): Mat3 {
  if (k === 1) {
    // counter-clockwise
    return [0, 1, 0, -1, 0, width - 1, 0, 0, 1];
  }
  if (k === -1) {
    // clockwise
    return [0, -1, height - 1, 1, 0, 0, 0, 0, 1];
  }
  // 180 degrees
  return [-1, 0, width - 1, 0, -1, height - 1, 0, 0, 1];
}

/** Rotate ImageBuffer by k * 90 degrees counter-clockwise (matches np.rot90). */
export function rot90Image(img: ImageBuffer, k: number): ImageBuffer {
  const norm = ((k % 4) + 4) % 4;
  if (norm === 0) return img;
  const { width: w, height: h, channels: c, data } = img;
  if (norm === 2) {
    const out = new Uint8Array(data.length);
    const total = w * h;
    for (let i = 0; i < total; i++) {
      const src = i * c;
      const dst = (total - 1 - i) * c;
      for (let ch = 0; ch < c; ch++) out[dst + ch] = data[src + ch];
    }
    return { width: w, height: h, channels: c, data: out };
  }
  const nw = h;
  const nh = w;
  const out = new Uint8Array(nw * nh * c);
  if (norm === 1) {
    // CCW 90: dst(x, y) = src(w - 1 - y, x)
    for (let y = 0; y < nh; y++) {
      const sx = w - 1 - y;
      for (let x = 0; x < nw; x++) {
        const sy = x;
        const src = (sy * w + sx) * c;
        const dst = (y * nw + x) * c;
        for (let ch = 0; ch < c; ch++) out[dst + ch] = data[src + ch];
      }
    }
  } else {
    // CW 90 (k=-1 / 3): dst(x, y) = src(y, h - 1 - x)
    for (let y = 0; y < nh; y++) {
      const sx = y;
      for (let x = 0; x < nw; x++) {
        const sy = h - 1 - x;
        const src = (sy * w + sx) * c;
        const dst = (y * nw + x) * c;
        for (let ch = 0; ch < c; ch++) out[dst + ch] = data[src + ch];
      }
    }
  }
  return { width: nw, height: nh, channels: c, data: out };
}

/** Convert Canvas RGBA Uint8ClampedArray/Uint8Array into OpenCV-style BGR ImageBuffer. */
export function rgbaToBgr(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number): ImageBuffer {
  const n = width * height;
  const out = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    const si = i * 4;
    const di = i * 3;
    out[di] = rgba[si + 2];     // B
    out[di + 1] = rgba[si + 1]; // G
    out[di + 2] = rgba[si];     // R
  }
  return { width, height, channels: 3, data: out };
}

/** Convert BGR ImageBuffer to single-channel grayscale matching cv2.cvtColor(BGR2GRAY). */
export function bgrToGray(img: ImageBuffer): ImageBuffer {
  if (img.channels === 1) return img;
  const n = img.width * img.height;
  const out = new Uint8Array(n);
  const d = img.data;
  for (let i = 0; i < n; i++) {
    const p = i * 3;
    // OpenCV exact integer weights: 0.114*B + 0.587*G + 0.299*R
    out[i] = clamp(Math.round(0.114 * d[p] + 0.587 * d[p + 1] + 0.299 * d[p + 2]), 0, 255);
  }
  return { width: img.width, height: img.height, channels: 1, data: out };
}

/** Replicate 1-channel grayscale to 3-channel BGR (cv2.COLOR_GRAY2BGR). */
export function grayToBgr(img: ImageBuffer): ImageBuffer {
  if (img.channels === 3) return img;
  const n = img.width * img.height;
  const out = new Uint8Array(n * 3);
  const d = img.data;
  for (let i = 0; i < n; i++) {
    const v = d[i];
    const p = i * 3;
    out[p] = v;
    out[p + 1] = v;
    out[p + 2] = v;
  }
  return { width: img.width, height: img.height, channels: 3, data: out };
}

/** Constant-border padding matching cv2.copyMakeBorder(BORDER_CONSTANT). */
export function padConstant(
  img: ImageBuffer,
  pad: number,
  fill: readonly [number, number, number] = [255, 255, 255],
): ImageBuffer {
  const { width: w, height: h, channels: c, data } = img;
  const nw = w + pad * 2;
  const nh = h + pad * 2;
  const out = new Uint8Array(nw * nh * c);
  if (c === 3) {
    const [b, g, r] = fill;
    if (b === g && g === r) {
      out.fill(b);
    } else {
      for (let i = 0; i < nw * nh; i++) {
        const p = i * 3;
        out[p] = b;
        out[p + 1] = g;
        out[p + 2] = r;
      }
    }
  } else {
    out.fill(fill[0]);
  }
  const rowBytes = w * c;
  for (let y = 0; y < h; y++) {
    const srcStart = y * rowBytes;
    const dstStart = ((y + pad) * nw + pad) * c;
    out.set(data.subarray(srcStart, srcStart + rowBytes), dstStart);
  }
  return { width: nw, height: nh, channels: c, data: out };
}

/**
 * Resize ImageBuffer using bilinear interpolation (default matching cv2.INTER_LINEAR).
 */
export function resizeBilinear(img: ImageBuffer, dstW: number, dstH: number): ImageBuffer {
  const { width: srcW, height: srcH, channels: c, data } = img;
  const outW = Math.max(1, dstW);
  const outH = Math.max(1, dstH);
  if (outW === srcW && outH === srcH) return img;
  const out = new Uint8Array(outW * outH * c);
  const scaleX = srcW / outW;
  const scaleY = srcH / outH;

  for (let y = 0; y < outH; y++) {
    const fy = (y + 0.5) * scaleY - 0.5;
    const y0 = clamp(Math.floor(fy), 0, srcH - 1);
    const y1 = Math.min(y0 + 1, srcH - 1);
    const wy = clamp(fy - y0, 0, 1);
    const wy0 = 1 - wy;
    const row0 = y0 * srcW * c;
    const row1 = y1 * srcW * c;
    const outRow = y * outW * c;

    for (let x = 0; x < outW; x++) {
      const fx = (x + 0.5) * scaleX - 0.5;
      const x0 = clamp(Math.floor(fx), 0, srcW - 1);
      const x1 = Math.min(x0 + 1, srcW - 1);
      const wx = clamp(fx - x0, 0, 1);
      const wx0 = 1 - wx;
      const p00 = row0 + x0 * c;
      const p01 = row0 + x1 * c;
      const p10 = row1 + x0 * c;
      const p11 = row1 + x1 * c;
      const dst = outRow + x * c;
      for (let ch = 0; ch < c; ch++) {
        const top = data[p00 + ch] * wx0 + data[p01 + ch] * wx;
        const bot = data[p10 + ch] * wx0 + data[p11 + ch] * wx;
        out[dst + ch] = clamp(Math.round(top * wy0 + bot * wy), 0, 255);
      }
    }
  }
  return { width: outW, height: outH, channels: c, data: out };
}

/**
 * Area-average downsampling matching cv2.INTER_AREA (used in _nine_window when h > 48).
 */
export function resizeArea(img: ImageBuffer, dstW: number, dstH: number): ImageBuffer {
  const { width: srcW, height: srcH, channels: c, data } = img;
  if (dstW >= srcW || dstH >= srcH) return resizeBilinear(img, dstW, dstH);
  const out = new Uint8Array(dstW * dstH * c);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;
  for (let y = 0; y < dstH; y++) {
    const sy0 = y * scaleY;
    const sy1 = (y + 1) * scaleY;
    const iy0 = Math.floor(sy0);
    const iy1 = Math.min(srcH, Math.ceil(sy1));
    for (let x = 0; x < dstW; x++) {
      const sx0 = x * scaleX;
      const sx1 = (x + 1) * scaleX;
      const ix0 = Math.floor(sx0);
      const ix1 = Math.min(srcW, Math.ceil(sx1));
      const dst = (y * dstW + x) * c;
      for (let ch = 0; ch < c; ch++) {
        let sum = 0;
        let wsum = 0;
        for (let sy = iy0; sy < iy1; sy++) {
          const wy = Math.min(sy + 1, sy1) - Math.max(sy, sy0);
          for (let sx = ix0; sx < ix1; sx++) {
            const wx = Math.min(sx + 1, sx1) - Math.max(sx, sx0);
            const wt = wx * wy;
            sum += data[(sy * srcW + sx) * c + ch] * wt;
            wsum += wt;
          }
        }
        out[dst + ch] = clamp(Math.round(sum / (wsum || 1)), 0, 255);
      }
    }
  }
  return { width: dstW, height: dstH, channels: c, data: out };
}

/** Fast 1D sliding median filter using a 256-bin histogram (exact match for cv2.medianBlur on 1D uint8 row). */
export function medianBlur1D(row: Uint8Array, win: number): Float32Array {
  const n = row.length;
  const k = Math.max(3, win | 1);
  const r = k >> 1;
  const out = new Float32Array(n);
  if (n === 0) return out;
  const hist = new Int32Array(256);
  const target = (k >> 1) + 1;

  // Initialize histogram for x = 0 (BORDER_REPLICATE)
  for (let i = -r; i <= r; i++) {
    const idx = clamp(i, 0, n - 1);
    hist[row[idx]] += 1;
  }

  for (let x = 0; x < n; x++) {
    let acc = 0;
    let med = 0;
    for (let v = 0; v < 256; v++) {
      acc += hist[v];
      if (acc >= target) {
        med = v;
        break;
      }
    }
    out[x] = med;
    if (x + 1 < n) {
      const remIdx = clamp(x - r, 0, n - 1);
      const addIdx = clamp(x + r + 1, 0, n - 1);
      hist[row[remIdx]] -= 1;
      hist[row[addIdx]] += 1;
    }
  }
  return out;
}

/** Compute 4-point perspective transform matrix (3x3) using Gaussian elimination. */
export function getPerspectiveTransform(src: QuadBox, dst: QuadBox): Mat3 {
  // Build 8x8 linear system A * h = b for h[0..7], h[8] = 1
  const A: number[][] = [];
  const b: number[] = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i];
    const [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }
  // Gaussian elimination with partial pivoting
  const n = 8;
  for (let i = 0; i < n; i++) {
    let pivot = i;
    let maxVal = Math.abs(A[i][i]);
    for (let r = i + 1; r < n; r++) {
      const val = Math.abs(A[r][i]);
      if (val > maxVal) {
        maxVal = val;
        pivot = r;
      }
    }
    if (pivot !== i) {
      [A[i], A[pivot]] = [A[pivot], A[i]];
      [b[i], b[pivot]] = [b[pivot], b[i]];
    }
    const diag = A[i][i];
    if (Math.abs(diag) < 1e-12) return [...IDENTITY_MAT3];
    for (let r = i + 1; r < n; r++) {
      const factor = A[r][i] / diag;
      for (let c = i; c < n; c++) A[r][c] -= factor * A[i][c];
      b[r] -= factor * b[i];
    }
  }
  const h = new Array<number>(9).fill(0);
  h[8] = 1;
  for (let i = n - 1; i >= 0; i--) {
    let sum = b[i];
    for (let c = i + 1; c < n; c++) sum -= A[i][c] * h[c];
    h[i] = sum / A[i][i];
  }
  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8]];
}

/** Catmull-Rom cubic kernel matching OpenCV INTER_CUBIC (a = -0.75). */
function cubicWeight(x: number): number {
  const a = -0.75;
  const ax = Math.abs(x);
  if (ax <= 1) return ((a + 2) * ax - (a + 3)) * ax * ax + 1;
  if (ax < 2) return (((ax - 5) * ax + 8) * ax - 4) * a;
  return 0;
}

/** Perspective warp matching cv2.warpPerspective(..., INTER_CUBIC, BORDER_REPLICATE). */
export function warpPerspectiveCubic(img: ImageBuffer, M: Mat3, dstW: number, dstH: number): ImageBuffer {
  const inv = mat3Inv(M);
  const { width: srcW, height: srcH, channels: c, data } = img;
  const out = new Uint8Array(dstW * dstH * c);
  const xs = new Int32Array(4);
  const ys = new Int32Array(4);
  const wx = new Float32Array(4);
  const wy = new Float32Array(4);

  for (let dy = 0; dy < dstH; dy++) {
    for (let dx = 0; dx < dstW; dx++) {
      const w = inv[6] * dx + inv[7] * dy + inv[8];
      const invW = Math.abs(w) > 1e-12 ? 1 / w : 1;
      const sx = (inv[0] * dx + inv[1] * dy + inv[2]) * invW;
      const sy = (inv[3] * dx + inv[4] * dy + inv[5]) * invW;
      const ix = Math.floor(sx);
      const iy = Math.floor(sy);
      const fx = sx - ix;
      const fy = sy - iy;
      for (let k = 0; k < 4; k++) {
        xs[k] = clamp(ix - 1 + k, 0, srcW - 1);
        ys[k] = clamp(iy - 1 + k, 0, srcH - 1);
        wx[k] = cubicWeight(fx - (k - 1));
        wy[k] = cubicWeight(fy - (k - 1));
      }
      const dstIdx = (dy * dstW + dx) * c;
      for (let ch = 0; ch < c; ch++) {
        let sum = 0;
        for (let r = 0; r < 4; r++) {
          const rowBase = ys[r] * srcW * c + ch;
          let rowSum = 0;
          for (let col = 0; col < 4; col++) {
            rowSum += data[rowBase + xs[col] * c] * wx[col];
          }
          sum += rowSum * wy[r];
        }
        out[dstIdx + ch] = clamp(Math.round(sum), 0, 255);
      }
    }
  }
  return { width: dstW, height: dstH, channels: c, data: out };
}
