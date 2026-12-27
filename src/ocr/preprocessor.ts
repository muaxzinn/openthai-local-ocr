import { DET_MEAN, DET_STD } from "./config";
import {
  bgrToGray,
  clamp,
  grayToBgr,
  median,
  medianBlur1D,
  padConstant,
  pyRound,
  resizeBilinear,
} from "./image-ops";
import type { ImageBuffer, OcrConfig } from "./types";

/**
 * Module 2: ImagePreprocessor
 * Exact port of:
 * - _flatten() (line_engine.py L292-304)
 * - prep_crop() (line_engine.py L963-981)
 * - detector padding / resizing / ImageNet BGR normalization (line_engine.py L919-925)
 * - recognizer batch NCHW normalization (line_engine.py L990-1009)
 */

/** Dark text on white from any grayscale line crop (light-on-dark, color, or gradient). */
export function flattenGray(gray: ImageBuffer): ImageBuffer {
  const { width: w, height: h, data } = gray;
  if (w === 0 || h === 0) return gray;
  const k = Math.max(2, Math.floor(h / 6));
  const topRows = Math.min(k, h);
  const bgRaw = new Uint8Array(w);
  const colSamples = new Array<number>(topRows * 2);

  for (let x = 0; x < w; x++) {
    let idx = 0;
    for (let y = 0; y < topRows; y++) colSamples[idx++] = data[y * w + x];
    for (let y = h - topRows; y < h; y++) colSamples[idx++] = data[y * w + x];
    bgRaw[x] = Math.floor(median(colSamples)) & 0xff;
  }

  const win = Math.max(3, Math.min(h | 1, 255));
  const bg = medianBlur1D(bgRaw, win);

  const d = new Float32Array(w * h);
  const hist = new Int32Array(256);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const diff = Math.abs(data[row + x] - bg[x]);
      d[row + x] = diff;
      const bin = clamp(Math.floor(diff), 0, 255);
      hist[bin] += 1;
    }
  }

  // 98th percentile floor 24.0
  let cum = 0;
  const total = w * h;
  const target = 0.98 * total;
  let hi = 255;
  for (let v = 0; v < 256; v++) {
    cum += hist[v];
    if (cum >= target) {
      hi = v;
      break;
    }
  }
  const hiScale = Math.max(hi, 24.0);
  const invHi = 255.0 / hiScale;

  const out = new Uint8Array(w * h);
  for (let i = 0; i < total; i++) {
    out[i] = clamp(Math.floor(255 - clamp(d[i] * invHi, 0, 255)), 0, 255);
  }
  return { width: w, height: h, channels: 1, data: out };
}

/** Match LineOCR.prep_crop(). */
export function prepCrop(crop: ImageBuffer, mode: OcrConfig["rec"]["color"]): ImageBuffer {
  if (mode === "bgr" || crop.channels !== 3 || crop.data.length === 0) return crop;
  const g = bgrToGray(crop);
  if (mode === "gray") return grayToBgr(g);
  if (mode === "flatten") return grayToBgr(flattenGray(g));

  // "gray_inv" or "stretch"
  const n = g.width * g.height;
  const hist = new Int32Array(256);
  for (let i = 0; i < n; i++) hist[g.data[i]] += 1;

  const pct = (q: number) => {
    const target = q * n;
    let acc = 0;
    for (let v = 0; v < 256; v++) {
      acc += hist[v];
      if (acc >= target) return v;
    }
    return 255;
  };
  const lo = pct(0.02);
  const med = pct(0.5);
  const hi = pct(0.98);

  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i++) lut[i] = i;
  if (mode === "stretch" && hi - lo >= 16) {
    const scale = 255.0 / (hi - lo);
    for (let i = 0; i < 256; i++) lut[i] = clamp((lut[i] - lo) * scale, 0, 255);
  }
  if (lut[med] < 128) {
    for (let i = 0; i < 256; i++) lut[i] = 255 - lut[i];
  }
  const mapped = new Uint8Array(n);
  for (let i = 0; i < n; i++) mapped[i] = clamp(Math.floor(lut[g.data[i]]), 0, 255);
  return grayToBgr({ width: g.width, height: g.height, channels: 1, data: mapped });
}

export interface DetectorInput {
  tensor: Float32Array;
  dims: [1, 3, number, number];
  pad: number;
  paddedW: number;
  paddedH: number;
  origW: number;
  origH: number;
}

/**
 * Prepare detector input tensor [1, 3, rh, rw] (float32, NCHW, BGR channel order).
 * Mirrors LineOCR._detect_at() lines 914-925.
 */
export function prepareDetectorInput(img: ImageBuffer, limit: number): DetectorInput {
  const origH = img.height;
  const origW = img.width;
  const pad = Math.max(8, Math.floor(0.05 * Math.min(origH, origW)));
  const padded = padConstant(img, pad, [255, 255, 255]);
  const h = padded.height;
  const w = padded.width;
  const s = limit > 0 ? Math.min(limit / Math.max(h, w), 4.0) : 1.0;
  const rh = Math.max(32, pyRound((h * s) / 32) * 32);
  const rw = Math.max(32, pyRound((w * s) / 32) * 32);
  const resized = resizeBilinear(padded, rw, rh);

  const planeSize = rh * rw;
  const tensor = new Float32Array(3 * planeSize);
  const src = resized.data;

  // Channel order matches cv2 BGR * DET_MEAN/DET_STD without BGR->RGB conversion
  const inv255 = 1.0 / 255.0;
  for (let ch = 0; ch < 3; ch++) {
    const mean = DET_MEAN[ch];
    const invStd = 1.0 / DET_STD[ch];
    const base = ch * planeSize;
    for (let i = 0; i < planeSize; i++) {
      tensor[base + i] = (src[i * 3 + ch] * inv255 - mean) * invStd;
    }
  }

  return {
    tensor,
    dims: [1, 3, rh, rw],
    pad,
    paddedW: w,
    paddedH: h,
    origW,
    origH,
  };
}

/**
 * Prepare a batch tensor [B, 3, H, W] for rec.onnx / rec2.onnx.
 * Padding on the right stays 0.0 (= mid-grey after (x - 0.5) / 0.5).
 */
export function prepareRecognizerBatch(
  crops: ImageBuffer[],
  H: number,
  W: number,
): { tensor: Float32Array; dims: [number, 3, number, number]; widths: number[] } {
  const B = crops.length;
  const plane = H * W;
  const tensor = new Float32Array(B * 3 * plane);
  const widths: number[] = [];

  for (let n = 0; n < B; n++) {
    const cr = crops[n];
    const ratio = cr.width / Math.max(cr.height, 1);
    const rw = Math.min(W, Math.max(1, Math.ceil(H * ratio)));
    widths.push(rw);
    const im = resizeBilinear(cr, rw, H);
    const src = im.data;
    const batchBase = n * 3 * plane;

    for (let y = 0; y < H; y++) {
      const dstRow = y * W;
      const srcRow = y * rw * 3;
      for (let x = 0; x < rw; x++) {
        const si = srcRow + x * 3;
        const di = dstRow + x;
        tensor[batchBase + di] = (src[si] / 255.0 - 0.5) / 0.5;
        tensor[batchBase + plane + di] = (src[si + 1] / 255.0 - 0.5) / 0.5;
        tensor[batchBase + 2 * plane + di] = (src[si + 2] / 255.0 - 0.5) / 0.5;
      }
    }
  }

  return { tensor, dims: [B, 3, H, W], widths };
}

/** Prepare [B, 1, 48, 80] tensor for judge9.onnx: x / 127.5 - 1.0. */
export function prepareJudge9Batch(windows: ImageBuffer[]): {
  tensor: Float32Array;
  dims: [number, 1, 48, 80];
} {
  const B = windows.length;
  const plane = 48 * 80;
  const tensor = new Float32Array(B * plane);
  for (let n = 0; n < B; n++) {
    const src = windows[n].data;
    const base = n * plane;
    for (let i = 0; i < plane; i++) {
      tensor[base + i] = src[i] / 127.5 - 1.0;
    }
  }
  return { tensor, dims: [B, 1, 48, 80] };
}
