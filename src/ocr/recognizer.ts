import { ctcDecodeDetail } from "./decoder";
import { resizeBilinear } from "./image-ops";
import { prepCrop, prepareRecognizerBatch } from "./preprocessor";
import type { ImageBuffer, OcrConfig, RecResult, TensorRunner } from "./types";

/**
 * Module 5: TextRecognizer
 * Exact port of LineOCR.recognize_detail() (line_engine.py L986-1013).
 */

export async function recognizeDetail(
  crops: ImageBuffer[],
  model: TensorRunner,
  chars: string[],
  cfg: OcrConfig["rec"],
): Promise<RecResult[]> {
  if (crops.length === 0) return [];

  const H = Math.floor(cfg.height);
  const maxW = Math.floor(cfg.max_w);
  const bs = Math.max(1, Math.floor(cfg.batch));

  // When mode === "flatten", resize to recognizer height BEFORE flattening (line_engine.py L991-993)
  const prepared = crops.map((cr) => {
    if (cfg.color === "flatten") {
      const targetW = Math.max(1, Math.ceil((H * cr.width) / Math.max(cr.height, 1)));
      const scaled = resizeBilinear(cr, targetW, H);
      return prepCrop(scaled, cfg.color);
    }
    return prepCrop(cr, cfg.color);
  });

  const ratios = prepared.map((cr) => cr.width / Math.max(cr.height, 1));
  const out: RecResult[] = prepared.map(() => ({ text: "", confidence: 0, chars: [] }));

  // Sort by aspect ratio to minimize right-side padding inside each batch
  const order = prepared.map((_, i) => i).sort((a, b) => ratios[a] - ratios[b]);

  for (let b = 0; b < order.length; b += bs) {
    const idx = order.slice(b, b + bs);
    const maxRatio = Math.max(...idx.map((i) => ratios[i]));
    const W = Math.min(maxW, Math.max(16, Math.ceil(H * maxRatio)));
    const batchCrops = idx.map((i) => prepared[i]);
    const { tensor, dims, widths } = prepareRecognizerBatch(batchCrops, H, W);
    const output = await model.runFloat32(tensor, dims);
    const [, T, C] = output.dims;
    const stride = W / T;

    for (let n = 0; n < idx.length; n++) {
      const i = idx[n];
      out[i] = ctcDecodeDetail(output.data, n * T * C, T, C, chars, stride, widths[n]);
    }
  }

  return out;
}

export async function recognizeSimple(
  crops: ImageBuffer[],
  model: TensorRunner,
  chars: string[],
  cfg: OcrConfig["rec"],
): Promise<Array<{ text: string; confidence: number }>> {
  const detail = await recognizeDetail(crops, model, chars, cfg);
  return detail.map((d) => ({ text: d.text, confidence: d.confidence }));
}
