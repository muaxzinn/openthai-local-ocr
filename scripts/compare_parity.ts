import fs from "node:fs";
import path from "node:path";
import * as ort from "onnxruntime-web";
import { buildOcrConfig, parseRecDict } from "../src/ocr/config";
import { createOrtTensorRunner } from "../src/ocr/model-loader";
import { LineOcrPipeline } from "../src/ocr/pipeline";
import type { ImageBuffer, OcrResult, QuadBox } from "../src/ocr/types";

interface GoldenItem {
  file: string;
  label: string;
  width: number;
  height: number;
  raw_bgr: string;
  wall_ms: number;
  result: OcrResult;
}

function levenshtein(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  let prev = new Int32Array(n + 1);
  let curr = new Int32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    for (let j = 1; j <= n; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      curr[j] = Math.min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost);
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[n];
}

function aabb(box: QuadBox): [number, number, number, number] {
  const xs = box.map((p) => p[0]);
  const ys = box.map((p) => p[1]);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

function iou(b1: QuadBox, b2: QuadBox): number {
  const [x1, y1, x2, y2] = aabb(b1);
  const [X1, Y1, X2, Y2] = aabb(b2);
  const ix0 = Math.max(x1, X1);
  const iy0 = Math.max(y1, Y1);
  const ix1 = Math.min(x2, X2);
  const iy1 = Math.min(y2, Y2);
  const inter = Math.max(0, ix1 - ix0) * Math.max(0, iy1 - iy0);
  const a1 = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const a2 = Math.max(0, X2 - X1) * Math.max(0, Y2 - Y1);
  const union = a1 + a2 - inter;
  return union > 0 ? inter / union : 0;
}

async function main() {
  const root = path.resolve(import.meta.dirname, "..");
  const modelDir = path.join(root, "public", "models");
  const goldenPath = path.join(root, "tests", "golden", "python_ref.json");
  if (!fs.existsSync(goldenPath)) {
    console.error("Missing golden reference:", goldenPath);
    process.exit(1);
  }
  const golden = JSON.parse(fs.readFileSync(goldenPath, "utf-8")) as {
    load_ms: number;
    items: GoldenItem[];
  };

  // Run onnxruntime-web WASM single-threaded in Node for parity check
  ort.env.wasm.numThreads = 1;
  ort.env.logLevel = "error";

  const tLoad0 = performance.now();
  const detYml = fs.readFileSync(path.join(modelDir, "det.yml"), "utf-8");
  const cfgJson = JSON.parse(fs.readFileSync(path.join(modelDir, "config.json"), "utf-8"));
  const dictText = fs.readFileSync(path.join(modelDir, "rec_dict.txt"), "utf-8");
  const config = buildOcrConfig(detYml, cfgJson);
  const chars = parseRecDict(dictText);

  const mkSession = async (name: string) =>
    ort.InferenceSession.create(new Uint8Array(fs.readFileSync(path.join(modelDir, name))), {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
      enableCpuMemArena: false,
      enableMemPattern: false,
    });

  const [detS, recS, rec2S, j9S] = await Promise.all([
    mkSession("det.onnx"),
    mkSession("rec.onnx"),
    mkSession("rec2.onnx"),
    mkSession("judge9.onnx"),
  ]);
  const tsLoadMs = performance.now() - tLoad0;

  const pipeline = new LineOcrPipeline({
    det: createOrtTensorRunner(detS),
    rec: createOrtTensorRunner(recS),
    rec2: createOrtTensorRunner(rec2S),
    judge9: createOrtTensorRunner(j9S),
    chars,
    config,
    provider: "wasm",
  });

  console.log(`TS LineOcrPipeline (ORT Web WASM) loaded in ${tsLoadMs.toFixed(1)} ms\n`);

  const report: Array<Record<string, unknown>> = [];
  let sumCer = 0;
  let sumIou = 0;
  let sumConfDiff = 0;
  let totalMatched = 0;

  for (const item of golden.items) {
    const rawBytes = fs.readFileSync(path.join(root, item.raw_bgr));
    const img: ImageBuffer = {
      width: item.width,
      height: item.height,
      channels: 3,
      data: new Uint8Array(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength),
    };

    const t0 = performance.now();
    const tsRes = await pipeline.read(img);
    const tsWallMs = performance.now() - t0;

    const pyText = item.result.text;
    const tsText = tsRes.text;
    const distChars = levenshtein(pyText, tsText);
    const cer = pyText.length > 0 ? distChars / pyText.length : tsText.length > 0 ? 1 : 0;
    sumCer += cer;

    const nMatch = Math.min(item.result.lines.length, tsRes.lines.length);
    const ious: number[] = [];
    const cdiffs: number[] = [];
    for (let i = 0; i < nMatch; i++) {
      ious.push(iou(item.result.lines[i].box, tsRes.lines[i].box));
      cdiffs.push(Math.abs(item.result.lines[i].confidence - tsRes.lines[i].confidence));
      sumIou += ious[i];
      sumConfDiff += cdiffs[i];
      totalMatched += 1;
    }

    const avgIou = ious.length > 0 ? ious.reduce((a, b) => a + b, 0) / ious.length : 0;
    const avgConfDiff = cdiffs.length > 0 ? cdiffs.reduce((a, b) => a + b, 0) / cdiffs.length : 0;

    console.log(`=== ${item.file} (${item.label}) ===`);
    console.log(`  Exact Match: ${pyText === tsText ? "YES" : "NO"} | CER vs Python: ${(cer * 100).toFixed(2)}%`);
    console.log(`  Lines: py=${item.result.lines.length}, ts=${tsRes.lines.length} | Avg IoU: ${avgIou.toFixed(4)} | Conf MAE: ${avgConfDiff.toFixed(4)}`);
    console.log(`  Time: py=${item.wall_ms.toFixed(1)} ms | ts=${tsWallMs.toFixed(1)} ms (det=${tsRes.timing.det_ms}, rec=${tsRes.timing.rec_ms}, judge9=${tsRes.timing.judge9_ms})`);
    if (pyText !== tsText) {
      console.log(`  PY: ${JSON.stringify(pyText)}`);
      console.log(`  TS: ${JSON.stringify(tsText)}`);
    } else {
      console.log(`  TEXT: ${tsText.replace(/\n/g, " | ")}`);
    }
    console.log();

    report.push({
      file: item.file,
      label: item.label,
      exact_match: pyText === tsText,
      cer: Number((cer * 100).toFixed(3)),
      py_lines: item.result.lines.length,
      ts_lines: tsRes.lines.length,
      avg_iou: Number(avgIou.toFixed(4)),
      conf_mae: Number(avgConfDiff.toFixed(4)),
      py_ms: item.wall_ms,
      ts_ms: Number(tsWallMs.toFixed(1)),
      ts_timing: tsRes.timing,
      py_text: pyText,
      ts_text: tsText,
    });
  }

  const summary = {
    py_load_ms: golden.load_ms,
    ts_load_ms: Number(tsLoadMs.toFixed(1)),
    mean_cer_pct: Number(((sumCer / golden.items.length) * 100).toFixed(3)),
    mean_iou: Number((totalMatched > 0 ? sumIou / totalMatched : 0).toFixed(4)),
    mean_conf_mae: Number((totalMatched > 0 ? sumConfDiff / totalMatched : 0).toFixed(4)),
    items: report,
  };

  const outJson = path.join(root, "tests", "golden", "parity_report.json");
  fs.writeFileSync(outJson, JSON.stringify(summary, null, 2), "utf-8");
  console.log("=== SUMMARY ===");
  console.log(`Mean CER vs Python: ${summary.mean_cer_pct}%`);
  console.log(`Mean Box IoU:       ${summary.mean_iou}`);
  console.log(`Mean Conf MAE:      ${summary.mean_conf_mae}`);
  console.log(`Saved report to ${outJson}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
