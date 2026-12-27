import * as ort from "onnxruntime-web";
import { buildOcrConfig, parseRecDict } from "./config";
import type { ExecutionProviderMode, OcrConfig, TensorRunner } from "./types";

/**
 * Module 1: ModelLoader
 * Manages local model downloading/loading, IndexedDB persistent caching with version key,
 * local ORT WASM runtime path (`/ort/`), and single-load InferenceSession reuse.
 */

const DB_NAME = "openthai-ocr-cache-v1";
const STORE_NAME = "assets";
const CACHE_VERSION = "openthai-2.2.1";

export const REQUIRED_MODEL_ASSETS = [
  "det.onnx",
  "rec.onnx",
  "rec2.onnx",
  "judge9.onnx",
  "rec_dict.txt",
  "config.json",
  "det.yml",
] as const;

export interface LoadedModels {
  det: TensorRunner;
  rec: TensorRunner;
  rec2: TensorRunner | null;
  judge9: TensorRunner | null;
  chars: string[];
  config: OcrConfig;
  provider: ExecutionProviderMode;
  fromCache: boolean;
  totalBytes: number;
}

export interface LoadProgress {
  stage: "cache" | "download" | "session" | "ready";
  message: string;
  progress: number; // 0..1
}

function openCacheDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function idbGet(db: IDBDatabase, key: string): Promise<ArrayBuffer | undefined> {
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const req = tx.objectStore(STORE_NAME).get(key);
    req.onsuccess = () => resolve(req.result as ArrayBuffer | undefined);
    req.onerror = () => reject(req.error);
  });
}

async function idbPut(db: IDBDatabase, key: string, value: ArrayBuffer): Promise<void> {
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    tx.objectStore(STORE_NAME).put(value, key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function clearModelCache(): Promise<void> {
  if (typeof indexedDB === "undefined") return;
  const db = await openCacheDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    tx.objectStore(STORE_NAME).clear();
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
}

export async function getModelCacheInfo(): Promise<{ cachedFiles: number; totalBytes: number }> {
  if (typeof indexedDB === "undefined") return { cachedFiles: 0, totalBytes: 0 };
  const db = await openCacheDb();
  try {
    let cachedFiles = 0;
    let totalBytes = 0;
    for (const file of REQUIRED_MODEL_ASSETS) {
      const buf = await idbGet(db, `${CACHE_VERSION}:${file}`);
      if (buf) {
        cachedFiles += 1;
        totalBytes += buf.byteLength;
      }
    }
    return { cachedFiles, totalBytes };
  } finally {
    db.close();
  }
}

async function fetchAssetWithCache(
  baseUrl: string,
  filename: string,
  db: IDBDatabase | null,
): Promise<{ buffer: ArrayBuffer; cached: boolean }> {
  const key = `${CACHE_VERSION}:${filename}`;
  if (db) {
    try {
      const hit = await idbGet(db, key);
      if (hit && hit.byteLength > 0) {
        return { buffer: hit, cached: true };
      }
    } catch {
      // Fallback to network fetch if IDB read fails
    }
  }
  const resp = await fetch(`${baseUrl}/${filename}`);
  if (!resp.ok) {
    throw new Error(`Failed to load model asset ${filename}: HTTP ${resp.status}`);
  }
  const buffer = await resp.arrayBuffer();
  if (db) {
    try {
      await idbPut(db, key, buffer);
    } catch {
      // Quota or private-mode error is non-fatal
    }
  }
  return { buffer, cached: false };
}

export function createOrtTensorRunner(session: ort.InferenceSession): TensorRunner {
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  return {
    inputName,
    outputName,
    async runFloat32(data: Float32Array, dims: number[]) {
      const inputTensor = new ort.Tensor("float32", data, dims);
      let outputTensor: ort.Tensor | undefined;
      try {
        const feeds: Record<string, ort.Tensor> = { [inputName]: inputTensor };
        const results = await session.run(feeds);
        outputTensor = results[outputName];
        const outData = outputTensor.data as Float32Array;
        // Copy out before disposing tensor so callers never hold dangling WASM views
        const copy = new Float32Array(outData);
        const outDims = Array.from(outputTensor.dims);
        return { data: copy, dims: outDims };
      } finally {
        inputTensor.dispose?.();
        outputTensor?.dispose?.();
      }
    },
    async dispose() {
      await session.release();
    },
  };
}

/** Configure onnxruntime-web to strictly use local WASM assets in /ort/ (no CDN!). */
export function configureOrtEnv(ortBasePath = "/ort/"): void {
  ort.env.wasm.wasmPaths = ortBasePath;
  const isolated = typeof self !== "undefined" && (self as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated;
  const cores = typeof navigator !== "undefined" ? navigator.hardwareConcurrency || 1 : 1;
  // Use up to 4 threads only when COOP/COEP isolation is active
  ort.env.wasm.numThreads = isolated ? Math.min(Math.max(1, cores), 4) : 1;
  ort.env.logLevel = "error";
}

async function createSessionWithFallback(
  bytes: Uint8Array,
  preferred: ExecutionProviderMode,
  lowMemory: boolean,
): Promise<{ session: ort.InferenceSession; provider: ExecutionProviderMode }> {
  const opts: ort.InferenceSession.SessionOptions = {
    graphOptimizationLevel: "all",
    enableCpuMemArena: !lowMemory,
    enableMemPattern: !lowMemory,
  };

  if (preferred === "webgpu") {
    try {
      const session = await ort.InferenceSession.create(bytes, {
        ...opts,
        executionProviders: ["webgpu"],
      });
      return { session, provider: "webgpu" };
    } catch {
      // Automatic fallback to WASM CPU
    }
  }

  const session = await ort.InferenceSession.create(bytes, {
    ...opts,
    executionProviders: ["wasm"],
  });
  return { session, provider: "wasm" };
}

export async function loadOpenThaiModels(
  options: {
    modelsBaseUrl?: string;
    ortBasePath?: string;
    provider?: ExecutionProviderMode;
    onProgress?: (p: LoadProgress) => void;
  } = {},
): Promise<LoadedModels> {
  const baseUrl = (options.modelsBaseUrl ?? "/models").replace(/\/+$/, "");
  const preferred = options.provider ?? "wasm";
  const emit = options.onProgress ?? (() => {});

  configureOrtEnv(options.ortBasePath ?? "/ort/");

  let db: IDBDatabase | null = null;
  if (typeof indexedDB !== "undefined") {
    try {
      db = await openCacheDb();
    } catch {
      db = null;
    }
  }

  const buffers = new Map<string, ArrayBuffer>();
  let allCached = true;
  let totalBytes = 0;

  try {
    for (let i = 0; i < REQUIRED_MODEL_ASSETS.length; i++) {
      const name = REQUIRED_MODEL_ASSETS[i];
      const { buffer, cached } = await fetchAssetWithCache(baseUrl, name, db);
      buffers.set(name, buffer);
      totalBytes += buffer.byteLength;
      if (!cached) allCached = false;
      emit({
        stage: cached ? "cache" : "download",
        message: cached ? `โหลดจาก Cache: ${name}` : `กำลังดาวน์โหลด: ${name}`,
        progress: ((i + 1) / REQUIRED_MODEL_ASSETS.length) * 0.6,
      });
    }
  } finally {
    db?.close();
  }

  const decoder = new TextDecoder("utf-8");
  const detYmlText = decoder.decode(buffers.get("det.yml")!);
  const configJson = JSON.parse(decoder.decode(buffers.get("config.json")!)) as Record<
    string,
    Record<string, unknown>
  >;
  const dictText = decoder.decode(buffers.get("rec_dict.txt")!);

  const config = buildOcrConfig(detYmlText, configJson);
  const chars = parseRecDict(dictText);
  const lowMem = Boolean(config.runtime.ort_low_memory);

  emit({ stage: "session", message: "กำลังเตรียม det.onnx ...", progress: 0.68 });
  const detRes = await createSessionWithFallback(new Uint8Array(buffers.get("det.onnx")!), preferred, lowMem);

  emit({ stage: "session", message: "กำลังเตรียม rec.onnx ...", progress: 0.78 });
  const recRes = await createSessionWithFallback(new Uint8Array(buffers.get("rec.onnx")!), preferred, lowMem);

  let rec2: TensorRunner | null = null;
  if (config.rec2.file && buffers.has(config.rec2.file)) {
    emit({ stage: "session", message: "กำลังเตรียม rec2.onnx ...", progress: 0.88 });
    const r2 = await createSessionWithFallback(new Uint8Array(buffers.get(config.rec2.file)!), preferred, lowMem);
    rec2 = createOrtTensorRunner(r2.session);
  }

  let judge9: TensorRunner | null = null;
  if (config.judge9.file && buffers.has(config.judge9.file)) {
    emit({ stage: "session", message: "กำลังเตรียม judge9.onnx ...", progress: 0.95 });
    const j9 = await createSessionWithFallback(new Uint8Array(buffers.get(config.judge9.file)!), preferred, lowMem);
    judge9 = createOrtTensorRunner(j9.session);
  }

  emit({
    stage: "ready",
    message: `พร้อมใช้งาน (${detRes.provider.toUpperCase()})`,
    progress: 1,
  });

  return {
    det: createOrtTensorRunner(detRes.session),
    rec: createOrtTensorRunner(recRes.session),
    rec2,
    judge9,
    chars,
    config,
    provider: detRes.provider,
    fromCache: allCached,
    totalBytes,
  };
}
