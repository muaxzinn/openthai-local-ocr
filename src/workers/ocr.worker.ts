/// <reference lib="webworker" />

import { rgbaToBgr } from "../ocr/image-ops";
import { clearModelCache, getModelCacheInfo, loadOpenThaiModels } from "../ocr/model-loader";
import { LineOcrPipeline } from "../ocr/pipeline";
import type { ExecutionProviderMode } from "../ocr/types";
import type { WorkerRequest, WorkerResponse } from "../ocr/worker-protocol";

const ctx = self as unknown as DedicatedWorkerGlobalScope;

let pipeline: LineOcrPipeline | null = null;
let loadedProvider: ExecutionProviderMode | null = null;
let initPromise: Promise<LineOcrPipeline> | null = null;

function post(msg: WorkerResponse): void {
  ctx.postMessage(msg);
}

async function ensurePipeline(provider: ExecutionProviderMode, basePath = ""): Promise<LineOcrPipeline> {
  if (pipeline && loadedProvider === provider) {
    return pipeline;
  }
  if (initPromise && loadedProvider === provider) {
    return initPromise;
  }

  const normalized = basePath.replace(/\/+$/, "");
  loadedProvider = provider;
  const t0 = performance.now();
  initPromise = (async () => {
    const models = await loadOpenThaiModels({
      modelsBaseUrl: `${normalized}/models`,
      ortBasePath: `${normalized}/ort/`,
      provider,
      onProgress: (progress) => {
        post({ type: "init_progress", progress });
      },
    });
    const inst = new LineOcrPipeline(models);
    pipeline = inst;
    loadedProvider = models.provider;
    post({
      type: "init_ready",
      provider: models.provider,
      fromCache: models.fromCache,
      totalBytes: models.totalBytes,
      loadMs: Math.round((performance.now() - t0) * 10) / 10,
    });
    return inst;
  })();

  try {
    return await initPromise;
  } catch (err) {
    initPromise = null;
    loadedProvider = null;
    throw err;
  }
}

ctx.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === "init") {
      await ensurePipeline(msg.provider, msg.basePath ?? "");
      return;
    }

    if (msg.type === "cache_info") {
      const info = await getModelCacheInfo();
      post({ type: "cache_info", ...info });
      return;
    }

    if (msg.type === "clear_cache") {
      await clearModelCache();
      pipeline = null;
      loadedProvider = null;
      initPromise = null;
      post({ type: "cache_cleared" });
      return;
    }

    if (msg.type === "ocr") {
      const engine = await ensurePipeline(msg.provider, msg.basePath ?? "");
      const rgba = new Uint8ClampedArray(msg.rgbaBuffer);
      const bgr = rgbaToBgr(rgba, msg.width, msg.height);
      const result = await engine.read(bgr, (stage) => {
        post({ type: "ocr_stage", requestId: msg.requestId, message: stage });
      });
      post({ type: "ocr_result", requestId: msg.requestId, result });
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    post({
      type: "error",
      requestId: msg.type === "ocr" ? msg.requestId : undefined,
      message,
    });
  }
};
