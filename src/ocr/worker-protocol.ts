import type { ExecutionProviderMode, OcrResult } from "./types";
import type { LoadProgress } from "./model-loader";

export type WorkerRequest =
  | {
      type: "init";
      provider: ExecutionProviderMode;
      basePath?: string;
    }
  | {
      type: "ocr";
      requestId: number;
      width: number;
      height: number;
      rgbaBuffer: ArrayBuffer;
      provider: ExecutionProviderMode;
      basePath?: string;
    }
  | {
      type: "cache_info";
    }
  | {
      type: "clear_cache";
    };

export type WorkerResponse =
  | {
      type: "init_progress";
      progress: LoadProgress;
    }
  | {
      type: "init_ready";
      provider: ExecutionProviderMode;
      fromCache: boolean;
      totalBytes: number;
      loadMs: number;
    }
  | {
      type: "ocr_stage";
      requestId: number;
      message: string;
    }
  | {
      type: "ocr_result";
      requestId: number;
      result: OcrResult;
    }
  | {
      type: "cache_info";
      cachedFiles: number;
      totalBytes: number;
    }
  | {
      type: "cache_cleared";
    }
  | {
      type: "error";
      requestId?: number;
      message: string;
    };
