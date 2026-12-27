"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { BASE_PATH, withBasePath } from "@/lib/base-path";
import type { ExecutionProviderMode, OcrResult } from "@/ocr/types";
import type { WorkerRequest, WorkerResponse } from "@/ocr/worker-protocol";

const ACCEPTED_TYPES = ["image/png", "image/jpeg", "image/webp"];

function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 MB";
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function CameraIcon({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z" />
      <circle cx="12" cy="13" r="3" />
    </svg>
  );
}

function ImageIcon({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <rect width="18" height="18" x="3" y="3" rx="2" ry="2" />
      <circle cx="9" cy="9" r="2" />
      <path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21" />
    </svg>
  );
}

function CopyIcon({ size = 18 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <rect width="14" height="14" x="8" y="8" rx="2" ry="2" />
      <path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2" />
    </svg>
  );
}

function ShareIcon({ size = 18 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <circle cx="18" cy="5" r="3" />
      <circle cx="6" cy="12" r="3" />
      <circle cx="18" cy="19" r="3" />
      <line x1="8.59" x2="15.42" y1="13.51" y2="17.49" />
      <line x1="15.41" x2="8.59" y1="6.51" y2="10.49" />
    </svg>
  );
}

function SettingsIcon({ size = 20 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <circle cx="12" cy="12" r="3" />
      <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.604.852.997 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
    </svg>
  );
}

function CloseIcon({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <line x1="18" x2="6" y1="6" y2="18" />
      <line x1="6" x2="18" y1="6" y2="18" />
    </svg>
  );
}

export function OcrWorkspace() {
  const workerRef = useRef<Worker | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const cameraInputRef = useRef<HTMLInputElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const requestIdRef = useRef(0);
  const imageBitmapRef = useRef<ImageBitmap | null>(null);

  const [provider, setProvider] = useState<ExecutionProviderMode>("wasm");
  const [modelReady, setModelReady] = useState(false);
  const [modelLoading, setModelLoading] = useState(false);
  const [modelProgress, setModelProgress] = useState(0);
  const [activeProvider, setActiveProvider] = useState<ExecutionProviderMode>("wasm");
  const [fromCache, setFromCache] = useState<boolean | null>(null);
  const [cacheBytes, setCacheBytes] = useState(0);
  const [cacheFiles, setCacheFiles] = useState(0);
  const [online, setOnline] = useState(true);
  const [swReady, setSwReady] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [autoRun, setAutoRun] = useState(true);

  const [imageSize, setImageSize] = useState<{ w: number; h: number } | null>(null);
  const [dragging, setDragging] = useState(false);
  const [processing, setProcessing] = useState(false);
  const [statusMessage, setStatusMessage] = useState("กำลังเตรียมโมเดล...");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [result, setResult] = useState<OcrResult | null>(null);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showWords, setShowWords] = useState(false);
  const [selectedLine, setSelectedLine] = useState<number | null>(null);
  const [copied, setCopied] = useState(false);
  const [canShare, setCanShare] = useState(false);

  const drawPreview = useCallback(
    (
      bmp: ImageBitmap | null,
      ocrResult: OcrResult | null,
      boxesVisible: boolean,
      wordsVisible: boolean,
      highlightIdx: number | null,
    ) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      if (!bmp) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        return;
      }

      canvas.width = bmp.width;
      canvas.height = bmp.height;
      ctx.drawImage(bmp, 0, 0);

      if (!ocrResult || !boxesVisible) return;

      const scale = Math.max(1, Math.min(bmp.width, bmp.height) / 680);
      ctx.lineWidth = 2.2 * scale;
      ctx.lineJoin = "round";

      for (let i = 0; i < ocrResult.lines.length; i++) {
        const line = ocrResult.lines[i];
        const isActive = highlightIdx === i;
        ctx.strokeStyle = isActive ? "#f59e0b" : "#14b8a6";
        ctx.fillStyle = isActive ? "rgba(245, 158, 11, 0.22)" : "rgba(20, 184, 166, 0.12)";
        ctx.beginPath();
        ctx.moveTo(line.box[0][0], line.box[0][1]);
        ctx.lineTo(line.box[1][0], line.box[1][1]);
        ctx.lineTo(line.box[2][0], line.box[2][1]);
        ctx.lineTo(line.box[3][0], line.box[3][1]);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();

        if (wordsVisible && line.words.length > 0) {
          ctx.save();
          ctx.strokeStyle = "rgba(59, 130, 246, 0.8)";
          ctx.lineWidth = Math.max(1, scale);
          for (const w of line.words) {
            ctx.beginPath();
            ctx.moveTo(w.box[0][0], w.box[0][1]);
            ctx.lineTo(w.box[1][0], w.box[1][1]);
            ctx.lineTo(w.box[2][0], w.box[2][1]);
            ctx.lineTo(w.box[3][0], w.box[3][1]);
            ctx.closePath();
            ctx.stroke();
          }
          ctx.restore();
        }
      }
    },
    [],
  );

  useEffect(() => {
    drawPreview(imageBitmapRef.current, result, showBoxes, showWords, selectedLine);
  }, [result, showBoxes, showWords, selectedLine, imageSize, drawPreview]);

  useEffect(() => {
    setOnline(navigator.onLine);
    setCanShare(typeof navigator !== "undefined" && typeof navigator.share === "function");
    const onOnline = () => setOnline(true);
    const onOffline = () => setOnline(false);
    window.addEventListener("online", onOnline);
    window.addEventListener("offline", onOffline);

    if ("serviceWorker" in navigator) {
      navigator.serviceWorker
        .register(withBasePath("/sw.js"))
        .then(() => setSwReady(true))
        .catch(() => setSwReady(false));
    }

    const worker = new Worker(new URL("../workers/ocr.worker.ts", import.meta.url), {
      type: "module",
    });
    workerRef.current = worker;

    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      if (msg.type === "init_progress") {
        setModelLoading(true);
        setModelProgress(msg.progress.progress);
        setStatusMessage(msg.progress.message);
      } else if (msg.type === "init_ready") {
        setModelLoading(false);
        setModelReady(true);
        setModelProgress(1);
        setActiveProvider(msg.provider);
        setFromCache(msg.fromCache);
        setStatusMessage(`พร้อมใช้งาน (${msg.provider.toUpperCase()}${msg.fromCache ? " · Cache" : ""})`);
        const infoReq: WorkerRequest = { type: "cache_info" };
        worker.postMessage(infoReq);
      } else if (msg.type === "ocr_stage") {
        setStatusMessage(msg.message);
      } else if (msg.type === "ocr_result") {
        setProcessing(false);
        setResult(msg.result);
        setSelectedLine(null);
        setStatusMessage(`อ่านเสร็จใน ${(msg.result.timing.total_ms / 1000).toFixed(2)} วิ`);
      } else if (msg.type === "cache_info") {
        setCacheFiles(msg.cachedFiles);
        setCacheBytes(msg.totalBytes);
      } else if (msg.type === "cache_cleared") {
        setCacheFiles(0);
        setCacheBytes(0);
        setModelReady(false);
        setFromCache(false);
        setStatusMessage("ล้าง Cache เรียบร้อยแล้ว");
      } else if (msg.type === "error") {
        setProcessing(false);
        setModelLoading(false);
        setErrorMessage(msg.message);
        setStatusMessage(msg.message);
      }
    };

    const initMsg: WorkerRequest = { type: "init", provider: "wasm", basePath: BASE_PATH };
    worker.postMessage(initMsg);
    setModelLoading(true);

    return () => {
      window.removeEventListener("online", onOnline);
      window.removeEventListener("offline", onOffline);
      worker.terminate();
      workerRef.current = null;
      if (imageBitmapRef.current) {
        imageBitmapRef.current.close();
        imageBitmapRef.current = null;
      }
    };
  }, []);

  const runOcrWithBitmap = useCallback(
    (bmp: ImageBitmap) => {
      const worker = workerRef.current;
      if (!worker) return;
      setErrorMessage(null);
      setProcessing(true);
      setStatusMessage("กำลังอ่านข้อความ...");

      const off = document.createElement("canvas");
      off.width = bmp.width;
      off.height = bmp.height;
      const ctx = off.getContext("2d", { willReadFrequently: true });
      if (!ctx) {
        setProcessing(false);
        setErrorMessage("ไม่สามารถเตรียมภาพได้");
        return;
      }
      ctx.drawImage(bmp, 0, 0);
      const imgData = ctx.getImageData(0, 0, bmp.width, bmp.height);
      const requestId = ++requestIdRef.current;
      const msg: WorkerRequest = {
        type: "ocr",
        requestId,
        width: bmp.width,
        height: bmp.height,
        rgbaBuffer: imgData.data.buffer,
        provider,
        basePath: BASE_PATH,
      };
      worker.postMessage(msg, [imgData.data.buffer]);
    },
    [provider],
  );

  const loadImageFile = useCallback(
    async (file: File) => {
      setErrorMessage(null);
      if (!ACCEPTED_TYPES.includes(file.type) && !/\.(png|jpe?g|webp)$/i.test(file.name)) {
        setErrorMessage("รองรับเฉพาะไฟล์ PNG, JPG, JPEG และ WEBP");
        return;
      }
      try {
        const bmp = await createImageBitmap(file);
        if (imageBitmapRef.current) imageBitmapRef.current.close();
        imageBitmapRef.current = bmp;
        setImageSize({ w: bmp.width, h: bmp.height });
        setResult(null);
        setSelectedLine(null);
        setCopied(false);
        if (autoRun) {
          runOcrWithBitmap(bmp);
        } else {
          setStatusMessage("พร้อมอ่านข้อความ กดปุ่มอ่านอีกครั้งได้เลย");
        }
      } catch (err) {
        setErrorMessage(err instanceof Error ? err.message : "เปิดไฟล์ภาพไม่สำเร็จ");
      }
    },
    [autoRun, runOcrWithBitmap],
  );

  const handleLoadSample = useCallback(async () => {
    setErrorMessage(null);
    try {
      const resp = await fetch(withBasePath("/samples/01_thai_standard.png"));
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      const file = new File([blob], "01_thai_standard.png", { type: "image/png" });
      await loadImageFile(file);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "โหลดภาพตัวอย่างไม่สำเร็จ");
    }
  }, [loadImageFile]);

  const handleRunOcr = () => {
    if (!imageBitmapRef.current || processing) return;
    runOcrWithBitmap(imageBitmapRef.current);
  };

  const handleProviderChange = (next: ExecutionProviderMode) => {
    setProvider(next);
    if (workerRef.current && next !== activeProvider) {
      setModelReady(false);
      setModelLoading(true);
      setErrorMessage(null);
      setStatusMessage(`กำลังสลับไปยัง ${next.toUpperCase()}...`);
      const msg: WorkerRequest = { type: "init", provider: next, basePath: BASE_PATH };
      workerRef.current.postMessage(msg);
    }
  };

  const handleClearImage = () => {
    if (imageBitmapRef.current) {
      imageBitmapRef.current.close();
      imageBitmapRef.current = null;
    }
    setImageSize(null);
    setResult(null);
    setSelectedLine(null);
    setErrorMessage(null);
    setCopied(false);
    if (fileInputRef.current) fileInputRef.current.value = "";
    if (cameraInputRef.current) cameraInputRef.current.value = "";
  };

  const handleCopy = async () => {
    if (!result?.text) return;
    try {
      await navigator.clipboard.writeText(result.text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setErrorMessage("ไม่สามารถคัดลอกข้อความได้");
    }
  };

  const handleShare = async () => {
    if (!result?.text || !canShare) return;
    try {
      await navigator.share({ text: result.text });
    } catch {
      // User cancelled share sheet
    }
  };

  const handleClearCache = () => {
    if (!workerRef.current || processing) return;
    const msg: WorkerRequest = { type: "clear_cache" };
    workerRef.current.postMessage(msg);
  };

  const avgConfidence =
    result && result.lines.length > 0
      ? (result.lines.reduce((acc, l) => acc + l.confidence, 0) / result.lines.length) * 100
      : null;

  return (
    <>
      {/* Hidden native inputs: Gallery + Direct Mobile Camera */}
      <input
        ref={fileInputRef}
        id="file-input"
        type="file"
        accept=".png,.jpg,.jpeg,.webp,image/png,image/jpeg,image/webp"
        style={{ display: "none" }}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) void loadImageFile(file);
        }}
      />
      <input
        ref={cameraInputRef}
        id="camera-input"
        type="file"
        accept="image/*"
        capture="environment"
        style={{ display: "none" }}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) void loadImageFile(file);
        }}
      />

      {/* Sticky Instagram-style Header */}
      <header className="top-bar">
        <div className="top-bar-inner">
          <div className="brand-group">
            <span className="brand-mark" aria-hidden="true">ก</span>
            <h1 className="brand-title">OpenThai OCR</h1>
          </div>

          <div className="top-actions">
            <span
              id="network-status"
              className={`status-pill ${online ? (swReady ? "ready" : "") : "offline"}`}
              title="ประมวลผลในเครื่องทั้งหมด"
            >
              <span className="status-dot" />
              <span className="status-pill-text-hide">
                {online ? (swReady ? "Offline Ready" : "Local") : "Offline"}
              </span>
            </span>

            <span id="model-status" className={`status-pill ${modelReady ? "ready" : ""}`}>
              <span className="status-dot" />
              {modelReady
                ? `${activeProvider.toUpperCase()}${fromCache ? " · Cached" : ""}`
                : modelLoading
                  ? "Loading"
                  : "Standby"}
            </span>

            <button
              id="btn-settings"
              type="button"
              className="icon-btn"
              aria-label="ตั้งค่า"
              aria-expanded={showSettings}
              onClick={() => setShowSettings((v) => !v)}
            >
              <SettingsIcon />
            </button>
          </div>
        </div>
      </header>

      <main className="feed-container">
        {/* Compact Settings Drawer */}
        {showSettings && (
          <section className="settings-drawer" aria-label="การตั้งค่า">
            <div className="settings-row">
              <label htmlFor="provider-select">Backend ประมวลผล</label>
              <select
                id="provider-select"
                className="settings-select"
                value={provider}
                onChange={(e) => handleProviderChange(e.target.value as ExecutionProviderMode)}
                disabled={processing || modelLoading}
              >
                <option value="wasm">WASM CPU (แนะนำ)</option>
                <option value="webgpu">WebGPU (ทดลอง)</option>
              </select>
            </div>
            <div className="settings-row">
              <label htmlFor="toggle-autorun">อ่านอัตโนมัติหลังเลือกรูป</label>
              <input
                id="toggle-autorun"
                type="checkbox"
                checked={autoRun}
                onChange={(e) => setAutoRun(e.target.checked)}
              />
            </div>
            <div className="settings-row">
              <span style={{ color: "var(--text-muted)" }}>
                Cache ในเครื่อง: {cacheFiles > 0 ? `${cacheFiles} ไฟล์ (${formatBytes(cacheBytes)})` : "ว่าง"}
              </span>
              <button
                id="btn-clear-cache"
                type="button"
                className="btn btn-sm btn-danger-soft"
                onClick={handleClearCache}
                disabled={processing || cacheFiles === 0}
              >
                ล้าง Cache
              </button>
            </div>
          </section>
        )}

        {/* Model Loading / Error Strip */}
        {(modelLoading || errorMessage) && (
          <div id="status-bar" className={`progress-banner ${errorMessage ? "error" : ""}`}>
            <span>{errorMessage ?? statusMessage}</span>
            {modelLoading && (
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${Math.round(modelProgress * 100)}%` }} />
              </div>
            )}
          </div>
        )}

        {/* Empty State: Super Easy Instagram-Like Upload / Camera Card */}
        {!imageSize ? (
          <section
            id="dropzone"
            className={`upload-card ${dragging ? "dragging" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              const file = e.dataTransfer.files?.[0];
              if (file) void loadImageFile(file);
            }}
          >
            <div className="upload-icon-circle">
              <CameraIcon size={32} />
            </div>

            <div className="upload-title">ถ่ายหรือเลือกรูปเพื่ออ่านข้อความ</div>
            <p className="upload-desc">
              เลือกรูปแล้วระบบจะอ่านข้อความภาษาไทยให้ทันที ทำงานในเครื่อง 100%
            </p>

            <div className="upload-cta-stack">
              <button
                id="btn-camera"
                type="button"
                className="btn btn-primary btn-pill"
                onClick={() => cameraInputRef.current?.click()}
              >
                <CameraIcon size={19} />
                ถ่ายรูป
              </button>

              <button
                id="btn-upload"
                type="button"
                className="btn btn-pill"
                onClick={() => fileInputRef.current?.click()}
              >
                <ImageIcon size={19} />
                เลือกจากคลังภาพ / ไฟล์
              </button>
            </div>

            <div className="sample-link-row">
              <button
                id="btn-sample"
                type="button"
                className="btn btn-text"
                onClick={handleLoadSample}
              >
                ลองด้วยภาพตัวอย่าง
              </button>
            </div>

            <div className="trust-line">
              รองรับ PNG, JPG, WEBP · ไม่ส่งภาพออกนอกเครื่อง · Apache-2.0
            </div>
          </section>
        ) : (
          /* Post-Style Image + Caption Result Layout */
          <div className="post-layout">
            {/* Image Card */}
            <section className="post-card" aria-label="ภาพต้นฉบับและกรอบข้อความ">
              <div
                className="media-wrap"
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragging(false);
                  const file = e.dataTransfer.files?.[0];
                  if (file) void loadImageFile(file);
                }}
              >
                <canvas ref={canvasRef} id="preview-canvas" className="preview-canvas" />

                <div className="media-overlay-top">
                  <div className="media-overlay-chips">
                    <button
                      id="toggle-boxes"
                      type="button"
                      className={`media-chip ${showBoxes ? "active" : ""}`}
                      onClick={() => setShowBoxes((v) => !v)}
                    >
                      กรอบ
                    </button>
                    {showBoxes && (
                      <button
                        id="toggle-words"
                        type="button"
                        className={`media-chip ${showWords ? "active" : ""}`}
                        onClick={() => setShowWords((v) => !v)}
                      >
                        คำ
                      </button>
                    )}
                  </div>

                  <button
                    id="btn-clear"
                    type="button"
                    className="media-chip"
                    onClick={handleClearImage}
                    aria-label="ปิดภาพ"
                    disabled={processing}
                  >
                    <CloseIcon />
                  </button>
                </div>

                {processing && (
                  <div className="scan-overlay" role="status" aria-live="polite">
                    <div className="spinner" />
                    <span>{statusMessage}</span>
                  </div>
                )}
              </div>

              <div className="post-actions">
                <div className="post-action-buttons">
                  <button
                    id="btn-copy"
                    type="button"
                    className="btn btn-primary btn-sm btn-pill"
                    onClick={handleCopy}
                    disabled={!result?.text}
                  >
                    <CopyIcon size={15} />
                    {copied ? "คัดลอกแล้ว" : "คัดลอก"}
                  </button>

                  {canShare && (
                    <button
                      id="btn-share"
                      type="button"
                      className="btn btn-sm btn-pill"
                      onClick={handleShare}
                      disabled={!result?.text}
                    >
                      <ShareIcon size={15} />
                      แชร์
                    </button>
                  )}

                  <button
                    id="btn-run-ocr"
                    type="button"
                    className="btn btn-sm btn-pill"
                    onClick={handleRunOcr}
                    disabled={processing}
                  >
                    {processing ? "กำลังอ่าน…" : "อ่านอีกครั้ง"}
                  </button>
                </div>

                <span id="metric-time" className="post-meta">
                  {result
                    ? `${(result.timing.total_ms / 1000).toFixed(2)}s · ${avgConfidence !== null ? `${avgConfidence.toFixed(1)}%` : "—"}`
                    : `${imageSize.w}×${imageSize.h}`}
                </span>
              </div>
            </section>

            {/* Caption / Extracted Text Card */}
            <section className="post-card" aria-label="ข้อความที่อ่านได้">
              <div className="caption-body">
                <div className="caption-header">
                  <span>ข้อความที่อ่านได้</span>
                  <span id="metric-lines" style={{ fontFamily: "var(--font-mono)" }}>
                    {result ? `${result.lines.length} บรรทัด` : processing ? "กำลังประมวลผล…" : "รออ่าน"}
                  </span>
                </div>

                <textarea
                  id="ocr-output-text"
                  className="result-textarea"
                  value={result?.text ?? ""}
                  readOnly
                  placeholder={processing ? "กำลังอ่านข้อความภาษาไทย..." : "กดปุ่ม อ่านอีกครั้ง เพื่อเริ่ม"}
                />

                {result && result.lines.length > 0 ? (
                  <details className="lines-details">
                    <summary>ดูทีละบรรทัด ({result.lines.length})</summary>
                    <div className="lines-list">
                      {result.lines.map((line, idx) => (
                        <div
                          key={`${idx}-${line.row}`}
                          className={`line-item ${selectedLine === idx ? "active" : ""}`}
                          onClick={() => setSelectedLine(selectedLine === idx ? null : idx)}
                        >
                          <span>{line.text}</span>
                          <span className="line-conf">{(line.confidence * 100).toFixed(1)}%</span>
                        </div>
                      ))}
                    </div>
                  </details>
                ) : (
                  result && (
                    <div className="empty-caption">ไม่พบข้อความที่ผ่านเกณฑ์ความเชื่อมั่น</div>
                  )
                )}
              </div>
            </section>
          </div>
        )}
      </main>

      {/* Sticky Thumb-Friendly Mobile Bottom Bar */}
      <nav className="bottom-bar" aria-label="เมนูหลักบนมือถือ">
        <button
          type="button"
          className="bottom-item"
          onClick={() => fileInputRef.current?.click()}
          disabled={processing}
        >
          <ImageIcon size={21} />
          <span>คลังภาพ</span>
        </button>

        <button
          type="button"
          className="bottom-camera-btn"
          aria-label="ถ่ายรูปอ่านข้อความ"
          onClick={() => cameraInputRef.current?.click()}
          disabled={processing}
        >
          <CameraIcon size={24} />
        </button>

        {result?.text ? (
          <button
            type="button"
            className="bottom-item"
            onClick={handleCopy}
          >
            <CopyIcon size={20} />
            <span>{copied ? "คัดลอกแล้ว" : "คัดลอก"}</span>
          </button>
        ) : (
          <button
            type="button"
            className="bottom-item"
            onClick={handleLoadSample}
            disabled={processing}
          >
            <span style={{ fontSize: 16, fontWeight: 700, lineHeight: "20px" }}>ก</span>
            <span>ตัวอย่าง</span>
          </button>
        )}
      </nav>
    </>
  );
}
