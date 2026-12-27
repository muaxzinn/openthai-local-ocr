/**
 * Core types for OpenThai 2.2 Local-First Browser OCR Engine.
 * Mirrors the exact structures returned by vendor/openthai-ref/runtime/line_engine.py.
 */

export type Point2D = [number, number];
/** 4 corner points ordered: top-left, top-right, bottom-right, bottom-left. */
export type QuadBox = [Point2D, Point2D, Point2D, Point2D];

/** 3x3 row-major homogeneous transform matrix. */
export type Mat3 = [
  number, number, number,
  number, number, number,
  number, number, number,
];

/** Interleaved pixel buffer matching OpenCV semantics (channels = 3 -> BGR, channels = 1 -> Gray). */
export interface ImageBuffer {
  readonly width: number;
  readonly height: number;
  readonly channels: 1 | 3;
  readonly data: Uint8Array;
}

/** (char, x0_share, x1_share, prob) from CTC greedy decoding. */
export type CharSpan = [string, number, number, number];

export interface RecResult {
  text: string;
  confidence: number;
  chars: CharSpan[] | null;
}

export interface WordEntry {
  text: string;
  confidence: number;
  box: QuadBox;
}

export interface LineEntry {
  text: string;
  confidence: number;
  row: number;
  box: QuadBox;
  words: WordEntry[];
}

export interface DroppedLineEntry {
  text: string;
  confidence: number;
  row: number;
  box: QuadBox;
  reason: string;
}

export interface OcrTiming {
  det_ms: number;
  rec_ms: number;
  judge9_ms: number;
  total_ms: number;
  n_lines: number;
}

export interface OcrResult {
  text: string;
  lines: LineEntry[];
  dropped: DroppedLineEntry[];
  text_angle: number;
  rotation: number;
  dewarp: null;
  timing: OcrTiming;
  provider: ExecutionProviderMode;
}

export type ExecutionProviderMode = "wasm" | "webgpu";

export interface OcrConfig {
  det: {
    limit: number;
    thresh: number;
    box_thresh: number;
    unclip: number;
    min_size: number;
    max_candidates: number;
    v_pad: number;
    short_pad: number;
    rescan_below: number;
    rescan_target: number;
    rescan_max: number;
    split_gap: number;
  };
  rec: {
    height: number;
    max_w: number;
    batch: number;
    drop_below: number;
    min_chars: number;
    min_chars_digits: number | null;
    min_chars_digits_height: number;
    min_chars_latin: boolean;
    junk_below: number;
    junk_invalid: number;
    color: "flatten" | "gray" | "gray_inv" | "stretch" | "bgr";
  };
  ori: {
    enabled: boolean;
    sample: number;
    flip_below: number;
    flip_margin: number;
    deskew_above: number;
  };
  marks: {
    enabled: boolean;
    max_gap: number;
    max_ext: number;
    max_height: number;
    margin: number;
    page_share: number;
    page_min: number;
    keep_base: boolean;
  };
  cols: {
    list_rep: number;
    list_facing: number;
    list_max_w: number;
    list_enum: number;
  };
  rec2: {
    file: string;
    min_mixed: number;
  };
  judge9: {
    file: string;
    threshold: number;
  };
  pre: {
    dewarp: boolean;
    dewarp_dir: string;
    dewarp_backend: "uvdoc" | "monkey";
  };
  join: {
    thai_no_space: boolean;
    decimal_comma: boolean;
    paragraphs: boolean;
    paragraph_gap: number;
  };
  runtime: {
    ort_low_memory: boolean;
  };
}

/** Minimal tensor runner interface so every OCR module is testable with mocks or real ORT sessions. */
export interface TensorRunner {
  readonly inputName: string;
  readonly outputName: string;
  runFloat32(data: Float32Array, dims: number[]): Promise<{ data: Float32Array; dims: number[] }>;
  dispose?(): Promise<void> | void;
}
