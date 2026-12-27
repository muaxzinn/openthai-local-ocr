import type { OcrConfig } from "./types";

/**
 * Exact DEFAULTS from vendor/openthai-ref/runtime/line_engine.py (lines 45-141),
 * ready to be overlaid with det.yml PostProcess values and config.json.
 */
export const DEFAULT_OCR_CONFIG: OcrConfig = {
  det: {
    limit: 1280,
    thresh: 0.3,
    box_thresh: 0.6,
    unclip: 1.5,
    min_size: 3,
    max_candidates: 3000,
    v_pad: 0.0,
    short_pad: 0.0,
    rescan_below: 0.0,
    rescan_target: 20.0,
    rescan_max: 3200,
    split_gap: 1.2,
  },
  rec: {
    height: 48,
    max_w: 3200,
    batch: 16,
    drop_below: 0.0,
    min_chars: 1,
    min_chars_digits: null,
    min_chars_digits_height: 0.0,
    min_chars_latin: false,
    junk_below: 0.0,
    junk_invalid: 1.0,
    color: "flatten",
  },
  ori: {
    enabled: true,
    sample: 8,
    flip_below: 0.8,
    flip_margin: 0.15,
    deskew_above: 2.5,
  },
  marks: {
    enabled: true,
    max_gap: 0.35,
    max_ext: 0.9,
    max_height: 0.9,
    margin: 0.0,
    page_share: 0.25,
    page_min: 3,
    keep_base: true,
  },
  cols: {
    list_rep: 0.6,
    list_facing: 0.0,
    list_max_w: 10.0,
    list_enum: 0.0,
  },
  rec2: {
    file: "",
    min_mixed: 1,
  },
  judge9: {
    file: "",
    threshold: 0.95,
  },
  pre: {
    dewarp: false,
    dewarp_dir: "dewarp",
    dewarp_backend: "uvdoc",
  },
  join: {
    thai_no_space: false,
    decimal_comma: false,
    paragraphs: false,
    paragraph_gap: 1.0,
  },
  runtime: {
    ort_low_memory: true,
  },
};

export const DET_MEAN: readonly [number, number, number] = [0.485, 0.456, 0.406];
export const DET_STD: readonly [number, number, number] = [0.229, 0.224, 0.225];

/** Parse the PostProcess block of det.yml without external YAML dependencies. */
export function parseDetYamlPostProcess(yamlText: string): Partial<Record<"thresh" | "box_thresh" | "unclip_ratio", number>> {
  const out: Partial<Record<"thresh" | "box_thresh" | "unclip_ratio", number>> = {};
  let inPost = false;
  for (const raw of yamlText.split(/\r?\n/)) {
    if (raw.startsWith("PostProcess:")) {
      inPost = true;
      continue;
    }
    if (inPost && raw.length > 0 && !raw.startsWith(" ")) {
      break;
    }
    if (!inPost) continue;
    const line = raw.trim();
    const idx = line.indexOf(":");
    if (idx === -1) continue;
    const key = line.slice(0, idx).trim();
    const val = Number(line.slice(idx + 1).trim());
    if (!Number.isFinite(val)) continue;
    if (key === "thresh" || key === "box_thresh" || key === "unclip_ratio") {
      out[key] = val;
    }
  }
  return out;
}

/** Merge DEFAULTS + det.yml PostProcess + config.json + runtime overrides. */
export function buildOcrConfig(
  detYmlText?: string,
  configJson?: Record<string, Record<string, unknown>>,
  overrides?: Record<string, Record<string, unknown>>,
): OcrConfig {
  const cfg: OcrConfig = JSON.parse(JSON.stringify(DEFAULT_OCR_CONFIG));
  if (detYmlText) {
    const pp = parseDetYamlPostProcess(detYmlText);
    if (pp.thresh !== undefined) cfg.det.thresh = pp.thresh;
    if (pp.box_thresh !== undefined) cfg.det.box_thresh = pp.box_thresh;
    if (pp.unclip_ratio !== undefined) cfg.det.unclip = pp.unclip_ratio;
  }
  for (const src of [configJson, overrides]) {
    if (!src) continue;
    for (const [section, values] of Object.entries(src)) {
      if (!values || typeof values !== "object") continue;
      if (section in cfg) {
        Object.assign(cfg[section as keyof OcrConfig] as Record<string, unknown>, values);
      }
    }
  }
  return cfg;
}

/**
 * Parse rec_dict.txt into the CTC class lookup table:
 * index 0 = "" (blank), 1..N = dictionary characters, N+1 = " " (space).
 */
export function parseRecDict(dictText: string): string[] {
  const chars = dictText
    .replace(/\r\n/g, "\n")
    .split("\n")
    .filter((c) => c.length > 0);
  return ["", ...chars, " "];
}
