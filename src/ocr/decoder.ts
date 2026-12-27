import type { CharSpan, OcrConfig, RecResult } from "./types";

/**
 * Module 7: TextDecoder
 * Exact port of:
 * - vendor/openthai-ref/runtime/thai_norm.py
 * - LineOCR._ctc_detail / _ctc
 * - fix_scripts / _decimal_comma
 * - invalid_share / _drop_reason / _base / _digits
 */

// Legacy Thai glyph variants (U+F700-F71A) -> standard Unicode code points
const PUA_MAP: Record<number, number> = {
  0xf700: 0x0e10, 0xf701: 0x0e34, 0xf702: 0x0e35, 0xf703: 0x0e36, 0xf704: 0x0e37,
  0xf705: 0x0e48, 0xf706: 0x0e49, 0xf707: 0x0e4a, 0xf708: 0x0e4b, 0xf709: 0x0e4c,
  0xf70a: 0x0e48, 0xf70b: 0x0e49, 0xf70c: 0x0e4a, 0xf70d: 0x0e4b, 0xf70e: 0x0e4c,
  0xf70f: 0x0e0d, 0xf710: 0x0e31, 0xf711: 0x0e4d, 0xf712: 0x0e47, 0xf713: 0x0e48,
  0xf714: 0x0e49, 0xf715: 0x0e4a, 0xf716: 0x0e4b, 0xf717: 0x0e4c, 0xf718: 0x0e38,
  0xf719: 0x0e39, 0xf71a: 0x0e3a,
};

const DROP_CODEPOINTS = new Set([
  0x200b, // ZWSP
  0x200c, // ZWNJ
  0x200d, // ZWJ
  0x2060, // WJ
  0x00ad, // Soft hyphen
  0xfeff, // BOM
]);

const VOWEL_MARKS = new Set(["ั", "ิ", "ี", "ึ", "ื", "ุ", "ู", "ฺ", "็"]);
const TONE_MARKS = new Set(["่", "้", "๊", "๋", "์", "๎"]);
const NIKHAHIT = "ํ";
const ALL_MARKS = new Set([...VOWEL_MARKS, ...TONE_MARKS, NIKHAHIT]);

const MARK_RUN_RE = /[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E]{2,}/g;
const SARA_AM_RE = /([่-๋]?)ํ([่-๋]?)า/g;
const SPACES_RE = /[ \t\f\v]+/g;

const LONE_W_RE = /(?<![A-Za-z])[Ww](?=\.?[\u0E01-\u0E2E\u0E40-\u0E44])/g;
const ZERO_IN_THAI_RE = /(?<=[๐-๙])[Oo0]|[Oo0](?=[๐-๙])/g;
export const DECIMAL_COMMA_RE = /(?<![\d.,])(\d{1,3}(?:,\d{3})*),(\d{2})(?![\d.,])/g;

const DIGITS = new Set("0123456789๐๑๒๓๔๕๖๗๘๙");
const LATIN = new Set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz");
const INVALID_MARKS = new Set([
  "\u0e31", "\u0e34", "\u0e35", "\u0e36", "\u0e37", "\u0e38", "\u0e39", "\u0e3a",
  "\u0e47", "\u0e48", "\u0e49", "\u0e4a", "\u0e4b", "\u0e4c", "\u0e4d", "\u0e4e",
]);
const LEADING_VOWELS = new Set(["\u0e40", "\u0e41", "\u0e42", "\u0e43", "\u0e44"]);
const BASE_MARK_RE = /[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E\s]/g;

function translateThai(text: string): string {
  let out = "";
  for (const ch of text) {
    const cp = ch.codePointAt(0)!;
    if (DROP_CODEPOINTS.has(cp)) continue;
    if (cp === 0x00a0) {
      out += " ";
    } else if (cp in PUA_MAP) {
      out += String.fromCodePoint(PUA_MAP[cp]);
    } else {
      out += ch;
    }
  }
  return out;
}

function orderMarks(run: string): string {
  const rank = (c: string) => (VOWEL_MARKS.has(c) ? 0 : TONE_MARKS.has(c) ? 1 : ALL_MARKS.has(c) ? 2 : 3);
  const chars = Array.from(run).sort((a, b) => rank(a) - rank(b));
  const out: string[] = [];
  for (const ch of chars) {
    if (out.length === 0 || out[out.length - 1] !== ch) {
      out.push(ch);
    }
  }
  return out.join("");
}

/** Exact port of runtime/thai_norm.py canonical(). Never uses NFKC! */
export function canonical(text: string | null | undefined): string {
  let s = translateThai(text ?? "").normalize("NFC");
  s = s.replace(MARK_RUN_RE, (m) => orderMarks(m));
  s = s.replace(SARA_AM_RE, "$1$2ำ");
  s = s.replaceAll("\u0e40\u0e40", "\u0e41").replaceAll("\u0e33\u0e33", "\u0e33");
  s = s.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  return s
    .split("\n")
    .map((line) => line.replace(SPACES_RE, " ").trim())
    .join("\n")
    .trim();
}

export function fixScripts(text: string): string {
  return text.replace(LONE_W_RE, "พ").replace(ZERO_IN_THAI_RE, "๐");
}

export function applyDecimalComma(text: string): string {
  return text.replace(DECIMAL_COMMA_RE, "$1.$2");
}

export function isThaiChar(ch: string): boolean {
  return ch >= "\u0e00" && ch <= "\u0e7f";
}

export function isThaiConsonant(ch: string): boolean {
  return ch >= "\u0e01" && ch <= "\u0e2e";
}

export function extractDigits(text: string): string {
  let out = "";
  for (const ch of text) {
    if (DIGITS.has(ch)) out += ch;
  }
  return out;
}

export function baseText(text: string): string {
  return text.replaceAll("ำ", "า").replace(BASE_MARK_RE, "");
}

/** Exact port of invalid_share() from line_engine.py L833-848. */
export function invalidShare(text: string): number {
  let thai = 0;
  let bad = 0;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (!isThaiChar(ch)) continue;
    thai += 1;
    const prev = i > 0 ? text[i - 1] : " ";
    if (
      INVALID_MARKS.has(ch) &&
      !(isThaiConsonant(prev) || (INVALID_MARKS.has(prev) && i >= 2 && isThaiConsonant(text[i - 2])))
    ) {
      bad += 1;
    } else if (
      LEADING_VOWELS.has(ch) &&
      !(i + 1 < text.length && isThaiConsonant(text[i + 1]))
    ) {
      bad += 1;
    }
  }
  return thai > 0 ? bad / thai : 0.0;
}

/** Exact port of LineOCR._drop_reason() from line_engine.py L1188-1206. */
export function dropReason(
  text: string,
  conf: number,
  cfg: OcrConfig["rec"],
  hratio: number | null = null,
): string | null {
  if (!text) return "empty";
  if (conf < cfg.drop_below) return "low_confidence";
  const bare = text.replaceAll(" ", "");
  let short = cfg.min_chars;
  const allowLatin = cfg.min_chars_latin;
  if (
    cfg.min_chars_digits !== null &&
    bare.length > 0 &&
    Array.from(bare).every((ch) => DIGITS.has(ch) || (allowLatin && LATIN.has(ch))) &&
    (cfg.min_chars_digits_height <= 0 || (hratio !== null && hratio >= cfg.min_chars_digits_height))
  ) {
    short = cfg.min_chars_digits;
  }
  if (bare.length < short) return "too_short";
  if (conf < cfg.junk_below && invalidShare(text) > cfg.junk_invalid) {
    return "invalid_thai";
  }
  return null;
}

/**
 * Greedy CTC decode for a single row [T, C] inside a flat probability buffer.
 * Matches LineOCR._ctc_detail() from line_engine.py L1019-1031.
 */
export function ctcDecodeDetail(
  probs: Float32Array,
  offset: number,
  T: number,
  C: number,
  chars: string[],
  stride: number,
  width: number,
): RecResult {
  const ids = new Int32Array(T);
  const conf = new Float32Array(T);
  for (let t = 0; t < T; t++) {
    const row = offset + t * C;
    let bestId = 0;
    let bestProb = probs[row];
    for (let c = 1; c < C; c++) {
      const p = probs[row + c];
      if (p > bestProb) {
        bestProb = p;
        bestId = c;
      }
    }
    ids[t] = bestId;
    conf[t] = bestProb;
  }

  const spans: CharSpan[] = [];
  let probSum = 0;
  let t = 0;
  while (t < T) {
    let end = t + 1;
    while (end < T && ids[end] === ids[t]) end += 1;
    const id = ids[t];
    if (id !== 0) {
      const ch = id < chars.length ? chars[id] : "";
      const x0 = Math.min(1.0, (t * stride) / width);
      const x1 = Math.min(1.0, (end * stride) / width);
      const p = conf[t];
      spans.push([ch, x0, x1, p]);
      probSum += p;
    }
    t = end;
  }

  return {
    text: spans.map((c) => c[0]).join(""),
    confidence: spans.length > 0 ? probSum / spans.length : 0.0,
    chars: spans,
  };
}
