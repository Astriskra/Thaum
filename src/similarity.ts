// Deterministic near-duplicate hints (never a substitute for exact replay).
//
// Exact idempotency stays a sha1 over canonical operation text; this module
// provides only an LSH/minhash hint so a near-identical retry can be pointed
// at the earlier transaction for a human to inspect. Nothing here can replay
// or suppress a write: `replayOf` remains byte-exact.

import { createHash } from 'node:crypto';

const SHINGLE_RE = /\s+/g;
const DEFAULT_BANDS = 8;
const DEFAULT_ROWS = 4;

function shinglesOf(text: string, cap = 1024): string[] {
  const normalized = String(text ?? '').replace(SHINGLE_RE, ' ').trim();
  if (!normalized) return [];
  if (normalized.length <= 3) return [normalized];
  const set = new Set<string>();
  for (let i = 0; i + 3 <= normalized.length && set.size < cap; i += 1) {
    set.add(normalized.slice(i, i + 3));
  }
  return [...set].sort();
}

function hash32(value: string, seed: number): number {
  const d = createHash('sha1').update(`${seed}\u0000${value}`).digest();
  return d.readUInt32BE(0);
}

/** Minhash bands for LSH blocking; same text yields the same bands. */
export function lshBands(text: string, bands = DEFAULT_BANDS, rows = DEFAULT_ROWS): string[] {
  const sh = shinglesOf(text);
  if (!sh.length) return [];
  const out: string[] = [];
  for (let b = 0; b < bands; b += 1) {
    const mins: number[] = [];
    for (let r = 0; r < rows; r += 1) {
      const seed = (b * rows + r + 1) | 0;
      let min = 0xffffffff;
      for (const s of sh) {
        const h = hash32(s, seed);
        if (h < min) min = h;
      }
      mins.push(min);
    }
    out.push(`${b}:${mins.map((n) => n.toString(16)).join(':')}`);
  }
  return out;
}

/** Fraction of matching LSH bands (deterministic, numeric hint only). */
export function lshBandSimilarity(a: readonly string[], b: readonly string[]): number {
  if (!a.length || !b.length) return 0;
  const setB = new Set(b);
  let hits = 0;
  for (const band of a) if (setB.has(band)) hits += 1;
  return Math.round((hits / Math.max(a.length, b.length)) * 10000) / 10000;
}

/** Exact Jaccard similarity over character 3-gram shingles, as a 0..1 hint. */
export function similarityScore(a: string, b: string): number {
  const sa = new Set(shinglesOf(a));
  const sb = new Set(shinglesOf(b));
  if (!sa.size && !sb.size) return 1;
  if (!sa.size || !sb.size) return 0;
  let inter = 0;
  for (const s of sa) if (sb.has(s)) inter += 1;
  const union = sa.size + sb.size - inter;
  return union ? Math.round((inter / union) * 10000) / 10000 : 0;
}
