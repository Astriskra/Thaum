// Deterministic bottom-k (Theta/KMV) distinct-count sketches.
//
// Hashing is SHA-256 truncated to 64 bits with an optional fixed seed; the
// sketch keeps the k smallest hashes and reports an exact count when no hash
// was evicted, otherwise the KMV estimator (k-1)/maxHash * 2^64 as an exact
// rational plus a deterministic display number. No RNG, no sample variance dice.

import { createHash } from 'node:crypto';
import { rat, formatRational, type Rational } from './posterior.js';

const SPACE = 1n << 64n;

export interface ThetaSketch {
  k: number;
  seed: string;
  /** Sorted distinct 64-bit hashes kept in the sketch. */
  hashes: bigint[];
  /** Largest kept hash when full; 2^64 while exact. */
  threshold: bigint;
  /** Deterministic display of threshold (hex without 0x). */
  thresholdHex: string;
}

export interface CardinalityEstimate {
  estimate: Rational;
  estimateNumber: number;
  exact: boolean;
  observed: number;
  k: number;
  /** Order statistic actually used by the KMV estimator (retained hashes). */
  effectiveK: number;
  threshold: string;
  method: 'exact' | 'kmv';
  reason: string;
}

export function hash64(value: string, seed = ''): bigint {
  const digest = createHash('sha256').update(`${seed}\u0000${String(value)}`).digest();
  let out = 0n;
  for (let i = 0; i < 8; i += 1) out = (out << 8n) | BigInt(digest[i]!);
  return out;
}

export function thetaSketch(items: readonly string[], k = 256, seed = ''): ThetaSketch {
  const kk = Math.max(1, Math.min(65536, Math.floor(Number(k) || 256)));
  const set = new Set<bigint>();
  for (const item of items) set.add(hash64(String(item), seed));
  const hashes = [...set].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0)).slice(0, kk);
  const full = set.size > kk;
  const threshold = full && hashes.length ? hashes[hashes.length - 1]! : SPACE;
  return {
    k: kk,
    seed,
    hashes,
    threshold,
    thresholdHex: threshold.toString(16),
  };
}

export function mergeThetaSketches(
  a: ThetaSketch,
  b: ThetaSketch,
  k = Math.max(a.k, b.k),
): ThetaSketch | null {
  if (a.seed !== b.seed) return null;
  const kk = Math.max(1, Math.min(65536, Math.floor(Number(k) || 256)));
  const seed = a.seed;
  const set = new Set<bigint>([...a.hashes, ...b.hashes]);
  const hashes = [...set].sort((x, y) => (x < y ? -1 : x > y ? 1 : 0)).slice(0, kk);
  const full = set.size > kk;
  const threshold = full && hashes.length ? hashes[hashes.length - 1]! : SPACE;
  return { k: kk, seed, hashes, threshold, thresholdHex: threshold.toString(16) };
}

export function estimateThetaSketch(sketch: ThetaSketch): CardinalityEstimate {
  const observed = sketch.hashes.length;
  if (sketch.threshold >= SPACE) {
    const exact = rat(BigInt(observed), 1n);
    return {
      estimate: exact,
      estimateNumber: observed,
      exact: true,
      observed,
      k: sketch.k,
      effectiveK: Math.max(1, observed),
      threshold: sketch.thresholdHex,
      method: 'exact',
      reason: `observed ${observed} distinct hash(es) <= k=${sketch.k}`,
    };
  }
  if (sketch.threshold <= 0n) {
    return {
      estimate: rat(BigInt(observed), 1n),
      estimateNumber: observed,
      exact: false,
      observed,
      k: sketch.k,
      effectiveK: Math.max(1, observed),
      threshold: sketch.thresholdHex,
      method: 'kmv',
      reason: 'degenerate zero threshold; falling back to observed count',
    };
  }
  // KMV unbiased estimator with the retained-hash order statistic. Using the
  // configured k when a mixed-k merge retains fewer hashes biases the estimate.
  const effectiveK = Math.max(1, observed);
  const kMinusOne = BigInt(Math.max(1, effectiveK - 1));
  const est = rat(kMinusOne * SPACE, sketch.threshold);
  return {
    estimate: est,
    estimateNumber: Number(formatRational(est, 6)),
    exact: false,
    observed,
    k: sketch.k,
    effectiveK,
    threshold: sketch.thresholdHex,
    method: 'kmv',
    reason: `KMV (k-1)/U_(k) * 2^64 = ${kMinusOne}/${sketch.threshold} * 2^64 using ${effectiveK} retained hashes`,
  };
}

export function distinctCountEstimate(items: readonly string[], k = 256, seed = ''): CardinalityEstimate {
  return estimateThetaSketch(thetaSketch(items, k, seed));
}
