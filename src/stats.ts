// Deterministic statistical primitives shared by the estimation layer.
//
// Probabilities here are computations over recorded counts and finite
// distributions, never dice rolls. Exactly representable quantities (Beta
// posteriors, binomial tails, expectations) use bigint rationals; entropies and
// Wilson intervals use the platform's deterministic IEEE-754 math and are only
// used to rank/compare decisions that are still reported with provenance.

import {
  rat, formatRational, compareRationals,
  type Rational, type Smooth, type BetaCounts,
  UNIFORM_PRIOR, betaPosterior,
} from './posterior.js';

export {
  rat, formatRational, compareRationals, betaPosterior, UNIFORM_PRIOR,
};
export {
  log2Bounds, lnBounds, entropyBounds,
  type RationalBounds,
} from './certified-math.js';
export {
  BetaBernoulli, betaBernoulli, compoundCredit, vanDerCorput, betaBinomialEValue,
  type BetaBinomialEValueResult,
} from './sequential.js';
export type { Rational, Smooth, BetaCounts };

const roundBits = (value: number): number => Math.round(value * 1e9) / 1e9;

function rationalNumber(r: Rational): number {
  return Number(r.num) / Number(r.den);
}

/** Exact sum of rational probabilities. */
export function sumRationals(list: readonly Rational[]): Rational {
  let num = 0n;
  let den = 1n;
  for (const r of list) {
    num = num * r.den + r.num * den;
    den *= r.den;
  }
  return rat(num, den);
}

/** Normalize non-negative integer/ rational weights into an exact distribution. */
export function normalizeDistribution(weights: readonly Rational[]): Rational[] {
  const positive = weights.map((w) => (w.num < 0n ? rat(0n, 1n) : w));
  const total = sumRationals(positive);
  if (total.num <= 0n) return [];
  return positive.map((w) => rat(w.num * total.den, w.den * total.num));
}

/** Build a distribution from non-negative integer counts. */
export function distributionFromCounts(counts: readonly (number | bigint)[]): Rational[] {
  const weights = counts.map((n) => rat(typeof n === 'bigint' ? (n < 0n ? 0n : n) : BigInt(Math.max(0, Math.floor(n))), 1n));
  return normalizeDistribution(weights);
}

/** Exact Beta-smoothed success probability plus its sample size. */
export function betaEstimate(
  successes: number | bigint,
  failures: number | bigint,
  prior: Smooth = UNIFORM_PRIOR,
): { p: Rational; probability: number; successes: bigint; trials: bigint; samples: number; source: 'beta-posterior' } {
  const s = typeof successes === 'bigint' ? successes : BigInt(Math.max(0, Math.floor(successes)));
  const f = typeof failures === 'bigint' ? failures : BigInt(Math.max(0, Math.floor(failures)));
  const trials = s + f;
  const p = betaPosterior({ successes: s, trials }, prior);
  return {
    p,
    probability: Number(formatRational(p, 6)),
    successes: s,
    trials,
    samples: Number(trials),
    source: 'beta-posterior',
  };
}

/**
 * Shannon entropy in bits over an exact rational distribution.
 * Zero-probability outcomes contribute nothing; an empty distribution is 0.
 */
export function entropyBits(probs: readonly Rational[]): number {
  const dist = normalizeDistribution(probs);
  let h = 0;
  for (const p of dist) {
    if (p.num <= 0n) continue;
    const x = rationalNumber(p);
    if (x > 0) h -= x * Math.log2(x);
  }
  return roundBits(Math.max(0, h));
}

/**
 * Expected information gain (in bits) of asking a question whose outcomes are
 * `groups` of indices into the prior distribution. Deterministic and bounded.
 */
export function informationGainBits(
  prior: readonly Rational[],
  groups: readonly (readonly number[])[],
): number {
  const dist = normalizeDistribution(prior);
  if (!dist.length || !groups.length) return 0;
  const before = entropyBits(dist);
  let after = 0;
  const seen = new Set<number>();
  for (const group of groups) {
    const idxs = [...new Set(group)].filter((i) => i >= 0 && i < dist.length && !seen.has(i));
    if (!idxs.length) continue;
    for (const i of idxs) seen.add(i);
    const mass = sumRationals(idxs.map((i) => dist[i]!));
    if (mass.num <= 0n) continue;
    const conditional = normalizeDistribution(idxs.map((i) => dist[i]!));
    after += rationalNumber(mass) * entropyBits(conditional);
  }
  return roundBits(Math.max(0, before - after));
}

/** A ranked candidate with exact posterior weight and confidence labels. */
export interface RankedCandidate<T> {
  item: T;
  p: Rational;
  probability: number;
  rank: number;
}

/** Sort candidates by exact posterior probability, deterministic tie-break. */
export function rankByPosterior<T>(
  items: readonly T[],
  weightOf: (item: T, index: number) => Rational,
  tieKey?: (item: T, index: number) => string,
): RankedCandidate<T>[] {
  const weights = items.map((item, i) => weightOf(item, i));
  const probs = normalizeDistribution(weights);
  const rows = items.map((item, i) => ({
    item,
    p: probs[i] ?? rat(0n, 1n),
    probability: 0,
    rank: i,
  }));
  rows.sort((a, b) => compareRationals(b.p, a.p)
    || (tieKey ? tieKey(a.item, a.rank).localeCompare(tieKey(b.item, b.rank)) : a.rank - b.rank));
  return rows.map((row, i) => ({
    ...row,
    probability: Number(formatRational(row.p, 6)),
    rank: i,
  }));
}

/**
 * Wilson score interval for a binomial proportion. `zNum/zDen` is the normal
 * quantile (default 1.96 for 95%). Returns deterministic numeric bounds plus
 * the exact rational center.
 */
export function wilsonInterval(
  successes: number | bigint,
  trials: number | bigint,
  zNum: number | bigint = 196n,
  zDen: number | bigint = 100n,
): { low: number; high: number; center: Rational; samples: number } {
  const s = Number(successes);
  const n = Number(trials);
  if (!Number.isFinite(n) || n <= 0) return { low: 0, high: 1, center: rat(1n, 2n), samples: 0 };
  const k = Math.max(0, Math.min(n, Number.isFinite(s) ? s : 0));
  const z = Number(zNum) / Number(zDen);
  const z2 = z * z;
  const phat = k / n;
  const denom = 1 + z2 / n;
  const center = (phat + z2 / (2 * n)) / denom;
  const margin = z * Math.sqrt((phat * (1 - phat) + z2 / (4 * n)) / n) / denom;
  const low = Math.max(0, center - margin);
  const high = Math.min(1, center + margin);
  const centerRat = rat(BigInt(Math.round(center * 1_000_000)), 1_000_000n);
  return { low, high, center: centerRat, samples: n };
}

export {
  clopperPearson, clopperPearsonInterval, clopperPearsonText,
  type ClopperPearsonInterval, type RationalEnclosure,
} from './clopper.js';

export function wilsonLower(
  successes: number | bigint,
  trials: number | bigint,
  zNum: number | bigint = 196n,
  zDen: number | bigint = 100n,
): number {
  return wilsonInterval(successes, trials, zNum, zDen).low;
}

function comb(n: number, k: number): bigint {
  if (k < 0 || k > n) return 0n;
  let kk = Math.min(k, n - k);
  let out = 1n;
  for (let i = 1; i <= kk; i += 1) {
    out = (out * BigInt(n - kk + i)) / BigInt(i);
  }
  return out;
}

function powBig(base: bigint, exp: number): bigint {
  let result = 1n;
  let b = base;
  let e = exp;
  while (e > 0) {
    if (e & 1) result *= b;
    b *= b;
    e >>= 1;
  }
  return result;
}

/**
 * Exact one-sided binomial tail P(X >= successes) for X ~ Binomial(trials, p).
 * Deterministic rational; bounded to 512 trials so it stays practical.
 */
export function binomialTail(
  successes: number | bigint,
  trials: number | bigint,
  pNum: bigint = 1n,
  pDen: bigint = 2n,
): Rational {
  const n = Number(trials);
  const k = Number(successes);
  if (!Number.isFinite(n) || n < 0 || n > 512) {
    return unknownTail();
  }
  if (pDen === 0n || pNum < 0n || pNum > pDen) return unknownTail();
  if (k <= 0) return rat(1n, 1n);
  if (k > n) return rat(0n, 1n);
  const qNum = pDen - pNum;
  let sum = 0n;
  for (let i = k; i <= n; i += 1) {
    sum += comb(n, i) * powBig(pNum, i) * powBig(qNum, n - i);
  }
  return rat(sum, powBig(pDen, n));
}

function unknownTail(): Rational {
  return rat(1n, 1n);
}

/** Compression gain in bits: examples saved minus rule description length. */
export function compressionGainBits(input: {
  trainExamples: number;
  matchBytes: number;
  replaceBytes: number;
  patternBytes?: number;
  residualBytes?: number;
}): { gainBits: number; savedBits: number; ruleBits: number; residualBits: number } {
  const train = Math.max(0, Math.floor(input.trainExamples));
  const matchBytes = Math.max(0, Math.floor(input.matchBytes));
  const replaceBytes = Math.max(0, Math.floor(input.replaceBytes));
  const patternBytes = Math.max(0, Math.floor(input.patternBytes ?? matchBytes));
  const residualBytes = Math.max(0, Math.floor(input.residualBytes ?? 0));
  const savedBits = train * (matchBytes * 8);
  const ruleBits = (patternBytes + replaceBytes) * 8;
  const residualBits = train * residualBytes * 8;
  return { gainBits: roundBits(savedBits - ruleBits - residualBits), savedBits, ruleBits, residualBits };
}
