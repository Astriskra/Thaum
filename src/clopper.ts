// Exact/certified Clopper-Pearson binomial intervals.
//
// Endpoints are Beta quantiles, generally irrational. Rather than sampling or
// rounding, we solve the exact rational binomial-tail monotonicity equation by
// rational bisection: each endpoint carries a certified rational enclosure
// whose width is 2^-iterations, plus a deterministic display number.

import {
  rat, formatRational,
  type Rational,
} from './posterior.js';

export interface RationalEnclosure {
  lo: Rational;
  hi: Rational;
}

export interface ClopperPearsonInterval {
  /** Deterministic display endpoints (midpoint of each enclosure). */
  low: number;
  high: number;
  /** Conservative certified rational bounds (lower endpoint [lo,hi], upper [lo,hi]). */
  lowEnclosure: RationalEnclosure;
  highEnclosure: RationalEnclosure;
  lowRational: Rational;
  highRational: Rational;
  alpha: Rational;
  successes: number;
  trials: number;
  iterations: number;
  /** Always true: the interval is derived from exact tail inequalities. */
  exact: true;
}

function parseAlpha(alpha: Rational | number | string | undefined): Rational {
  if (alpha === undefined) return rat(1n, 20n);
  if (typeof alpha === 'string') {
    const m = /^(\d+)\s*\/\s*(\d+)$/.exec(alpha.trim());
    if (m) {
      const num = BigInt(m[1]);
      const den = BigInt(m[2]);
      if (den > 0n && num > 0n && num < den) return rat(num, den);
    }
    return rat(1n, 20n);
  }
  if (typeof alpha === 'object' && alpha && typeof alpha.num === 'bigint' && typeof alpha.den === 'bigint') {
    if (alpha.den > 0n && alpha.num > 0n && alpha.num < alpha.den) return rat(alpha.num, alpha.den);
    return rat(1n, 20n);
  }
  const n = Number(alpha);
  if (!Number.isFinite(n) || n <= 0 || n >= 1) return rat(1n, 20n);
  for (const den of [20n, 100n, 1000n, 10000n, 1000000n]) {
    const num = BigInt(Math.round(n * Number(den)));
    if (num > 0n && num < den) {
      const r = rat(num, den);
      if (Math.abs(Number(r.num) / Number(r.den) - n) < 1e-12) return r;
    }
  }
  const rounded = BigInt(Math.round(n * 1e6));
  if (rounded <= 0n || rounded >= 1000000n) return rat(1n, 20n);
  return rat(rounded, 1000000n);
}

function comb(n: number, k: number): bigint {
  if (k < 0 || k > n) return 0n;
  let kk = Math.min(k, n - k);
  let out = 1n;
  for (let i = 1; i <= kk; i += 1) out = (out * BigInt(n - kk + i)) / BigInt(i);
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

/** Exact binomial tail numerator P(X >= k; p=m/D) * D^n, optionally stopping once sum > limit. */
function binomTailNum(n: number, k: number, m: bigint, D: bigint, limit?: bigint): bigint {
  if (k <= 0) return powBig(D, n);
  if (k > n) return 0n;
  if (m <= 0n) return 0n;
  const q = D - m;
  if (q <= 0n) return powBig(D, n);
  let term = comb(n, k) * powBig(m, k) * powBig(q, n - k);
  let sum = term;
  if (limit !== undefined && sum > limit) return sum;
  for (let i = k; i < n; i += 1) {
    term = (term / q) * BigInt(n - i) * m / BigInt(i + 1);
    sum += term;
    if (limit !== undefined && sum > limit) return sum;
  }
  return sum;
}

/**
 * Exact Clopper-Pearson interval for `successes` out of `trials`.
 * With `iterations` bisection steps each endpoint is bracketed in width
 * 2^-iterations; returned numeric endpoints are enclosure midpoints.
 */
export function clopperPearsonInterval(
  successes: number | bigint,
  trials: number | bigint,
  alpha: Rational | number | string = rat(1n, 20n),
  iterations = 24,
): ClopperPearsonInterval {
  const n = Math.max(0, Math.min(512, Math.floor(Number(trials))));
  const k = Math.max(0, Math.min(n, Math.floor(Number(successes))));
  const a = parseAlpha(alpha);
  const iters = Math.max(1, Math.min(48, Math.floor(Number(iterations) || 24)));
  const zero = rat(0n, 1n);
  const one = rat(1n, 1n);
  if (n === 0) {
    return {
      low: 0, high: 1,
      lowEnclosure: { lo: zero, hi: zero }, highEnclosure: { lo: one, hi: one },
      lowRational: zero, highRational: one, alpha: a, successes: k, trials: n,
      iterations: iters, exact: true,
    };
  }
  // All bisection points are dyadic p = m / D (D = 2^iters). Comparing the
  // tail/CDF against alpha/2 is an integer cross-multiplication with one
  // precomputed D^n, eliminating per-step gcd reductions on huge rationals.
  const D = 1n << BigInt(iters);
  const denPow = powBig(D, n);
  const halfNum = a.num;
  const halfDen = a.den * 2n;
  // Lower endpoint solves P(X >= k; p) = alpha/2 (0 when k=0).
  let lowLo = 0n;
  let lowHi = D;
  if (k > 0) {
    const lowerTarget = halfNum * denPow;
    const lowerLimit = lowerTarget > 0n ? (lowerTarget - 1n) / halfDen : -1n;
    for (let i = 0; i < iters; i += 1) {
      const mid = (lowLo + lowHi) >> 1n;
      const tailNum = binomTailNum(n, k, mid, D, lowerLimit >= 0n ? lowerLimit : undefined);
      if (tailNum <= lowerLimit) lowLo = mid;
      else lowHi = mid;
    }
  } else {
    lowHi = 0n;
  }
  // Upper endpoint solves P(X <= k; p) = alpha/2 (1 when k=n).
  let highLo = 0n;
  let highHi = D;
  if (k < n) {
    const upperTarget = (halfDen - halfNum) * denPow;
    const upperLimit = upperTarget > 0n ? (upperTarget - 1n) / halfDen : -1n;
    for (let i = 0; i < iters; i += 1) {
      const mid = (highLo + highHi) >> 1n;
      const tailAbove = binomTailNum(n, k + 1, mid, D, upperLimit >= 0n ? upperLimit : undefined);
      if (tailAbove <= upperLimit) highLo = mid;
      else highHi = mid;
    }
  } else {
    highLo = D;
    highHi = D;
  }
  const lowEnclosure = { lo: rat(lowLo, D), hi: rat(lowHi, D) };
  const highEnclosure = { lo: rat(highLo, D), hi: rat(highHi, D) };
  const lowMid = rat(lowLo + lowHi, D * 2n);
  const highMid = rat(highLo + highHi, D * 2n);
  const lowNum = Number(lowMid.num) / Number(lowMid.den);
  const highNum = Number(highMid.num) / Number(highMid.den);
  return {
    low: lowNum,
    high: highNum,
    lowEnclosure,
    highEnclosure,
    lowRational: lowMid,
    highRational: highMid,
    alpha: a,
    successes: k,
    trials: n,
    iterations: iters,
    exact: true,
  };
}

/** Alias for callers that name the distribution directly. */
export const clopperPearson = clopperPearsonInterval;

/** Format an interval compactly for reports/checks. */
export function clopperPearsonText(interval: ClopperPearsonInterval): string {
  return `CP ${interval.successes}/${interval.trials}: [${interval.low.toFixed(6)}, ${interval.high.toFixed(6)}]`
    + ` (alpha=${formatRational(interval.alpha, 4)}, exact enclosure width 2^-${interval.iterations})`;
}
