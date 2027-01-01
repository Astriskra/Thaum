// Exact/certified Clopper-Pearson binomial intervals.
//
// Endpoints are Beta quantiles, generally irrational. Rather than sampling or
// rounding, we solve the exact rational binomial-tail monotonicity equation by
// rational bisection: each endpoint carries a certified rational enclosure
// whose width is 2^-iterations, plus a deterministic display number.

import {
  rat, formatRational, addR, divR, cmpR,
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
      if (den > 0n && num > 0n && num <= den) return rat(num, den);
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
  return rat(BigInt(Math.round(n * 1e6)), 1000000n);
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

/** Exact P(X >= k) for X ~ Binomial(n, p). */
function binomTailGe(n: number, k: number, p: Rational): Rational {
  if (k <= 0) return rat(1n, 1n);
  if (k > n) return rat(0n, 1n);
  const pNum = p.num;
  const qNum = p.den - p.num;
  const denPow = powBig(p.den, n);
  if (pNum <= 0n) return rat(0n, 1n);
  if (qNum <= 0n) return rat(denPow, denPow);
  let term = comb(n, k) * powBig(pNum, k) * powBig(qNum, n - k);
  let sum = term;
  for (let i = k; i < n; i += 1) {
    // term_{i+1} = term_i / qNum * (n-i) * pNum / (i+1), each division exact.
    term = (term / qNum) * BigInt(n - i) * pNum / BigInt(i + 1);
    sum += term;
  }
  return rat(sum, denPow);
}

function binomCdfLe(n: number, k: number, p: Rational): Rational {
  // P(X <= k) = 1 - P(X >= k+1)
  const one = rat(1n, 1n);
  const tail = binomTailGe(n, k + 1, p);
  return rat(one.num * tail.den - tail.num * one.den, one.den * tail.den);
}

function midpoint(lo: Rational, hi: Rational): Rational {
  return divR(addR(lo, hi), rat(2n, 1n));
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
  const half = rat(a.num, a.den * 2n);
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
  // Lower endpoint solves P(X >= k; p) = alpha/2 (0 when k=0).
  let lowLo = zero;
  let lowHi = one;
  if (k > 0) {
    for (let i = 0; i < iters; i += 1) {
      const mid = midpoint(lowLo, lowHi);
      const tail = binomTailGe(n, k, mid);
      if (cmpR(tail, half) < 0) lowLo = mid;
      else lowHi = mid;
    }
  } else {
    lowHi = zero;
  }
  // Upper endpoint solves P(X <= k; p) = alpha/2 (1 when k=n).
  let highLo = zero;
  let highHi = one;
  if (k < n) {
    for (let i = 0; i < iters; i += 1) {
      const mid = midpoint(highLo, highHi);
      const cdf = binomCdfLe(n, k, mid);
      if (cmpR(cdf, half) > 0) highLo = mid;
      else highHi = mid;
    }
  } else {
    highLo = one;
  }
  const lowMid = midpoint(lowLo, lowHi);
  const highMid = midpoint(highLo, highHi);
  const lowNum = Number(lowMid.num) / Number(lowMid.den);
  const highNum = Number(highMid.num) / Number(highMid.den);
  return {
    low: lowNum,
    high: highNum,
    lowEnclosure: { lo: lowLo, hi: lowHi },
    highEnclosure: { lo: highLo, hi: highHi },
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
