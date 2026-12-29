// Exact Gittins index intervals for sequential repair strategies.
//
// A Beta posterior mean is myopic for a sequential choice problem. The Gittins
// index is the certainty-equivalent reward at which one is indifferent between
// pulling a strategy and retiring for a known sure thing. With rational reward
// and discount arithmetic the value recursion is a finite DAG (a+b strictly
// increases until the horizon), so the index can be bracketed by exact rational
// bisection — no sampling, no Thompson dice, no floating point decisions.

import {
  rat, addR, subR, mulR, divR, cmpR,
  type Rational,
} from './posterior.js';

export interface GittinsIndex {
  lo: Rational;
  hi: Rational;
  gamma: Rational;
  horizon: bigint;
  iterations: number;
}

export interface GittinsOptions {
  /** Per-step discount γ in (0,1); default 4/5. */
  gamma?: Rational;
  /** Finite horizon (a+b never decreases); default counts + 8, capped at 32. */
  horizon?: bigint;
  /** Bisection steps; default 20 (bracket width 2^-20). */
  iterations?: number;
}

const ZERO = rat(0n, 1n);
const ONE = rat(1n, 1n);
const DEFAULT_GAMMA = rat(4n, 5n);
const DEFAULT_ITERATIONS = 20;
const MAX_HORIZON = 32n;
const cache = new Map<string, GittinsIndex>();

function validGamma(gamma: Rational): Rational {
  if (gamma.num <= 0n || gamma.num >= gamma.den) {
    throw new Error('gittins gamma must be strictly between 0 and 1');
  }
  return gamma;
}

/**
 * Value V(a,b;c) of a Beta-Bernoulli arm with a successes and b failures when a
 * known sure-thing pays c each step and continuation is discounted by γ.
 */
function armValue(
  a: bigint,
  b: bigint,
  c: Rational,
  gamma: Rational,
  horizon: bigint,
  memo: Map<string, Rational>,
): Rational {
  const key = `${a}:${b}`;
  const hit = memo.get(key);
  if (hit) return hit;
  const oneMinusGamma = subR(ONE, gamma);
  const retire = divR(c, oneMinusGamma);
  const p = rat(a, a + b);
  let value: Rational;
  if (a + b >= horizon) {
    const immediate = divR(p, oneMinusGamma);
    value = cmpR(retire, immediate) >= 0 ? retire : immediate;
  } else {
    const win = addR(ONE, mulR(gamma, armValue(a + 1n, b, c, gamma, horizon, memo)));
    const lose = mulR(gamma, armValue(a, b + 1n, c, gamma, horizon, memo));
    const pull = addR(mulR(p, win), mulR(subR(ONE, p), lose));
    value = cmpR(retire, pull) >= 0 ? retire : pull;
  }
  memo.set(key, value);
  return value;
}

/**
 * Bracket the Gittins index ν(a,b) = sup { c : V(a,b;c) > c/(1-γ) } by exact
 * rational bisection. Requires a+b > 0 (an arm with no trials has index 1).
 */
export function gittinsIndex(a: bigint, b: bigint, opts: GittinsOptions = {}): GittinsIndex {
  const aa = a < 0n ? 0n : a;
  const bb = b < 0n ? 0n : b;
  const gamma = validGamma(opts.gamma ?? DEFAULT_GAMMA);
  const iterationsRaw = Number(opts.iterations ?? DEFAULT_ITERATIONS);
  const iterations = Number.isFinite(iterationsRaw)
    ? Math.max(1, Math.min(32, Math.floor(iterationsRaw)))
    : DEFAULT_ITERATIONS;
  if (aa + bb === 0n) {
    return { lo: ZERO, hi: ONE, gamma, horizon: 0n, iterations: 0 };
  }
  const horizon = opts.horizon && opts.horizon > 0n
    ? (opts.horizon > MAX_HORIZON ? MAX_HORIZON : opts.horizon)
    : (() => {
        const h = aa + bb + 8n;
        return h > MAX_HORIZON ? MAX_HORIZON : h;
      })();
  const cacheKey = `${aa}:${bb}:${gamma.num}/${gamma.den}:${horizon}:${iterations}`;
  const cached = cache.get(cacheKey);
  if (cached) return cached;
  let lo = ZERO;
  let hi = ONE;
  const oneMinusGamma = subR(ONE, gamma);
  for (let i = 0; i < iterations; i += 1) {
    const mid = divR(addR(lo, hi), rat(2n, 1n));
    const memo = new Map<string, Rational>();
    const value = armValue(aa, bb, mid, gamma, horizon, memo);
    const retire = divR(mid, oneMinusGamma);
    if (cmpR(value, retire) > 0) lo = mid;
    else hi = mid;
  }
  const result: GittinsIndex = { lo, hi, gamma, horizon, iterations };
  if (cache.size > 4096) cache.clear();
  cache.set(cacheKey, result);
  return result;
}

export function gittinsIntervalsOverlap(a: GittinsIndex, b: GittinsIndex): boolean {
  // [lo,hi] intervals overlap iff a.lo <= b.hi and b.lo <= a.hi.
  return cmpR(a.lo, b.hi) <= 0 && cmpR(b.lo, a.hi) <= 0;
}

export function clearGittinsCache(): void {
  cache.clear();
}
