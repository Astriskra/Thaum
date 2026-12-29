// Exact sequential inference and code-length primitives.
//
// No randomness and no floating point where a rational decision is owed:
//   * Krichevsky–Trofimov (KT) sequential probability is exact for k=2 and is
//     the Beta-Binomial predictive with a uniform prior;
//   * code lengths are integer brackets around -log2(p);
//   * the betting e-process is an exact nonnegative martingale under H0, valid
//     under continuous monitoring (Ville's inequality);
//   * Fisher's exact 2×2 tail is an exact rational computed with bigints.

import {
  rat, addR, subR, mulR, divR, cmpR, formatRational,
  type Rational,
} from './posterior.js';

export const ZERO = rat(0n, 1n);
export const ONE = rat(1n, 1n);

/** Exact Krichevsky–Trofimov sequential probability for `counts` symbols. */
export function ktProbability(counts: readonly bigint[]): Rational {
  const clean = counts.map((c) => (c < 0n ? 0n : c));
  const k = BigInt(clean.length || 1);
  let num = 1n;
  let den = 1n;
  let n = 0n;
  for (const c of clean) {
    for (let j = 1n; j <= c; j += 1n) num *= 2n * j - 1n;
    n += c;
  }
  for (let j = 0n; j < n; j += 1n) den *= 2n * j + k;
  return rat(num, den);
}

function bitLen(n: bigint): bigint {
  let x = n < 0n ? -n : n;
  let bits = 0n;
  while (x > 0n) { x >>= 1n; bits += 1n; }
  return bits;
}

/** Integer bracket c with p·2^c ≤ 1 < p·2^(c+1), for 0 < p ≤ 1. */
export function codelengthBits(p: Rational): { lo: bigint; hi: bigint } {
  if (p.num <= 0n || p.num > p.den) throw new Error(`codelength requires 0 < p <= 1, got ${p.num}/${p.den}`);
  let c = bitLen(p.den) - bitLen(p.num);
  if (c < 0n) c = 0n;
  while (p.num * (1n << c) > p.den) c -= 1n;
  while (p.num * (1n << (c + 1n)) <= p.den) c += 1n;
  return { lo: c, hi: c + 1n };
}

/** Entropy enclosed in a rational interval: lo ≤ H < hi, with hi-lo < 1 bit. */
export function entropyBitsEnclosed(ps: readonly Rational[]): { lo: Rational; hi: Rational } {
  let total = ZERO;
  for (const p of ps) if (p.num > 0n) total = addR(total, p);
  if (total.num <= 0n) return { lo: ZERO, hi: ZERO };
  let lo = ZERO;
  let hi = ZERO;
  for (const raw of ps) {
    if (raw.num <= 0n) continue;
    const p = divR(raw, total);
    const bits = codelengthBits(p);
    lo = addR(lo, mulR(p, rat(bits.lo, 1n)));
    hi = addR(hi, mulR(p, rat(bits.hi, 1n)));
  }
  return { lo, hi };
}

export interface EBet {
  key: string;
  wealth: Rational;
  n: bigint;
  p0: Rational;
  p1?: Rational;
}

function validProbability(p: Rational, name: string): Rational {
  if (p.num <= 0n || p.num >= p.den) throw new Error(`${name} must be strictly between 0 and 1`);
  return p;
}

/** Kelly-optimal predictable multiplier for alternative `p` against null `p0`. */
export function eLambda(p0: Rational, p: Rational): Rational {
  const nullP = validProbability(p0, 'p0');
  // Clamp alternative into the open interval so the wealth stays nonnegative.
  const alt = p.num <= 0n ? rat(1n, 1_000_000n)
    : p.num >= p.den ? rat(999_999n, 1_000_000n) : p;
  return divR(subR(alt, nullP), mulR(nullP, subR(ONE, nullP)));
}

/** Start an e-process at wealth 1 under null success probability p0. */
export function eBet(p0: Rational = rat(1n, 2n), key = ''): EBet {
  return { key, wealth: ONE, n: 0n, p0: validProbability(p0, 'p0') };
}

/**
 * One predictable step. `x` is 1 for success / 0 for failure, and
 * `posteriorMean` is the alternative probability chosen before seeing x.
 */
export function eStep(b: EBet, x: 0n | 1n | 0 | 1 | boolean, posteriorMean: Rational): EBet {
  const xn = x === 1n || x === 1 || x === true ? ONE : ZERO;
  const lambda = eLambda(b.p0, posteriorMean);
  const factor = addR(ONE, mulR(lambda, subR(xn, b.p0)));
  const wealth = factor.num < 0n ? ZERO : mulR(b.wealth, factor);
  return { ...b, wealth, n: b.n + 1n };
}

export function eSufficient(b: EBet, alpha: Rational): boolean {
  if (alpha.num <= 0n || alpha.num > alpha.den) return false;
  return cmpR(b.wealth, divR(ONE, alpha)) >= 0;
}

/** Run an e-process with a fixed alternative (predictable by construction). */
export function eProcess(
  observations: readonly (0 | 1 | boolean)[],
  opts: { p0?: Rational; p1?: Rational } = {},
): { bet: EBet; bound: Rational; sufficient: (alpha: Rational) => boolean } {
  const p0 = opts.p0 ?? rat(1n, 2n);
  const p1 = opts.p1 ?? rat(3n, 4n);
  let bet = eBet(p0);
  for (const x of observations) bet = eStep(bet, x, p1);
  const bound = bet.wealth.num > 0n ? divR(ONE, bet.wealth) : ONE;
  return { bet, bound, sufficient: (alpha: Rational) => eSufficient(bet, alpha) };
}

/** Exact Fisher 2×2 hypergeometric tail P(X >= a) in ℤ. */
export function fisherExact(a: bigint, b: bigint, c: bigint, d: bigint): Rational {
  const aa = a < 0n ? 0n : a;
  const bb = b < 0n ? 0n : b;
  const cc = c < 0n ? 0n : c;
  const dd = d < 0n ? 0n : d;
  const n = aa + bb + cc + dd;
  const r1 = aa + bb;
  const c1 = aa + cc;
  const choose = (nn: bigint, kk: bigint): bigint => {
    if (kk < 0n || kk > nn) return 0n;
    let k = kk > nn - kk ? nn - kk : kk;
    let out = 1n;
    for (let i = 1n; i <= k; i += 1n) out = (out * (nn - k + i)) / i;
    return out;
  };
  let tail = 0n;
  const upper = r1 < c1 ? r1 : c1;
  for (let x = aa; x <= upper; x += 1n) tail += choose(r1, x) * choose(n - r1, c1 - x);
  const total = choose(n, c1);
  return total === 0n ? ONE : rat(tail, total);
}

/** Convenience: two-sided Fisher p-value (minimum of both tails, capped at 1). */
export function fisherTwoSided(a: bigint, b: bigint, c: bigint, d: bigint): Rational {
  const right = fisherExact(a, b, c, d);
  const left = fisherExact(b, a, d, c);
  const twice = mulR(rat(2n, 1n), cmpR(right, left) <= 0 ? right : left);
  return cmpR(twice, ONE) > 0 ? ONE : twice;
}

/** Exact code-length score for a rational probability; included for reports. */
export function codeLengthText(p: Rational): string {
  const bits = codelengthBits(p);
  return `[${bits.lo}, ${bits.hi}) bits (p=${formatRational(p, 6)})`;
}
