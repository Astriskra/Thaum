// Certified exact-rational log and entropy enclosures.
//
// No floating point enters a decision: ln(m) for m in [1,2) is bounded with the
// positive atanh series ln(m) = 2*atanh((m-1)/(m+1)), and ln(2) is bounded by
// the same series at 1/3. Division of positive rational intervals yields proven
// rational brackets for log2 and Shannon entropy. Terms are fixed so the same
// input always yields byte-identical rational bounds.

import {
  rat, addR, subR, mulR, divR, cmpR, type Rational,
} from './posterior.js';

const ZERO = rat(0n, 1n);
const ONE = rat(1n, 1n);
const TWO = rat(2n, 1n);

export interface RationalBounds {
  lo: Rational;
  hi: Rational;
}

function bitLen(n: bigint): bigint {
  let x = n < 0n ? -n : n;
  let bits = 0n;
  while (x > 0n) { x >>= 1n; bits += 1n; }
  return bits;
}

/** 0 <= z < 1, atanh(z) enclosed using `terms` odd series terms + tail bound. */
function atanhBounds(z: Rational, terms: number): RationalBounds {
  if (z.num === 0n) return { lo: ZERO, hi: ZERO };
  if (z.num < 0n || cmpR(z, ONE) >= 0) throw new Error('atanh series requires 0 <= z < 1');
  const n = BigInt(Math.max(1, Math.floor(terms)));
  const z2 = mulR(z, z);
  let power = z;
  let sum = ZERO;
  for (let k = 0n; k < n; k += 1n) {
    sum = addR(sum, divR(power, rat(2n * k + 1n, 1n)));
    power = mulR(power, z2);
  }
  // Remaining positive tail: sum_{k=n}∞ z^(2k+1)/(2k+1)
  // <= z^(2n+1) / ((2n+1) * (1 - z^2)).
  const denom = mulR(rat(2n * n + 1n, 1n), subR(ONE, z2));
  const rem = divR(power, denom);
  return { lo: sum, hi: addR(sum, rem) };
}

const DEFAULT_TERMS = 28;
const LN2 = (() => {
  const a = atanhBounds(rat(1n, 3n), 32);
  return { lo: mulR(TWO, a.lo), hi: mulR(TWO, a.hi) };
})();

const LN_CACHE = new Map<string, RationalBounds>();
const LOG2_CACHE = new Map<string, RationalBounds>();
const ENTROPY_CACHE = new Map<string, RationalBounds>();
const BOUND_CACHE_LIMIT = 4096;

function cachePut(cache: Map<string, RationalBounds>, key: string, value: RationalBounds): RationalBounds {
  if (cache.size >= BOUND_CACHE_LIMIT) {
    const oldest = cache.keys().next().value;
    if (oldest !== undefined) cache.delete(oldest);
  }
  cache.set(key, value);
  return value;
}

function ratKey(x: Rational, terms: number): string {
  return `${x.num}/${x.den}:${terms}`;
}

/** Rational enclosure of ln(x) for x > 0. */
export function lnBounds(x: Rational, terms = DEFAULT_TERMS): RationalBounds {
  if (x.num <= 0n || x.den <= 0n) throw new Error('ln requires a positive rational');
  if (cmpR(x, ONE) === 0) return { lo: ZERO, hi: ZERO };
  const memoKey = ratKey(x, terms);
  const cached = LN_CACHE.get(memoKey);
  if (cached) return cached;
  let shift = bitLen(x.num) - bitLen(x.den);
  let m = shift >= 0
    ? divR(x, rat(1n << shift, 1n))
    : mulR(x, rat(1n << (-shift), 1n));
  let e = shift;
  while (cmpR(m, ONE) < 0) { m = mulR(m, TWO); e -= 1n; }
  while (cmpR(m, TWO) >= 0) { m = divR(m, TWO); e += 1n; }
  if (cmpR(m, ONE) === 0) {
    if (e === 0n) return cachePut(LN_CACHE, memoKey, { lo: ZERO, hi: ZERO });
    const eR = rat(e, 1n);
    if (e > 0n) return cachePut(LN_CACHE, memoKey, { lo: mulR(eR, LN2.lo), hi: mulR(eR, LN2.hi) });
    // Multiplying an interval by a negative rational swaps its endpoints.
    return cachePut(LN_CACHE, memoKey, { lo: mulR(eR, LN2.hi), hi: mulR(eR, LN2.lo) });
  }
  // ln(x) = e*ln(2) + ln(m), with m in (1,2).
  const z = divR(subR(m, ONE), addR(m, ONE));
  const at = atanhBounds(z, terms);
  const lnM = { lo: mulR(TWO, at.lo), hi: mulR(TWO, at.hi) };
  const ln2Lo = LN2.lo;
  const ln2Hi = LN2.hi;
  const eR = rat(e, 1n);
  // Interval multiplication: a negative e swaps the ln(2) bracket endpoints.
  const eLo = e >= 0n ? mulR(eR, ln2Lo) : mulR(eR, ln2Hi);
  const eHi = e >= 0n ? mulR(eR, ln2Hi) : mulR(eR, ln2Lo);
  const lo = addR(eLo, lnM.lo);
  const hi = addR(eHi, lnM.hi);
  return cachePut(LN_CACHE, memoKey, { lo, hi });
}

/** Rational enclosure of log2(x) for x > 0. */
export function log2Bounds(x: Rational, terms = DEFAULT_TERMS): RationalBounds {
  if (x.num <= 0n || x.den <= 0n) throw new Error('log2 requires a positive rational');
  if (cmpR(x, ONE) === 0) return { lo: ZERO, hi: ZERO };
  const memoKey = ratKey(x, terms);
  const cached = LOG2_CACHE.get(memoKey);
  if (cached) return cached;
  let shift = bitLen(x.num) - bitLen(x.den);
  let m = shift >= 0
    ? divR(x, rat(1n << shift, 1n))
    : mulR(x, rat(1n << (-shift), 1n));
  let e = shift;
  while (cmpR(m, ONE) < 0) { m = mulR(m, TWO); e -= 1n; }
  while (cmpR(m, TWO) >= 0) { m = divR(m, TWO); e += 1n; }
  if (cmpR(m, ONE) === 0) return cachePut(LOG2_CACHE, memoKey, { lo: rat(e, 1n), hi: rat(e, 1n) });
  const z = divR(subR(m, ONE), addR(m, ONE));
  const at = atanhBounds(z, terms);
  const lnM = { lo: mulR(TWO, at.lo), hi: mulR(TWO, at.hi) };
  // ln(m) > 0, ln(2) > 0.
  const fracLo = divR(lnM.lo, LN2.hi);
  const fracHi = divR(lnM.hi, LN2.lo);
  const eR = rat(e, 1n);
  const lo = addR(eR, fracLo);
  const hi = addR(eR, fracHi);
  return cachePut(LOG2_CACHE, memoKey, cmpR(lo, hi) <= 0 ? { lo, hi } : { lo: hi, hi: lo });
}

function normalizePs(ps: readonly Rational[]): Rational[] {
  let total = ZERO;
  for (const p of ps) if (p.num > 0n && p.den > 0n) total = addR(total, p);
  if (total.num <= 0n) return [];
  return ps.map((p) => (p.num > 0n && p.den > 0n ? divR(p, total) : ZERO));
}

/** Certified rational enclosure of Shannon entropy in bits. */
export function entropyBounds(ps: readonly Rational[], terms = DEFAULT_TERMS): RationalBounds {
  const dist = normalizePs(ps);
  if (!dist.length) return { lo: ZERO, hi: ZERO };
  const memoKey = `${dist.map((p) => `${p.num}/${p.den}`).join(',')}:${terms}`;
  const cached = ENTROPY_CACHE.get(memoKey);
  if (cached) return cached;
  let lo = ZERO;
  let hi = ZERO;
  for (const p of dist) {
    if (p.num <= 0n) continue;
    if (cmpR(p, ONE) === 0) return cachePut(ENTROPY_CACHE, memoKey, { lo: ZERO, hi: ZERO });
    const lb = log2Bounds(p, terms);
    lo = addR(lo, mulR(p, subR(ZERO, lb.hi)));
    hi = addR(hi, mulR(p, subR(ZERO, lb.lo)));
  }
  if (lo.num < 0n) lo = ZERO;
  return cachePut(ENTROPY_CACHE, memoKey, cmpR(lo, hi) > 0 ? { lo: hi, hi: lo } : { lo, hi });
}
