// Exact read-only statistical tests over integer counts.
//
// All probabilities are exact BigInt rationals; nothing is sampled or rounded.
// Invalid counts fail closed rather than producing a plausible-looking number.

import { fisherTwoSided } from './sequential.js';

export interface ExactProbability {
  num: string;
  den: string;
  text: string;
}

export type ExactTestResult =
  | {
    ok: true;
    test: 'fisher' | 'mcnemar' | 'binomial';
    pValue: ExactProbability;
    detail: string;
    inputs: Record<string, unknown>;
  }
  | { ok: false; test: 'fisher' | 'mcnemar' | 'binomial'; reason: string };

interface Frac { num: bigint; den: bigint }

function gcd(a: bigint, b: bigint): bigint {
  a = a < 0n ? -a : a;
  b = b < 0n ? -b : b;
  while (b !== 0n) { const t = a % b; a = b; b = t; }
  return a;
}

function frac(num: bigint, den: bigint): Frac {
  if (den === 0n) throw new Error('zero denominator');
  if (den < 0n) { num = -num; den = -den; }
  const g = gcd(num, den);
  return g > 1n ? { num: num / g, den: den / g } : { num, den };
}

function add(a: Frac, b: Frac): Frac {
  return frac(a.num * b.den + b.num * a.den, a.den * b.den);
}

function cmp(a: Frac, b: Frac): number {
  const l = a.num * b.den;
  const r = b.num * a.den;
  return l < r ? -1 : l > r ? 1 : 0;
}

void add;
void cmp;

function prob(f: Frac): ExactProbability {
  const clean = frac(f.num, f.den);
  return { num: clean.num.toString(), den: clean.den.toString(), text: `${clean.num}/${clean.den}` };
}

function binom(n: number, k: number): bigint {
  if (k < 0 || k > n) return 0n;
  let r = 1n;
  const kk = Math.min(k, n - k);
  for (let i = 1; i <= kk; i += 1) {
    r = (r * BigInt(n - kk + i)) / BigInt(i);
  }
  return r;
}

void binom;

function powBig(base: bigint, exp: number): bigint {
  return base ** BigInt(exp);
}

/**
 * Exact two-sided binomial p-value for p0 = pNum/pDen: sum every outcome whose
 * point probability is no larger than the observed one. n is capped at 512.
 */
export function exactBinomialTest(
  successes: number,
  trials: number,
  pNum: bigint = 1n,
  pDen: bigint = 2n,
): ExactTestResult {
  const n = Number(trials);
  const k = Number(successes);
  if (!Number.isInteger(n) || !Number.isInteger(k) || n < 0 || k < 0 || k > n) {
    return { ok: false, test: 'binomial', reason: 'successes and trials must be integers with 0 <= successes <= trials' };
  }
  if (n > 512) return { ok: false, test: 'binomial', reason: 'trials exceed the exact 512 cap' };
  if (pDen <= 0n || pNum < 0n || pNum > pDen) {
    return { ok: false, test: 'binomial', reason: 'p must be in [0, 1] as a rational pNum/pDen' };
  }
  if (n === 0) {
    const pZero = prob(frac(1n, 1n));
    return {
      ok: true, test: 'binomial', pValue: pZero,
      detail: `exact two-sided binomial test: 0/0 with p=${pNum}/${pDen} -> p-value ${pZero.text}`,
      inputs: { successes: 0, trials: 0, pNum: pNum.toString(), pDen: pDen.toString() },
    };
  }
  const qNum = pDen - pNum;
  // All outcomes share the denominator pDen^n. Generate numerators by the exact
  // recurrence num_{i+1} = num_i * (n-i) * pNum / ((i+1) * qNum). The division
  // by qNum is exact for i < n; pNum=0 or pNum=pDen puts all mass at one end.
  const denom = powBig(pDen, n);
  const nums: bigint[] = new Array(n + 1);
  if (pNum === 0n) {
    nums.fill(0n);
    nums[0] = denom;
  } else if (qNum === 0n) {
    nums.fill(0n);
    nums[n] = denom;
  } else {
    let term = powBig(qNum, n); // i = 0
    nums[0] = term;
    for (let i = 0; i < n; i += 1) {
      term = (term / qNum) * BigInt(n - i) * pNum;
      term /= BigInt(i + 1);
      nums[i + 1] = term;
    }
  }
  const observed = nums[k]!;
  let pNumSum = 0n;
  for (let i = 0; i <= n; i += 1) {
    const num = nums[i]!;
    // Compare num/denom <= observed/denom, then sum with the common denominator.
    if (num <= observed) pNumSum += num;
  }
  const pText = prob(frac(pNumSum, denom));
  return {
    ok: true,
    test: 'binomial',
    pValue: pText,
    detail: `exact two-sided binomial test: ${k}/${n} with p=${pNum}/${pDen} -> p-value ${pText.text}`,
    inputs: { successes: k, trials: n, pNum: pNum.toString(), pDen: pDen.toString() },
  };
}

/** Exact Fisher two-sided test for a 2x2 table [[a,b],[c,d]]. */
export function fisherExactTest(a: number, b: number, c: number, d: number): ExactTestResult {
  const vals = [a, b, c, d].map(Number);
  if (vals.some((v) => !Number.isInteger(v) || v < 0)) {
    return { ok: false, test: 'fisher', reason: 'all four cell counts must be non-negative integers' };
  }
  const [aa, bb, cc, dd] = vals as [number, number, number, number];
  if (aa + bb + cc + dd > 100000) return { ok: false, test: 'fisher', reason: 'table total exceeds the exact cap' };
  const r = fisherTwoSided(BigInt(aa), BigInt(bb), BigInt(cc), BigInt(dd));
  const p = prob({ num: r.num, den: r.den });
  return {
    ok: true,
    test: 'fisher',
    pValue: p,
    detail: `exact two-sided Fisher test on [[${aa},${bb}],[${cc},${dd}]] -> p-value ${p.text}`,
    inputs: { a: aa, b: bb, c: cc, d: dd },
  };
}

/** Exact McNemar test on discordant pair counts b and c (binomial, p=1/2). */
export function mcnemarExactTest(b: number, c: number): ExactTestResult {
  const bb = Number(b);
  const cc = Number(c);
  if (!Number.isInteger(bb) || !Number.isInteger(cc) || bb < 0 || cc < 0) {
    return { ok: false, test: 'mcnemar', reason: 'discordant counts b and c must be non-negative integers' };
  }
  const n = bb + cc;
  if (n === 0) {
    return {
      ok: true,
      test: 'mcnemar',
      pValue: { num: '1', den: '1', text: '1/1' },
      detail: 'exact McNemar test: no discordant pairs (b=0, c=0) -> p-value 1/1',
      inputs: { b: bb, c: cc, discordant: 0 },
    };
  }
  if (n > 512) return { ok: false, test: 'mcnemar', reason: 'discordant pairs exceed the exact 512 cap' };
  const inner = exactBinomialTest(bb, n, 1n, 2n);
  if (!inner.ok) return { ok: false, test: 'mcnemar', reason: inner.reason };
  return {
    ok: true,
    test: 'mcnemar',
    pValue: inner.pValue,
    detail: `exact McNemar test with b=${bb}, c=${cc} (n=${n}, p=1/2) -> p-value ${inner.pValue.text}`,
    inputs: { b: bb, c: cc, discordant: n },
  };
}
