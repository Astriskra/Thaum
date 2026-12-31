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

/* ----------------------- exact conjugate upgrades ------------------------ */

/** Parse a non-negative rational input (Rational, string, number) for primitives. */
function asRational(value: Rational | string | number | bigint | undefined, fallback: Rational): Rational {
  if (value === undefined) return fallback;
  if (typeof value === 'bigint') return rat(value, 1n);
  if (typeof value === 'object' && value && typeof value.num === 'bigint' && typeof value.den === 'bigint') {
    if (value.den <= 0n) throw new Error('denominator must be positive');
    return rat(value.num, value.den);
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) throw new Error('non-finite rational input');
    return asRational(String(value), fallback);
  }
  const text = String(value).trim();
  const m = /^([+-]?\d+)\s*\/\s*(\d+)$/.exec(text);
  if (m) return rat(BigInt(m[1]), BigInt(m[2]));
  const d = /^([+-]?)(\d+)(?:\.(\d+))?(?:[eE]([+-]?\d+))?$/.exec(text);
  if (!d) throw new Error(`invalid rational input: ${text}`);
  const frac = d[3] ?? '';
  const exp = Number(d[4] ?? '0');
  if (!Number.isSafeInteger(exp) || Math.abs(exp) > 4096) throw new Error('exponent out of range');
  let num = BigInt(`${d[2]}${frac}`);
  let den = 10n ** BigInt(frac.length);
  if (exp >= 0) num *= 10n ** BigInt(exp);
  else den *= 10n ** BigInt(-exp);
  return rat(d[1] === '-' ? -num : num, den);
}

/**
 * Exact conjugate Beta-Bernoulli model. Prior is Beta(alpha, beta); after s
 * successes and f failures the posterior is Beta(alpha+s, beta+f), predictive
 * (alpha+s)/(alpha+beta+s+f), and the ordered-sequence marginal likelihood is
 * B(alpha+s, beta+f)/B(alpha,beta). No floats.
 */
export class BetaBernoulli {
  readonly alpha: Rational;
  readonly beta: Rational;
  readonly priorAlpha: Rational;
  readonly priorBeta: Rational;
  readonly successes: bigint;
  readonly failures: bigint;

  constructor(
    alpha: Rational | string | number | bigint | { alpha?: Rational | string | number | bigint; beta?: Rational | string | number | bigint } = 1n,
    beta?: Rational | string | number | bigint,
  ) {
    if (typeof alpha === 'object' && alpha && !('num' in alpha)) {
      this.alpha = asRational(alpha.alpha, rat(1n, 1n));
      this.beta = asRational(alpha.beta, rat(1n, 1n));
    } else {
      this.alpha = asRational(alpha as Rational | string | number | bigint, rat(1n, 1n));
      this.beta = asRational(beta, rat(1n, 1n));
    }
    if (this.alpha.num <= 0n || this.beta.num <= 0n) {
      throw new Error('Beta parameters must be positive');
    }
    this.priorAlpha = this.alpha;
    this.priorBeta = this.beta;
    this.successes = 0n;
    this.failures = 0n;
  }

  private static fromState(
    alpha: Rational, beta: Rational, s: bigint, f: bigint,
    priorAlpha: Rational = alpha, priorBeta: Rational = beta,
  ): BetaBernoulli {
    const obj = Object.create(BetaBernoulli.prototype) as BetaBernoulli;
    (obj as { alpha: Rational }).alpha = alpha;
    (obj as { beta: Rational }).beta = beta;
    (obj as { priorAlpha: Rational }).priorAlpha = priorAlpha;
    (obj as { priorBeta: Rational }).priorBeta = priorBeta;
    (obj as { successes: bigint }).successes = s;
    (obj as { failures: bigint }).failures = f;
    return obj;
  }

  /** Posterior predictive mean alpha/(alpha+beta) of the current state. */
  mean(): Rational {
    return divR(this.alpha, addR(this.alpha, this.beta));
  }

  /** Alias for the next observation's predictive probability. */
  predict(): Rational {
    return this.mean();
  }

  /** Return a new state after observing successes/failures (default one success). */
  observe(
    successes: bigint | number = 1n,
    failures: bigint | number = 0n,
  ): BetaBernoulli {
    const s = BigInt(Math.max(0, Number(successes)));
    const f = BigInt(Math.max(0, Number(failures)));
    return BetaBernoulli.fromState(
      addR(this.alpha, rat(s, 1n)),
      addR(this.beta, rat(f, 1n)),
      this.successes + s,
      this.failures + f,
      this.priorAlpha,
      this.priorBeta,
    );
  }

  /** Observe a single 1/0/boolean/string outcome. */
  update(outcome: 0 | 1 | boolean | 'success' | 'failure'): BetaBernoulli {
    const success = outcome === 1 || outcome === true || outcome === 'success';
    const failure = outcome === 0 || outcome === false || outcome === 'failure';
    if (!success && !failure) throw new Error('outcome must be success/1/true or failure/0/false');
    return success ? this.observe(1n, 0n) : this.observe(0n, 1n);
  }

  /**
   * With no arguments: B(current alpha, beta)/B(prior alpha, beta), the exact
   * marginal likelihood of the observed counts. With (s,f): B(alpha+s,beta+f)
   * /B(alpha,beta), the marginal likelihood of future observations.
   */
  marginal(successes?: bigint | number, failures?: bigint | number): Rational {
    const baseAlpha = successes === undefined && failures === undefined ? this.priorAlpha : this.alpha;
    const baseBeta = successes === undefined && failures === undefined ? this.priorBeta : this.beta;
    const s = successes === undefined && failures === undefined
      ? this.successes
      : BigInt(Math.max(0, Math.floor(Number(successes ?? 0))));
    const f = successes === undefined && failures === undefined
      ? this.failures
      : BigInt(Math.max(0, Math.floor(Number(failures ?? 0))));
    // Rising factorials: (baseAlpha)_s (baseBeta)_f / (baseAlpha+baseBeta)_{s+f}.
    let pNum = 1n;
    let pDen = 1n;
    const mulUp = (base: Rational, count: bigint): void => {
      for (let i = 0n; i < count; i += 1n) {
        pNum *= base.num + i * base.den;
        pDen *= base.den;
      }
    };
    mulUp(baseAlpha, s);
    mulUp(baseBeta, f);
    const sumBase = addR(baseAlpha, baseBeta);
    let qNum = 1n;
    let qDen = 1n;
    for (let i = 0n; i < s + f; i += 1n) {
      qNum *= sumBase.num + i * sumBase.den;
      qDen *= sumBase.den;
    }
    return rat(pNum * qDen, pDen * qNum);
  }
}

/** Functional Beta-Bernoulli helper: posterior + predictive + marginal. */
export function betaBernoulli(
  successes: number | bigint = 0,
  failures: number | bigint = 0,
  prior: { alpha?: Rational | string | number | bigint; beta?: Rational | string | number | bigint } = {},
): {
  alpha: Rational;
  beta: Rational;
  successes: bigint;
  failures: bigint;
  mean: Rational;
  predictive: Rational;
  marginal: Rational;
  model: BetaBernoulli;
} {
  const model = new BetaBernoulli(prior.alpha ?? 1n, prior.beta ?? 1n).observe(successes, failures);
  return {
    alpha: model.alpha,
    beta: model.beta,
    successes: model.successes,
    failures: model.failures,
    mean: model.mean(),
    predictive: model.predict(),
    marginal: model.marginal(),
    model,
  };
}

/**
 * Exact compound credit: each event contributes weight * (1 - q), multiplied
 * together (independent credits compound multiplicatively), returning the
 * product in [0,1] plus the linear sum for diagnostics. Inputs may be
 * rationals (`q` per event) or `{ q, weight }` records.
 */
export function compoundCredit(
  events: ReadonlyArray<Rational | string | number | { q?: Rational | string | number; weight?: Rational | string | number }>,
): { credit: Rational; linear: Rational; count: number } {
  let credit = ONE;
  let linear = ZERO;
  const list = events || [];
  for (const raw of list) {
    let q: Rational;
    let weight: Rational;
    if (raw && typeof raw === 'object' && ('q' in raw || 'weight' in raw)) {
      q = asRational((raw as { q?: Rational | string | number }).q, ZERO);
      weight = asRational((raw as { weight?: Rational | string | number }).weight, ONE);
    } else {
      q = asRational(raw as Rational | string | number, ZERO);
      weight = ONE;
    }
    if (q.num < 0n || cmpR(q, ONE) > 0) throw new Error('compoundCredit q must be in [0,1]');
    if (weight.num < 0n) throw new Error('compoundCredit weight must be non-negative');
    const term = mulR(weight, subR(ONE, q));
    credit = mulR(credit, term);
    linear = addR(linear, term);
  }
  return { credit, linear, count: list.length };
}

/** Exact radical-inverse van der Corput coordinate in [0,1) for integer n in base b. */
export function vanDerCorput(n: bigint | number, base: bigint | number = 2): Rational {
  const rawN = Number(n);
  if (typeof n === 'number' && !Number.isFinite(rawN)) return ZERO;
  let value = typeof n === 'bigint' ? n : BigInt(Math.floor(rawN));
  let b = typeof base === 'bigint' ? base : BigInt(Math.floor(Number(base)));
  if (value < 0n) value = -value;
  if (b < 2n) b = 2n;
  let num = 0n;
  let place = 1n;
  let x = value;
  // Reverse base-b digits: n = sum d_i b^i -> value = sum d_i / b^(i+1).
  const digits: bigint[] = [];
  while (x > 0n) { digits.push(x % b); x /= b; }
  for (const d of digits) {
    place *= b;
    num = num * b + d;
  }
  if (place === 1n) return ZERO;
  return rat(num, place);
}

/**
 * Exact Beta-Binomial e-value for s successes/f failures against a fixed
 * alternative p1 under Beta(a,b) null. Sequence/count alternatives share the
 * same likelihood ratio p1^s(1-p1)^f / [B(a+s,b+f)/B(a,b)], and E0[E] = 1
 * exactly under the Beta(a,b) sequence null. Fail-closed conditions are
 * reported in the result.
 */
export interface BetaBinomialEValueResult extends Rational {
  eValue: Rational;
  successes: bigint;
  failures: bigint;
  alpha: Rational;
  beta: Rational;
  p1: Rational;
  ok: boolean;
  reason?: string;
  threshold?: Rational;
  sufficient?: boolean;
}

export function betaBinomialEValue(
  successes: bigint | number,
  failures: bigint | number,
  opts: {
    alpha?: Rational | string | number;
    beta?: Rational | string | number;
    p1?: Rational | string | number;
    alphaLevel?: Rational | string | number;
    threshold?: Rational | string | number;
  } = {},
): BetaBinomialEValueResult {
  const s = BigInt(Math.max(0, Math.floor(Number(successes))));
  const f = BigInt(Math.max(0, Math.floor(Number(failures))));
  const a = asRational(opts.alpha, rat(1n, 1n));
  const b = asRational(opts.beta, rat(1n, 1n));
  const p1 = asRational(opts.p1, rat(3n, 4n));
  const bad = (reason: string): BetaBinomialEValueResult => ({
    num: 0n, den: 1n, eValue: ZERO, successes: s, failures: f,
    alpha: a, beta: b, p1, ok: false, reason,
  });
  if (a.num <= 0n || b.num <= 0n) return bad('Beta prior parameters must be positive');
  if (p1.num <= 0n || cmpR(p1, ONE) >= 0) return bad('p1 must be strictly between 0 and 1');
  const nullSeq = new BetaBernoulli(a, b).marginal(s, f);
  if (nullSeq.num <= 0n) return bad('null marginal likelihood is zero');
  const oneMinus = subR(ONE, p1);
  const alt = mulR(
    rat(p1.num ** s, p1.den ** s),
    rat(oneMinus.num ** f, oneMinus.den ** f),
  );
  const e = divR(alt, nullSeq);
  const threshold = opts.threshold !== undefined
    ? asRational(opts.threshold, ONE)
    : opts.alphaLevel !== undefined ? divR(ONE, asRational(opts.alphaLevel, ONE)) : undefined;
  const sufficient = threshold ? cmpR(e, threshold) >= 0 : undefined;
  return {
    num: e.num, den: e.den, eValue: e, successes: s, failures: f,
    alpha: a, beta: b, p1, ok: true,
    ...(threshold ? { threshold, sufficient } : {}),
  };
}
