// Exact conformal prediction, Venn-Abers calibration and isotonic regression.
//
// All nonconformity scores and calibrated probabilities are exact bigint
// rationals; every tie/order is deterministic. Conformal p-values use the
// standard finite-sample formula (1 + #{s_i >= s})/(n+1). Venn-Abers inserts
// the test point with label 0 and label 1, runs exact PAVA isotonic regression,
// and returns the exact lower/upper calibrated probability interval.
import {
  rat, addR, mulR, divR, cmpR, formatRational, type Rational,
} from './posterior.js';

export interface ConformalSetResult {
  pValue: Rational;
  included: boolean;
  alpha: Rational;
  calibrationSize: number;
  explanation: string;
}

/** Exact conformal p-value (1 + count(calibration >= test)) / (n + 1). */
export function conformalPValue(calibration: readonly Rational[], test: Rational): Rational {
  const n = calibration.length;
  let ge = 0n;
  for (const s of calibration) if (cmpR(s, test) >= 0) ge += 1n;
  return rat(1n + ge, BigInt(n) + 1n);
}

function conformalQuantileSorted(sorted: readonly Rational[], alpha: Rational): Rational | null {
  if (alpha.num <= 0n || alpha.num >= alpha.den) return null;
  const n = BigInt(sorted.length);
  const num = (n + 1n) * (alpha.den - alpha.num);
  const den = alpha.den;
  const k = (num + den - 1n) / den; // exact ceil
  if (k < 1n || k > n) return null;
  return sorted[Number(k - 1n)]!;
}

/** Exact split-conformal quantile at level 1-alpha; null when the sample is too small. */
export function conformalQuantile(scores: readonly Rational[], alpha: Rational): Rational | null {
  return conformalQuantileSorted([...scores].sort(cmpR), alpha);
}

/** Conformal membership test: included iff p-value > alpha. */
export function conformalSet(
  calibration: readonly Rational[],
  test: Rational,
  alpha: Rational = rat(1n, 20n),
): ConformalSetResult {
  if (alpha.num <= 0n || alpha.num >= alpha.den) {
    return {
      pValue: rat(1n, 1n), included: false, alpha, calibrationSize: calibration.length,
      explanation: 'invalid alpha (must be strictly between 0 and 1); fail-closed excluded',
    };
  }
  const pValue = conformalPValue(calibration, test);
  const included = cmpR(pValue, alpha) > 0;
  return {
    pValue, included, alpha, calibrationSize: calibration.length,
    explanation: `conformal p=${pValue.num}/${pValue.den} ${included ? '>' : '<='} alpha=${alpha.num}/${alpha.den} over ${calibration.length} calibration score${calibration.length === 1 ? '' : 's'}`,
  };
}

/**
 * Exact conformal failure p-value from binary loss scores (0 success, 1 failure):
 * calibration has `successes` zeros and `failures` ones; test loss is 1, so
 * p = (1 + failures) / (n + 1). Valid for any fixed finite sequence.
 */
export function binaryFailureConformal(successes: number | bigint, failures: number | bigint): Rational {
  const s = typeof successes === 'bigint' ? (successes < 0n ? 0n : successes) : BigInt(Math.max(0, Math.floor(Number(successes) || 0)));
  const f = typeof failures === 'bigint' ? (failures < 0n ? 0n : failures) : BigInt(Math.max(0, Math.floor(Number(failures) || 0)));
  return rat(1n + f, 1n + s + f);
}

export interface VennAbersPoint {
  score: Rational;
  label: 0 | 1;
}

export interface IsotonicPoint {
  x: Rational;
  y: Rational;
  weight?: bigint;
}

export interface IsotonicBlock {
  xStart: Rational;
  xEnd: Rational;
  weight: bigint;
  value: Rational;
}

export interface IsotonicFit {
  blocks: IsotonicBlock[];
  /** Fitted value at x when x lies within a block range, else null. */
  predict(x: Rational): Rational | null;
}

/** Exact weighted PAVA isotonic regression; ties aggregate by x deterministically. */
export function isotonicFit(points: readonly IsotonicPoint[]): IsotonicFit {
  const indexed = points.map((p, i) => ({
    x: p.x, y: p.y, weight: p.weight !== undefined && p.weight > 0n ? p.weight : 1n, i,
  }));
  indexed.sort((a, b) => cmpR(a.x, b.x) || a.i - b.i);
  type Work = { xStart: Rational; xEnd: Rational; sum: Rational; weight: bigint; value: Rational };
  const work: Work[] = [];
  for (const p of indexed) {
    const last = work[work.length - 1];
    if (last && cmpR(last.xEnd, p.x) === 0) {
      // Aggregate equal x: weighted average of y values.
      const addWeight = p.weight;
      last.sum = addR(last.sum, mulR(p.y, rat(addWeight, 1n)));
      last.weight += addWeight;
      last.value = divR(last.sum, rat(last.weight, 1n));
    } else {
      const w = rat(p.weight, 1n);
      work.push({ xStart: p.x, xEnd: p.x, sum: mulR(p.y, w), weight: p.weight, value: p.y });
    }
    while (work.length >= 2) {
      const b = work[work.length - 1]!;
      const a = work[work.length - 2]!;
      if (cmpR(a.value, b.value) <= 0) break;
      a.xEnd = b.xEnd;
      a.sum = addR(a.sum, b.sum);
      a.weight += b.weight;
      a.value = divR(a.sum, rat(a.weight, 1n));
      work.pop();
    }
  }
  const blocks: IsotonicBlock[] = work.map((b) => ({
    xStart: b.xStart, xEnd: b.xEnd, weight: b.weight, value: b.value,
  }));
  return {
    blocks,
    predict(x: Rational): Rational | null {
      let lo = 0;
      let hi = blocks.length - 1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        const b = blocks[mid]!;
        if (cmpR(x, b.xStart) < 0) hi = mid - 1;
        else if (cmpR(x, b.xEnd) > 0) lo = mid + 1;
        else return b.value;
      }
      return null;
    },
  };
}

export interface VennAbersResult {
  lower: Rational;
  upper: Rational;
  p0: Rational;
  p1: Rational;
  explanation: string;
}

/**
 * Exact Venn-Abers calibrated interval for a binary test label at `testScore`.
 * The test point is inserted with label 0 and label 1; isotonic regression over
 * the combined calibration set yields the two calibrated values p0 and p1.
 */
export function vennAbers(
  calibration: readonly VennAbersPoint[],
  testScore: Rational,
): VennAbersResult {
  const base: IsotonicPoint[] = calibration
    .filter((p) => p && (p.label === 0 || p.label === 1))
    .map((p) => ({ x: p.score, y: rat(BigInt(p.label), 1n), weight: 1n }));
  const evalLabel = (label: 0 | 1): Rational => {
    const points: IsotonicPoint[] = [...base, { x: testScore, y: rat(BigInt(label), 1n), weight: 1n }];
    const fit = isotonicFit(points);
    const value = fit.predict(testScore);
    if (value) return value;
    // Defensive deterministic fallback if no block contains testScore.
    return label === 1 ? rat(1n, 1n) : rat(0n, 1n);
  };
  const p0 = evalLabel(0);
  const p1 = evalLabel(1);
  const lower = cmpR(p0, p1) <= 0 ? p0 : p1;
  const upper = cmpR(p0, p1) <= 0 ? p1 : p0;
  return {
    lower, upper, p0, p1,
    explanation: `Venn-Abers [${formatRational(lower, 6)}, ${formatRational(upper, 6)}] (p0=${formatRational(p0, 6)}, p1=${formatRational(p1, 6)}) over ${base.length} calibration point${base.length === 1 ? '' : 's'}`,
  };
}

/** Bounded exact conformal tracker for online calibration scores. */
export class ConformalTracker {
  private scores: Rational[] = [];
  private sorted: Rational[] = [];
  private maxScores: number;

  constructor(maxScores = 512) {
    this.maxScores = Math.max(1, Math.min(4096, Math.floor(Number(maxScores) || 512)));
  }

  add(score: Rational): void {
    this.scores.push(score);
    let lo = 0;
    let hi = this.sorted.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cmpR(this.sorted[mid]!, score) <= 0) lo = mid + 1;
      else hi = mid;
    }
    this.sorted.splice(lo, 0, score);
    if (this.scores.length > this.maxScores) {
      const removed = this.scores.shift()!;
      let idx = 0;
      while (idx < this.sorted.length && cmpR(this.sorted[idx]!, removed) < 0) idx += 1;
      // Remove one occurrence (stable place among equal values).
      this.sorted.splice(idx, 1);
    }
  }

  pValue(test: Rational): Rational {
    let lo = 0;
    let hi = this.sorted.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cmpR(this.sorted[mid]!, test) < 0) lo = mid + 1;
      else hi = mid;
    }
    const ge = this.sorted.length - lo;
    return rat(1n + BigInt(ge), BigInt(this.sorted.length) + 1n);
  }

  quantile(alpha: Rational): Rational | null {
    return conformalQuantileSorted(this.sorted, alpha);
  }

  set(test: Rational, alpha: Rational = rat(1n, 20n)): ConformalSetResult {
    return conformalSet(this.scores, test, alpha);
  }

  snapshot(): string[] {
    return this.scores.map((s) => `${s.num}/${s.den}`);
  }

  get size(): number {
    return this.scores.length;
  }

  clear(): void {
    this.scores = [];
    this.sorted = [];
  }
}
