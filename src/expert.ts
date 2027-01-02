// Exact deterministic online learning with expert advice.
//
// Weighted Majority, multiplicative weights (Hedge with rational eta), exact
// Beta-Binomial Bayesian model averaging, and exact posterior-mean weights.
// No randomness, no floating point in any weight/decision; decimals are display
// only. All orderings and ties are deterministic (expert id lexicographic).
import {
  rat, addR, subR, mulR, divR, cmpR, formatRational, type Rational,
} from './posterior.js';
import { hasOwn, setOwn } from './records.js';

export type BinaryVote = 0 | 1 | boolean;
export type WeightMap = Record<string, Rational>;
export type CountMap = Record<string, { successes: number | bigint; failures: number | bigint }>;

function sortedKeys<T>(obj: Record<string, T>): string[] {
  return Object.keys(obj).sort();
}

function nonNegative(v: Rational): Rational {
  return v.num < 0n ? rat(0n, 1n) : v;
}

function cleanCount(n: number | bigint): bigint {
  if (typeof n === 'bigint') return n < 0n ? 0n : n;
  if (!Number.isFinite(n)) return 0n;
  return BigInt(Math.max(0, Math.floor(n)));
}

/** Exact binomial coefficient C(n, k) with k clamped to [0, n]. */
export function exactBinomial(n: number | bigint, k: number | bigint): bigint {
  const nn = cleanCount(n);
  let kk = cleanCount(k);
  if (kk > nn) return 0n;
  if (kk > nn - kk) kk = nn - kk;
  let out = 1n;
  for (let i = 1n; i <= kk; i += 1n) out = (out * (nn - kk + i)) / i;
  return out;
}

/**
 * Exact Beta(1,1)-Binomial *sequence* marginal likelihood of an ordered
 * sequence with s successes and f failures: s! f! / (n+1)!. This is the
 * likelihood used to compare experts on the same observation sequence (the
 * count marginal likelihood is 1/(n+1)).
 */
const BETA_BINOMIAL_MEMO = new Map<string, { value: Rational; bytes: number }>();
const BETA_BINOMIAL_MEMO_LIMIT = 4096;
const BETA_BINOMIAL_MEMO_BYTES = 8 * 1024 * 1024;
let betaMemoBytes = 0;

function bigintBytes(n: bigint): number {
  const bits = n < 0n ? (-n).toString(2).length : n.toString(2).length;
  return Math.ceil(bits / 8);
}

export function betaBinomialMarginal(successes: number | bigint, failures: number | bigint): Rational | null {
  const s = cleanCount(successes);
  const f = cleanCount(failures);
  const n = s + f;
  if (n > 4000n) return null;
  const key = `${s}/${f}`;
  const hit = BETA_BINOMIAL_MEMO.get(key);
  if (hit) {
    BETA_BINOMIAL_MEMO.delete(key);
    BETA_BINOMIAL_MEMO.set(key, hit);
    return hit.value;
  }
  // s! f! / (n+1)! = 1 / ((n+1) * C(n, s)); dramatically smaller BigInts.
  const value = rat(1n, (n + 1n) * exactBinomial(n, s));
  const bytes = bigintBytes(value.num) + bigintBytes(value.den) + key.length * 2 + 64;
  while (BETA_BINOMIAL_MEMO.size >= BETA_BINOMIAL_MEMO_LIMIT || betaMemoBytes + bytes > BETA_BINOMIAL_MEMO_BYTES) {
    const oldest = BETA_BINOMIAL_MEMO.keys().next().value;
    if (oldest === undefined) break;
    const removed = BETA_BINOMIAL_MEMO.get(oldest);
    if (removed) betaMemoBytes -= removed.bytes;
    BETA_BINOMIAL_MEMO.delete(oldest);
  }
  BETA_BINOMIAL_MEMO.set(key, { value, bytes });
  betaMemoBytes += bytes;
  return value;
}

/** Normalize non-negative rational weights to sum to 1; empty/zero stays zero. */
export function normalizeWeights(weights: WeightMap): WeightMap {
  const out: WeightMap = {};
  let total = rat(0n, 1n);
  for (const key of sortedKeys(weights)) {
    const w = nonNegative(weights[key]!);
    setOwn(out, key, w);
    total = addR(total, w);
  }
  if (total.num <= 0n) return out;
  for (const key of sortedKeys(out)) setOwn(out, key, divR(out[key]!, total));
  return out;
}

/**
 * Weighted Majority vote over binary expert predictions. Tie predicts 0
 * deterministically and reports `tie: true`.
 */
export function weightedMajority(
  weights: WeightMap,
  predictions: Record<string, BinaryVote>,
): {
  prediction: 0 | 1; weightFor1: Rational; weightFor0: Rational; tie: boolean;
  winners: string[]; explanation: string;
} {
  let weight1 = rat(0n, 1n);
  let weight0 = rat(0n, 1n);
  const winners: string[] = [];
  for (const key of sortedKeys(weights)) {
    const w = nonNegative(weights[key]!);
    const vote = hasOwn(predictions, key) ? predictions[key] : undefined;
    if (vote === undefined) continue;
    const b = vote === true || vote === 1 ? 1 : 0;
    if (b === 1) { weight1 = addR(weight1, w); winners.push(key); }
    else weight0 = addR(weight0, w);
  }
  const tie = cmpR(weight1, weight0) === 0;
  const prediction: 0 | 1 = cmpR(weight1, weight0) > 0 ? 1 : 0;
  const winning = prediction === 1 ? weight1 : weight0;
  const losing = prediction === 1 ? weight0 : weight1;
  return {
    prediction, weightFor1: weight1, weightFor0: weight0, tie,
    winners: prediction === 1
      ? winners
      : sortedKeys(weights).filter((k) => hasOwn(predictions, k)
        && predictions[k] !== undefined && !(predictions[k] === true || predictions[k] === 1)),
    explanation: `weighted majority ${prediction} (weight ${formatRational(winning, 4)} vs ${formatRational(losing, 4)}${tie ? ', tie broken to 0' : ''})`,
  };
}

/**
 * Standard Weighted Majority update: experts that disagreed with the outcome
 * have their exact weight multiplied by beta (default 1/2). Unnormalized.
 */
export function updateWeightedMajority(
  weights: WeightMap,
  predictions: Record<string, BinaryVote>,
  outcome: BinaryVote,
  beta: Rational = rat(1n, 2n),
): WeightMap {
  const actual = outcome === true || outcome === 1 ? 1 : 0;
  const factor = beta.num < 0n ? rat(0n, 1n) : (beta.num > beta.den ? rat(1n, 1n) : beta);
  const out: WeightMap = {};
  for (const key of sortedKeys(weights)) {
    const w = nonNegative(weights[key]!);
    const vote = hasOwn(predictions, key) ? predictions[key] : undefined;
    if (vote === undefined) { setOwn(out, key, w); continue; }
    const b = vote === true || vote === 1 ? 1 : 0;
    setOwn(out, key, b === actual ? w : mulR(w, factor));
  }
  return out;
}

/** Multiplicative weights (Hedge with exact rational eta): w_i *= 1 - eta*loss_i. */
export function hedgeUpdate(
  weights: WeightMap,
  losses: Record<string, Rational>,
  eta: Rational = rat(1n, 10n),
): WeightMap {
  const etaSafe = eta.num < 0n ? rat(0n, 1n) : (eta.num > eta.den ? rat(1n, 1n) : eta);
  const out: WeightMap = {};
  for (const key of sortedKeys(weights)) {
    const w = nonNegative(weights[key]!);
    const lossRaw = hasOwn(losses, key) ? losses[key] : undefined;
    const loss = lossRaw ? (lossRaw.num < 0n ? rat(0n, 1n) : (lossRaw.num > lossRaw.den ? rat(1n, 1n) : lossRaw)) : rat(0n, 1n);
    const factor = subR(rat(1n, 1n), mulR(etaSafe, loss));
    setOwn(out, key, mulR(w, factor.num < 0n ? rat(0n, 1n) : factor));
  }
  return out;
}

/** Exact rational weighted average of probability predictions; absent experts skipped. */
export function weightedAverage(
  weights: WeightMap,
  predictions: Record<string, Rational>,
): { value: Rational; totalWeight: Rational; explanation: string } {
  let num = rat(0n, 1n);
  let total = rat(0n, 1n);
  for (const key of sortedKeys(weights)) {
    const w = nonNegative(weights[key]!);
    const p = hasOwn(predictions, key) ? predictions[key] : undefined;
    if (!p) continue;
    const prob = p.num < 0n ? rat(0n, 1n) : (p.num > p.den ? rat(1n, 1n) : p);
    num = addR(num, mulR(w, prob));
    total = addR(total, w);
  }
  if (total.num <= 0n) return { value: rat(1n, 2n), totalWeight: total, explanation: 'no weighted predictions; default 1/2' };
  const value = divR(num, total);
  return { value, totalWeight: total, explanation: `exact weighted average ${formatRational(value, 6)} over weight ${formatRational(total, 6)}` };
}

export interface ExpertPosteriorRow {
  expert: string;
  successes: bigint;
  failures: bigint;
  marginal: Rational;
  posterior: Rational;
  probability: number;
}

/**
 * Bayesian model averaging over experts evaluated on the same observations:
 * prior Beta(1,1) for each expert's success rate, marginal likelihood
 * s! f! / (n+1)!, posterior proportional to the marginal likelihood.
 */
export function expertPosterior(counts: CountMap): ExpertPosteriorRow[] {
  const rows: ExpertPosteriorRow[] = [];
  let total = rat(0n, 1n);
  for (const expert of Object.keys(counts).sort()) {
    const c = counts[expert]!;
    const s = cleanCount(c.successes);
    const f = cleanCount(c.failures);
    const marginal = betaBinomialMarginal(s, f);
    if (!marginal) continue;
    total = addR(total, marginal);
    rows.push({ expert, successes: s, failures: f, marginal, posterior: rat(0n, 1n), probability: 0 });
  }
  if (total.num <= 0n) return [];
  for (const row of rows) {
    row.posterior = divR(row.marginal, total);
    row.probability = Number(formatRational(row.posterior, 6));
  }
  rows.sort((a, b) => cmpR(b.posterior, a.posterior) || a.expert.localeCompare(b.expert));
  return rows;
}

export interface PosteriorMeanRow {
  expert: string;
  successes: bigint;
  failures: bigint;
  mean: Rational;
  weight: Rational;
  probability: number;
}

/**
 * Exact Beta(1,1) posterior mean per expert, normalized into comparison weights.
 * Useful when experts have different numbers of trials (e.g. repair strategies).
 */
export function posteriorMeanWeights(counts: CountMap): { weights: WeightMap; rows: PosteriorMeanRow[] } {
  const rows: PosteriorMeanRow[] = [];
  let total = rat(0n, 1n);
  for (const expert of Object.keys(counts).sort()) {
    const c = counts[expert]!;
    const s = cleanCount(c.successes);
    const f = cleanCount(c.failures);
    const mean = rat(s + 1n, s + f + 2n);
    total = addR(total, mean);
    rows.push({ expert, successes: s, failures: f, mean, weight: rat(0n, 1n), probability: 0 });
  }
  const weights: WeightMap = {};
  if (total.num <= 0n) return { weights, rows: [] };
  for (const row of rows) {
    row.weight = divR(row.mean, total);
    row.probability = Number(formatRational(row.weight, 6));
    setOwn(weights, row.expert, row.weight);
  }
  rows.sort((a, b) => cmpR(b.mean, a.mean) || a.expert.localeCompare(b.expert));
  return { weights, rows };
}

export interface ExpertTrackerSnapshot {
  beta: string;
  weights: Record<string, string>;
  mistakes: Record<string, number>;
  trials: number;
  masterMistakes: number;
}

/** Stateful deterministic weighted-majority tracker with bounded history. */
export class ExpertTracker {
  private weights: WeightMap = {};
  private mistakes: Record<string, number> = {};
  private beta: Rational;
  private trials = 0;
  private masterMistakes = 0;

  constructor(ids: readonly string[] = [], beta: Rational = rat(1n, 2n)) {
    this.beta = beta.num < 0n ? rat(0n, 1n) : (beta.num > beta.den ? rat(1n, 1n) : beta);
    for (const id of [...new Set(ids)].sort()) this.ensure(id);
  }

  private ensure(id: string): void {
    const key = String(id || 'expert');
    if (!hasOwn(this.weights, key)) setOwn(this.weights, key, rat(1n, 1n));
    if (!hasOwn(this.mistakes, key)) setOwn(this.mistakes, key, 0);
  }

  weightsSnapshot(): WeightMap {
    const out: WeightMap = {};
    for (const k of sortedKeys(this.weights)) setOwn(out, k, this.weights[k]!);
    return out;
  }

  predict(predictions: Record<string, BinaryVote>) {
    for (const k of Object.keys(predictions)) this.ensure(k);
    return weightedMajority(this.weights, predictions);
  }

  observe(predictions: Record<string, BinaryVote>, outcome: BinaryVote, opts: { normalize?: boolean } = {}): {
    prediction: 0 | 1; weights: WeightMap; masterMistakes: number; trials: number; bestExpert: string | null;
  } {
    for (const k of Object.keys(predictions)) this.ensure(k);
    const vote = weightedMajority(this.weights, predictions);
    const actual = outcome === true || outcome === 1 ? 1 : 0;
    if (vote.prediction !== actual) this.masterMistakes += 1;
    for (const k of sortedKeys(predictions)) {
      const p = predictions[k] === true || predictions[k] === 1 ? 1 : 0;
      if (p !== actual) setOwn(this.mistakes, k, (hasOwn(this.mistakes, k) ? this.mistakes[k]! : 0) + 1);
    }
    this.weights = updateWeightedMajority(this.weights, predictions, actual, this.beta);
    if (opts.normalize) this.weights = normalizeWeights(this.weights);
    this.trials += 1;
    return {
      prediction: vote.prediction,
      weights: this.weightsSnapshot(),
      masterMistakes: this.masterMistakes,
      trials: this.trials,
      bestExpert: this.bestExpert()?.expert ?? null,
    };
  }

  bestExpert(): { expert: string; mistakes: number } | null {
    let best: { expert: string; mistakes: number } | null = null;
    for (const expert of Object.keys(this.mistakes).sort()) {
      const mistakes = this.mistakes[expert]!;
      if (!best || mistakes < best.mistakes || (mistakes === best.mistakes && expert < best.expert)) {
        best = { expert, mistakes };
      }
    }
    return best;
  }

  snapshot(): ExpertTrackerSnapshot {
    const weights: Record<string, string> = {};
    for (const k of sortedKeys(this.weights)) setOwn(weights, k, `${this.weights[k]!.num}/${this.weights[k]!.den}`);
    const mistakes: Record<string, number> = {};
    for (const k of Object.keys(this.mistakes).sort()) setOwn(mistakes, k, this.mistakes[k]!);
    return {
      beta: `${this.beta.num}/${this.beta.den}`,
      weights, mistakes, trials: this.trials, masterMistakes: this.masterMistakes,
    };
  }

  static fromSnapshot(snap: ExpertTrackerSnapshot | null | undefined): ExpertTracker {
    const parse = (s: unknown): Rational => {
      const m = /^(-?\d+)\/(\d+)$/.exec(String(s ?? '').trim());
      if (m && BigInt(m[2]) > 0n) return rat(BigInt(m[1]), BigInt(m[2]));
      return rat(1n, 1n);
    };
    const tracker = new ExpertTracker([], parse(snap?.beta));
    const snapWeights = snap?.weights || {};
    for (const k of Object.keys(snapWeights).sort()) {
      setOwn(tracker.weights, k, nonNegative(parse(snapWeights[k])));
    }
    const snapMistakes = snap?.mistakes || {};
    for (const k of Object.keys(snapMistakes).sort()) {
      setOwn(tracker.mistakes, k, Math.max(0, Math.floor(Number(snapMistakes[k]) || 0)));
    }
    tracker.trials = Math.max(0, Math.floor(Number(snap?.trials) || 0));
    tracker.masterMistakes = Math.max(0, Math.floor(Number(snap?.masterMistakes) || 0));
    return tracker;
  }
}
