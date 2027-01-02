// Exact probabilistic calibration and active information-gain selection.
//
// Proper scores (Brier, log-loss brackets), fixed-bin reliability/ECE and
// expected-information-gain question selection all use exact bigint rationals
// for decisions. Log-loss/entropy are irrational in general, so they are
// represented as certified rational brackets; ranking uses the exact rational
// midpoint of the bracket and breaks ties by question id. No RNG, no sampling.

import {
  rat, addR, subR, mulR, divR, cmpR, formatRational, type Rational,
} from './posterior.js';
import { parseProb, type ProbInput } from './bayes.js';
import { codelengthBits, entropyBitsEnclosed } from './sequential.js';

export interface Forecast {
  id?: string;
  /** Forecast probability in [0,1]. */
  p: ProbInput;
  /** Binary outcome: true/1 means event occurred. */
  outcome: boolean | 0 | 1;
}

export interface RationalBracket {
  lo: Rational;
  hi: Rational;
}

export interface CalibrationBin {
  index: number;
  /** Rational bin bounds [lo, hi). */
  lo: Rational;
  hi: Rational;
  count: number;
  /** Present only when count > 0; empty bins report no data rather than a fake point. */
  expected?: Rational;
  observed?: Rational;
  absGap?: Rational;
}

export interface CalibrationReport {
  ok: boolean;
  reason?: string;
  n: number;
  /** Invalid forecasts skipped instead of discarding the whole report. */
  skipped?: number;
  brier: Rational;
  brierDecimal: number;
  baseRate: Rational;
  skillScore?: Rational;
  /** Average -log2(forecast) as a certified bracket, or null when a zero probability makes it infinite. */
  logLossBits: RationalBracket | null;
  logLossInfinite?: boolean;
  ece: Rational;
  eceDecimal: number;
  bins: CalibrationBin[];
  explanation: string;
}

function parseOutcome(value: unknown): 0 | 1 | null {
  if (value === true || value === 1) return 1;
  if (value === false || value === 0) return 0;
  return null;
}

/** Proper scores, reliability bins and ECE for a list of binary forecasts. */
export function calibrationReport(forecasts: readonly Forecast[], binCount = 10): CalibrationReport {
  const binsN = Math.max(1, Math.min(50, Math.floor(Number(binCount) || 10)));
  const n = forecasts.length;
  if (!n) {
    const zero = rat(0n, 1n);
    return {
      ok: false, reason: 'no forecasts to score', n: 0, brier: zero, brierDecimal: 0,
      baseRate: zero, logLossBits: { lo: zero, hi: zero }, ece: zero, eceDecimal: 0,
      bins: [], explanation: 'calibration unavailable: no forecasts',
    };
  }
  const clean: Array<{ p: Rational; y: 0 | 1 }> = [];
  let skipped = 0;
  for (let i = 0; i < n; i += 1) {
    const p = parseProb(forecasts[i]!.p);
    const y = parseOutcome(forecasts[i]!.outcome);
    if (!p || p.num > p.den || y === null) { skipped += 1; continue; }
    clean.push({ p, y });
  }
  if (!clean.length) {
    return {
      ok: false, reason: `all ${n} forecast${n === 1 ? '' : 's'} invalid`, n: 0, skipped,
      brier: rat(0n, 1n), brierDecimal: 0, baseRate: rat(0n, 1n),
      logLossBits: null, ece: rat(0n, 1n), eceDecimal: 0, bins: [],
      explanation: `calibration unavailable: all ${n} forecast${n === 1 ? '' : 's'} invalid (skipped ${skipped})`,
    };
  }
  const N = BigInt(clean.length);
  let brierSum = rat(0n, 1n);
  let outcomeSum = rat(0n, 1n);
  let logLo = rat(0n, 1n);
  let logHi = rat(0n, 1n);
  let logInfinite = false;
  const binBuckets: Array<Array<{ p: Rational; y: 0 | 1 }>> = Array.from({ length: binsN }, () => []);
  for (const { p, y } of clean) {
    const diff = subR(p, rat(BigInt(y), 1n));
    brierSum = addR(brierSum, mulR(diff, diff));
    outcomeSum = addR(outcomeSum, rat(BigInt(y), 1n));
    const q = y === 1 ? p : subR(rat(1n, 1n), p);
    if (q.num <= 0n) {
      logInfinite = true;
    } else {
      const bits = codelengthBits(q);
      logLo = addR(logLo, rat(bits.lo, 1n));
      logHi = addR(logHi, rat(bits.hi, 1n));
    }
    const b = Math.min(binsN - 1, Number((p.num * BigInt(binsN)) / p.den));
    binBuckets[b]!.push({ p, y });
  }
  const brier = divR(brierSum, rat(N, 1n));
  const baseRate = divR(outcomeSum, rat(N, 1n));
  const ref = mulR(baseRate, subR(rat(1n, 1n), baseRate));
  const skillScore = ref.num > 0n ? subR(rat(1n, 1n), divR(brier, ref)) : undefined;
  const logLossBits = logInfinite ? null : {
    lo: divR(logLo, rat(N, 1n)),
    hi: divR(logHi, rat(N, 1n)),
  };
  const bins: CalibrationBin[] = [];
  let ece = rat(0n, 1n);
  const B = BigInt(binsN);
  for (let i = 0; i < binsN; i += 1) {
    const bucket = binBuckets[i]!;
    const lo = rat(BigInt(i), B);
    const hi = rat(BigInt(i + 1), B);
    if (!bucket.length) {
      bins.push({ index: i, lo, hi, count: 0 });
      continue;
    }
    let sumP = rat(0n, 1n);
    let sumY = rat(0n, 1n);
    for (const row of bucket) {
      sumP = addR(sumP, row.p);
      sumY = addR(sumY, rat(BigInt(row.y), 1n));
    }
    const cnt = BigInt(bucket.length);
    const expected = divR(sumP, rat(cnt, 1n));
    const observed = divR(sumY, rat(cnt, 1n));
    const absGap = cmpR(expected, observed) >= 0 ? subR(expected, observed) : subR(observed, expected);
    ece = addR(ece, mulR(divR(rat(cnt, 1n), rat(N, 1n)), absGap));
    bins.push({ index: i, lo, hi, count: bucket.length, expected, observed, absGap });
  }
  return {
    ok: true, n: clean.length, ...(skipped ? { skipped } : {}), brier, brierDecimal: Number(formatRational(brier, 6)),
    baseRate, ...(skillScore ? { skillScore } : {}),
    logLossBits, ...(logInfinite ? { logLossInfinite: true } : {}),
    ece, eceDecimal: Number(formatRational(ece, 6)), bins,
    explanation: `Brier=${formatRational(brier, 4)}, ECE=${formatRational(ece, 4)}, n=${clean.length}`
      + (skipped ? `, skipped=${skipped}` : '')
      + (logLossBits ? `, logLoss(bits) in [${formatRational(logLossBits.lo, 4)}, ${formatRational(logLossBits.hi, 4)}]` : ', logLoss=∞'),
  };
}

/** Convenience alias for callers naming the score directly. */
export const properScores = calibrationReport;

export interface QuestionModel {
  id: string;
  /** P(answer | hypothesis): likelihood[hypothesis][answer]. */
  likelihood: Record<string, Record<string, ProbInput>>;
}

export interface AnswerBranch {
  answer: string;
  probability: Rational;
  posterior: Record<string, { p: Rational; probability: number }>;
  entropyBits: RationalBracket;
}

export interface QuestionGain {
  id: string;
  /** Expected information gain bits bracket and exact rational midpoint. */
  gain: RationalBracket;
  midpoint: Rational;
  midpointDecimal: number;
  answers: AnswerBranch[];
  valid: boolean;
  reason?: string;
}

export interface ActiveQuestionResult {
  ok: boolean;
  reason?: string;
  priorEntropyBits?: RationalBracket;
  questions: QuestionGain[];
  best?: QuestionGain;
  explanation: string;
}

function parsePrior(prior: Record<string, ProbInput>): { ok: true; dist: Map<string, Rational> } | { ok: false; reason: string } {
  const entries = Object.entries(prior || {});
  if (!entries.length) return { ok: false, reason: 'prior has no hypotheses' };
  const dist = new Map<string, Rational>();
  let total = rat(0n, 1n);
  for (const [h, raw] of entries) {
    const p = parseProb(raw);
    if (!p) return { ok: false, reason: `invalid prior probability for hypothesis ${h}` };
    dist.set(h, p);
    total = addR(total, p);
  }
  if (cmpR(total, rat(1n, 1n)) !== 0) return { ok: false, reason: `prior sums to ${formatRational(total, 4)}, expected 1` };
  return { ok: true, dist };
}

function distEntries(dist: Map<string, Rational>): Record<string, { p: Rational; probability: number }> {
  const out: Record<string, { p: Rational; probability: number }> = {};
  for (const [h, p] of dist) out[h] = { p, probability: Number(formatRational(p, 6)) };
  return out;
}

/**
 * Exact expected information gain (mutual information between hypothesis and
 * answer) for each question, in bits as a certified rational bracket.
 */
export function activeQuestions(
  prior: Record<string, ProbInput>,
  questions: readonly QuestionModel[],
): ActiveQuestionResult {
  const parsed = parsePrior(prior);
  if (!parsed.ok) return { ok: false, reason: parsed.reason, questions: [], explanation: `active questions unavailable: ${parsed.reason}` };
  const hypotheses = [...parsed.dist.keys()];
  const priorPs = hypotheses.map((h) => parsed.dist.get(h)!);
  const priorEntropyBits = entropyBitsEnclosed(priorPs);
  const out: QuestionGain[] = [];
  for (const q of questions || []) {
    const id = String(q?.id ?? '');
    const answers = new Set<string>();
    let missingReason: string | undefined;
    for (const h of hypotheses) {
      const row = q?.likelihood?.[h];
      if (!row || typeof row !== 'object') {
        missingReason = `missing likelihood row for hypothesis ${h}`;
        break;
      }
      for (const a of Object.keys(row)) answers.add(a);
    }
    if (missingReason) {
      out.push({ id, gain: { lo: rat(0n, 1n), hi: rat(0n, 1n) }, midpoint: rat(0n, 1n), midpointDecimal: 0, answers: [], valid: false, reason: missingReason });
      continue;
    }
    const answerList = [...answers].sort();
    let invalidReason: string | undefined;
    const joint = new Map<string, Map<string, Rational>>();
    for (const h of hypotheses) {
      let sum = rat(0n, 1n);
      const row = q.likelihood[h]!;
      for (const a of answerList) {
        const raw = parseProb((row[a] ?? 0) as ProbInput);
        if (!raw) { invalidReason = `invalid likelihood for ${h}/${a}`; break; }
        sum = addR(sum, raw);
      }
      if (invalidReason) break;
      if (cmpR(sum, rat(1n, 1n)) !== 0) { invalidReason = `likelihood row for ${h} sums to ${formatRational(sum, 4)}, expected 1`; break; }
    }
    if (invalidReason) {
      out.push({ id, gain: { lo: rat(0n, 1n), hi: rat(0n, 1n) }, midpoint: rat(0n, 1n), midpointDecimal: 0, answers: [], valid: false, reason: invalidReason });
      continue;
    }
    for (const a of answerList) {
      const m = new Map<string, Rational>();
      for (const h of hypotheses) {
        const like = parseProb((q.likelihood[h]?.[a] ?? 0) as ProbInput) ?? rat(0n, 1n);
        m.set(h, mulR(parsed.dist.get(h)!, like));
      }
      joint.set(a, m);
    }
    const branches: AnswerBranch[] = [];
    let expLo = rat(0n, 1n);
    let expHi = rat(0n, 1n);
    for (const a of answerList) {
      const m = joint.get(a)!;
      let pA = rat(0n, 1n);
      for (const v of m.values()) pA = addR(pA, v);
      if (pA.num <= 0n) {
        branches.push({ answer: a, probability: pA, posterior: {}, entropyBits: { lo: rat(0n, 1n), hi: rat(0n, 1n) } });
        continue;
      }
      const posterior = new Map<string, Rational>();
      for (const h of hypotheses) posterior.set(h, divR(m.get(h) ?? rat(0n, 1n), pA));
      const ent = entropyBitsEnclosed([...posterior.values()]);
      expLo = addR(expLo, mulR(pA, ent.lo));
      expHi = addR(expHi, mulR(pA, ent.hi));
      branches.push({ answer: a, probability: pA, posterior: distEntries(posterior), entropyBits: ent });
    }
    const gain = {
      lo: subR(priorEntropyBits.lo, expHi),
      hi: subR(priorEntropyBits.hi, expLo),
    };
    const midpoint = divR(addR(gain.lo, gain.hi), rat(2n, 1n));
    out.push({ id, gain, midpoint, midpointDecimal: Number(formatRational(midpoint, 6)), answers: branches, valid: true });
  }
  const valid = out.filter((q) => q.valid);
  valid.sort((a, b) => cmpR(b.midpoint, a.midpoint) || a.id.localeCompare(b.id));
  const best = valid[0];
  return {
    ok: true,
    priorEntropyBits,
    questions: out,
    ...(best ? { best } : {}),
    explanation: best
      ? `best question ${best.id}: expected information gain ${formatRational(best.midpoint, 4)} bits (bracket [${formatRational(best.gain.lo, 4)}, ${formatRational(best.gain.hi, 4)}])`
      : 'no valid question: no information gain available',
  };
}

/** Pick the deterministically best question by exact expected information gain. */
export function chooseBestQuestion(
  prior: Record<string, ProbInput>,
  questions: readonly QuestionModel[],
): ActiveQuestionResult {
  return activeQuestions(prior, questions);
}

/** Update a prior with one answer likelihood row: exact Bayes posterior. */
export function bayesUpdate(
  prior: Record<string, ProbInput>,
  likelihoodForHypothesis: Record<string, ProbInput>,
): { ok: boolean; posterior?: Record<string, { p: Rational; probability: number }>; evidenceProbability?: Rational; reason?: string } {
  const parsed = parsePrior(prior);
  if (!parsed.ok) return { ok: false, reason: parsed.reason };
  const joint = new Map<string, Rational>();
  let total = rat(0n, 1n);
  for (const [h, p] of parsed.dist) {
    const like = parseProb(likelihoodForHypothesis[h] ?? 0);
    if (!like) return { ok: false, reason: `invalid likelihood for hypothesis ${h}` };
    const v = mulR(p, like);
    joint.set(h, v);
    total = addR(total, v);
  }
  if (total.num <= 0n) return { ok: false, reason: 'answer has zero probability under the prior' };
  const posterior = new Map<string, Rational>();
  for (const [h, v] of joint) posterior.set(h, divR(v, total));
  return { ok: true, posterior: distEntries(posterior), evidenceProbability: total };
}
