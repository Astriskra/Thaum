// Value-of-information and evidence-based effort budgeting.
//
// The effort dial used to be three hand-written switches. The ledger already
// records whether verify turns changed the answer and whether a second anchor
// pass was needed; those counts support an exact posterior and a simple
// expected-value comparison:
//
//   VoI(pre-read) = P(edit fails on this path) * failureLoss - readingCost
//
// Everything here is deterministic: same session memory/ledger and options
// produce the same rational value and the same threshold decision.

import { readMetrics } from './metrics.js';
import { rejectedCountFor } from './memory.js';
import {
  rat, compareRationals, formatRational, type Rational,
} from './posterior.js';

export {
  calibrationReport, properScores, activeQuestions, chooseBestQuestion, bayesUpdate,
  type CalibrationReport, type Forecast, type QuestionModel, type QuestionGain,
  type ActiveQuestionResult,
} from './calibration.js';

export interface VoiCosts {
  readCost: Rational;
  failureLoss: Rational;
}

function rationalFromNumber(value: unknown, fallback: Rational): Rational {
  const n = Number(value);
  if (!Number.isFinite(n) || n < 0) return fallback;
  const text = String(n);
  if (/^\d+$/.test(text)) return rat(BigInt(text), 1n);
  const [whole, frac = ''] = text.split('.');
  const den = 10n ** BigInt(frac.length);
  return rat(BigInt(whole || '0') * den + BigInt(frac || '0'), den);
}

export function voiCosts(opts: Record<string, unknown> = {}): VoiCosts {
  return {
    readCost: rationalFromNumber(opts.voiReadCost, rat(1n, 1n)),
    failureLoss: rationalFromNumber(opts.voiFailureLoss, rat(4n, 1n)),
  };
}

function mul(a: Rational, b: Rational): Rational {
  return rat(a.num * b.num, a.den * b.den);
}

function sub(a: Rational, b: Rational): Rational {
  return rat(a.num * b.den - b.num * a.den, a.den * b.den);
}

export interface PreflightVoiDecision {
  path: string;
  rejections: number;
  /** Beta posterior P(edit fails | recorded rejections) = (r+1)/(r+2). */
  pFailure: Rational;
  probability: number;
  readCost: Rational;
  failureLoss: Rational;
  valueOfInformation: Rational;
  valueDecimal: number;
  shouldRead: boolean;
  reason: string;
  source: 'voi-beta-posterior';
}

/**
 * Decide whether reading a path before editing has positive expected value.
 * With zero recorded rejections the estimate is reported as a uniform prior
 * but the decision stays `false`: a prior is not evidence to spend a round trip.
 */
export function preflightVoi(
  path: string,
  sessionId: string | undefined,
  opts: Record<string, unknown> = {},
): PreflightVoiDecision {
  const rejections = rejectedCountFor(sessionId, path);
  const pFailure = rat(BigInt(rejections) + 1n, BigInt(rejections) + 2n);
  const costs = voiCosts(opts);
  const value = sub(mul(pFailure, costs.failureLoss), costs.readCost);
  const positive = compareRationals(value, rat(0n, 1n)) > 0;
  const shouldRead = rejections > 0 && positive;
  const reason = rejections > 0
    ? `${rejections} recorded rejection${rejections === 1 ? '' : 's'} on ${path}: P(failure)=${formatRational(pFailure, 4)}, `
      + `VoI=${formatRational(value, 4)} = ${formatRational(pFailure, 4)}*${formatRational(costs.failureLoss, 4)}-${formatRational(costs.readCost, 4)}`
    : `no recorded rejections on ${path}; prior P(failure)=0.5000 is not evidence to spend a read`;
  return {
    path,
    rejections,
    pFailure,
    probability: Number(formatRational(pFailure, 6)),
    readCost: costs.readCost,
    failureLoss: costs.failureLoss,
    valueOfInformation: value,
    valueDecimal: Number(formatRational(value, 6)),
    shouldRead,
    reason,
    source: 'voi-beta-posterior',
  };
}

export interface PassBudget {
  trials: number;
  changed: number;
  rate: number;
  threshold: number;
  enabled: boolean;
  source: 'ledger-observed';
}

export interface EffortBudget {
  verify: PassBudget;
  secondProbe: PassBudget;
  threshold: number;
  source: 'ledger-observed';
}

function passBudget(trials: number, changed: number, threshold: number, minTrials = 8): PassBudget {
  const rate = trials > 0 ? changed / trials : 0;
  const enabled = trials < minTrials ? true : rate > 0;
  return {
    trials,
    changed,
    rate: Math.round(rate * 1e6) / 1e6,
    threshold,
    enabled,
    source: 'ledger-observed',
  };
}

/**
 * Price the expensive passes from recorded evidence. The threshold is explicit
 * data (default 0.10), and below 8 trials the pass keeps its normal gate:
 * sparse evidence is not permission to switch a capability off.
 */
export function effortBudget(root: string | null | undefined, opts: Record<string, unknown> = {}): EffortBudget {
  const threshold = Number.isFinite(Number(opts.effortThreshold))
    ? Math.max(0, Math.min(1, Number(opts.effortThreshold)))
    : 0.1;
  const rows = root ? readMetrics(root, opts) : [];
  const verifyRows = rows.filter((r) => r?.name === 'response'
    && /^(?:verify|verified)/.test(String(r?.tags?.format ?? '')));
  const verifyChanged = verifyRows.filter((r) => {
    const f = String(r?.tags?.format ?? '');
    return f === 'verify-repair' || f === 'verify-failed';
  }).length;
  const anchorRows = rows.filter((r) => r?.name === 'anchor');
  const probeChanged = anchorRows.filter((r) => {
    const tier = String(r?.tags?.tier ?? '');
    return r?.tags?.outcome === 'unique' && tier !== 'exact';
  }).length;
  return {
    verify: passBudget(verifyRows.length, verifyChanged, threshold),
    secondProbe: passBudget(anchorRows.length, probeChanged, threshold),
    threshold,
    source: 'ledger-observed',
  };
}
