// Exact Bayesian failure diagnosis and active-question selection.
//
// A small factor graph combines the harness reason, guidance, repeat-attempt
// state and available tools into a posterior over failure causes. The next
// diagnostic question is chosen by exact expected information gain (bits as a
// rational bracket); nothing here changes the deterministic recovery action.

import { rat, formatRational, type Rational } from './posterior.js';
import { cptFactor, infer, type BayesModel, type ProbInput, type Factor } from './bayes.js';
import { chooseBestQuestion, type QuestionModel } from './calibration.js';

export const FAILURE_CAUSES = [
  'ambiguous', 'stale', 'missing_file', 'permission', 'invalid', 'noop', 'not_found', 'other',
] as const;
export type FailureCause = typeof FAILURE_CAUSES[number];

export interface FailureObservation {
  reason: string;
  guidance?: string | null;
  count?: number | null;
  suggestedPath?: string | null;
  tried?: boolean;
  action?: string;
  /** Whether the harness exposed read / ask tools and whether replaceAll was requested. */
  canRead?: boolean;
  canAsk?: boolean;
  replaceAll?: boolean;
}

export interface JsonCauseEntry {
  p: string;
  probability: number;
}

function jsonSafe(value: unknown): any {
  if (typeof value === 'bigint') return value.toString();
  if (value && typeof value === 'object') {
    const obj = value as Record<string, unknown>;
    if (typeof obj.num === 'bigint' && typeof obj.den === 'bigint') return `${obj.num}/${obj.den}`;
    if (Array.isArray(value)) return value.map(jsonSafe);
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(obj)) out[k] = jsonSafe(v);
    return out;
  }
  return value;
}

export interface FailureDiagnosis {
  ok: boolean;
  causePosterior?: Record<string, JsonCauseEntry>;
  topCause?: string;
  topProbability?: string;
  bestQuestion?: any;
  questionResult?: any;
  explanation: string;
  reason?: string;
}

function causeForReason(reason: string): FailureCause {
  const r = String(reason || '').toLowerCase();
  if (FAILURE_CAUSES.includes(r as FailureCause)) return r as FailureCause;
  if (r === 'conflict') return 'stale';
  if (r === 'not_found' || r === 'missing_file') return r;
  return 'other';
}

function priorForCause(reason: string): Record<string, ProbInput> {
  const target = causeForReason(reason);
  const prior: Record<string, ProbInput> = {};
  if (target === 'other') {
    for (const c of FAILURE_CAUSES) prior[c] = '1/8';
    return prior;
  }
  // The harness reason is strong prior evidence, not a certainty.
  for (const c of FAILURE_CAUSES) prior[c] = c === target ? '3/4' : '1/28';
  return prior;
}

const CAUSE_MODEL_CACHE = new Map<string, BayesModel>();

function causeModel(prior: Record<string, ProbInput>): BayesModel {
  const cacheKey = JSON.stringify(prior);
  const cached = CAUSE_MODEL_CACHE.get(cacheKey);
  if (cached) return cached;
  const bool = ['true', 'false'];
  const parentDomains = { cause: [...FAILURE_CAUSES] };
  const factors: Factor[] = [{
    id: 'prior-cause',
    scope: ['cause'],
    table: Object.fromEntries(FAILURE_CAUSES.map((c) => [c, prior[c]!])),
  }];
  const signal = (
    name: string,
    pTrueByCause: (cause: FailureCause) => Rational,
  ) => factors.push(cptFactor(name, bool, ['cause'], parentDomains, (pa) => {
    const cause = (pa.cause || 'other') as FailureCause;
    const pTrue = pTrueByCause(cause);
    return { true: pTrue, false: rat(pTrue.den - pTrue.num, pTrue.den) };
  }, `signal-${name}`));
  signal('hasGuidance', (c) => (c === 'other' ? rat(1n, 4n) : rat(9n, 10n)));
  signal('hasCount', (c) => (c === 'ambiguous' ? rat(3n, 4n) : c === 'stale' ? rat(1n, 2n) : rat(1n, 5n)));
  signal('hasAltPath', (c) => (c === 'missing_file' ? rat(1n, 2n) : c === 'not_found' ? rat(1n, 4n) : rat(1n, 10n)));
  signal('wasAttempted', (c) => (c === 'ambiguous' || c === 'stale' ? rat(1n, 2n) : rat(1n, 5n)));
  signal('canAsk', (c) => (c === 'ambiguous' ? rat(4n, 5n) : c === 'missing_file' ? rat(3n, 5n) : rat(1n, 2n)));
  signal('canRead', (c) => (c === 'permission' ? rat(1n, 2n) : rat(4n, 5n)));
  const built: BayesModel = { name: 'failure-diagnosis-v1', variables: [{ name: 'cause', values: [...FAILURE_CAUSES] }, ...['hasGuidance', 'hasCount', 'hasAltPath', 'wasAttempted', 'canAsk', 'canRead'].map((name) => ({ name, values: bool }))], factors };
  if (CAUSE_MODEL_CACHE.size >= 32) {
    const oldest = CAUSE_MODEL_CACHE.keys().next().value as string | undefined;
    if (oldest !== undefined) CAUSE_MODEL_CACHE.delete(oldest);
  }
  CAUSE_MODEL_CACHE.set(cacheKey, built);
  return built;
}

export function diagnoseFailure(obs: FailureObservation): FailureDiagnosis {
  const prior = priorForCause(obs.reason);
  const model = causeModel(prior);
  const evidence: Record<string, string> = {
    hasGuidance: obs.guidance ? 'true' : 'false',
    hasCount: obs.count != null && Number(obs.count) > 0 ? 'true' : 'false',
    hasAltPath: obs.suggestedPath ? 'true' : 'false',
    wasAttempted: obs.tried ? 'true' : 'false',
    canAsk: obs.canAsk === false ? 'false' : 'true',
    canRead: obs.canRead === false ? 'false' : 'true',
  };
  // Remove unobserved optional tool booleans? Keep explicit derived truth: the
  // caller's defaults (canRead/canAsk true) are part of the observed environment.
  const result = infer(model, 'cause', evidence);
  if (!result.ok || !result.distribution) {
    return { ok: false, reason: result.reason || 'inference failed', explanation: `failure diagnosis unavailable: ${result.reason || 'inference failed'}` };
  }
  const priorRecord: Record<string, ProbInput> = {};
  for (const c of FAILURE_CAUSES) priorRecord[c] = result.distribution[c]?.p ?? '0/1';
  const questions: QuestionModel[] = [
    {
      id: 'check-occurrences',
      likelihood: {
        ambiguous: { multiple: '9/10', single: '1/10' },
        stale: { multiple: '1/5', single: '4/5' },
        missing_file: { multiple: '1/10', single: '9/10' },
        permission: { multiple: '1/10', single: '9/10' },
        invalid: { multiple: '1/10', single: '9/10' },
        noop: { multiple: '1/20', single: '19/20' },
        not_found: { multiple: '1/5', single: '4/5' },
        other: { multiple: '1/2', single: '1/2' },
      },
    },
    {
      id: 'reread-content',
      likelihood: {
        ambiguous: { match: '4/5', drift: '1/10', absent: '1/10' },
        stale: { match: '1/5', drift: '7/10', absent: '1/10' },
        missing_file: { match: '1/20', drift: '1/20', absent: '9/10' },
        permission: { match: '1/2', drift: '1/4', absent: '1/4' },
        invalid: { match: '1/2', drift: '1/4', absent: '1/4' },
        noop: { match: '9/10', drift: '1/20', absent: '1/20' },
        not_found: { match: '1/10', drift: '3/10', absent: '3/5' },
        other: { match: '1/3', drift: '1/3', absent: '1/3' },
      },
    },
    {
      id: 'check-path',
      likelihood: {
        ambiguous: { exists: '9/10', missing: '1/10' },
        stale: { exists: '9/10', missing: '1/10' },
        missing_file: { exists: '1/10', missing: '9/10' },
        permission: { exists: '9/10', missing: '1/10' },
        invalid: { exists: '9/10', missing: '1/10' },
        noop: { exists: '9/10', missing: '1/10' },
        not_found: { exists: '4/5', missing: '1/5' },
        other: { exists: '3/4', missing: '1/4' },
      },
    },
  ];
  const questionResult = chooseBestQuestion(priorRecord, questions);
  const safePosterior = jsonSafe(result.distribution) as Record<string, JsonCauseEntry>;
  const top = Object.entries(safePosterior).sort((a, b) => {
    const [an, ad] = a[1].p.split('/').map(BigInt) as [bigint, bigint];
    const [bn, bd] = b[1].p.split('/').map(BigInt) as [bigint, bigint];
    const left = an * bd;
    const right = bn * ad;
    return left > right ? -1 : left < right ? 1 : a[0].localeCompare(b[0]);
  })[0];
  return {
    ok: true,
    causePosterior: safePosterior,
    ...(top ? { topCause: top[0], topProbability: String(top[1].p) } : {}),
    ...(questionResult.best ? { bestQuestion: jsonSafe(questionResult.best) } : {}),
    questionResult: jsonSafe(questionResult),
    explanation: `P(cause=${top?.[0] ?? 'unknown'})=${top ? formatRational({ num: BigInt(top[1].p.split('/')[0]), den: BigInt(top[1].p.split('/')[1]) }, 4) : '0'}`
      + (questionResult.best ? `; best next question ${questionResult.best.id} (gain ${formatRational(questionResult.best.midpoint, 4)} bits)` : '')
      + (obs.action ? `; attempted action ${String(obs.action)}` : '')
      + (obs.replaceAll !== undefined ? `; replaceAll=${obs.replaceAll ? 'true' : 'false'}` : ''),
  };
}
