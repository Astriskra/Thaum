// Case library as data: failure signature -> verified repair procedure.
//
// A case never carries file contents or a pre-approved edit. It names a
// failure signature and the deterministic recovery steps, optionally bound to a
// path hash + file digest. Retrieval verifies that binding against current
// bytes before returning the case; the repair flow still has to re-anchor and
// earn its own receipts.

import {
  activeLearning, appendLearning, foldLearning, readLearning,
  type LearningEntry,
} from './learn-store.js';
import { fileDigest, normalizeRepoPath, pathHashFor } from './profiles.js';
import { ledgerViewFor, viewEntries } from './ledger-view.js';
import { readMetrics } from './metrics.js';
import { betaEstimate, formatRational, compareRationals, rat } from './stats.js';
import { gittinsIndex, gittinsIntervalsOverlap } from './gittins.js';
import { loadBehavior } from './behavior-store.js';
import { posteriorMeanWeights } from './expert.js';
import { binaryFailureConformal } from './conformal.js';
import { evaluateStrategyRules } from './decision-list.js';
import type { Opts } from './types.js';

export interface CaseContext {
  tier?: string;
  rule?: string;
  lang?: string;
  shape?: string;
}

export interface CaseValue {
  signature: string;
  kind: string;
  reason: string;
  action: string;
  steps: string[];
  context?: Record<string, string>;
  checkpoints?: string[];
  negative?: boolean;
  scope?: 'path' | 'directory' | 'lang' | 'generic';
  pathHash?: string;
  digest?: string;
  evidence: string[];
  reasonText?: string;
}

export type CaseStatus = 'active' | 'stale' | 'missing' | 'unknown';

export interface ResolvedCase {
  status: CaseStatus;
  signature: string;
  case?: CaseValue;
  entry?: LearningEntry;
  why?: string;
}

/** Stable failure signature derived only from safe, fixed-vocabulary tags. */
export function caseSignature(kind: unknown, reason: unknown, context?: CaseContext): string {
  const k = String(kind ?? 'unknown').toLowerCase().replace(/[^a-z0-9_-]/g, '_').slice(0, 20) || 'unknown';
  const r = String(reason ?? 'unknown').toLowerCase().replace(/[^a-z0-9_-]/g, '_').slice(0, 20) || 'unknown';
  const parts = [k, r];
  for (const key of ['lang', 'tier', 'rule', 'shape'] as const) {
    const raw = context?.[key];
    if (!raw) continue;
    const token = String(raw).toLowerCase().replace(/[^a-z0-9_-]/g, '_').slice(0, 12);
    if (token && token !== 'unknown' && token !== 'other') parts.push(`${key}=${token}`);
  }
  const base = parts.slice(0, 2).join(':');
  return parts.length > 2 ? `${base}|${parts.slice(2).join('|')}` : base;
}

/** Deterministic recovery policy for a failure signature. */
export function repairStepsFor(reason: string): { action: string; steps: string[] } {
  switch (String(reason || '').toLowerCase()) {
    case 'not_found':
      return { action: 'reread', steps: ['read-current-bytes', 'rebuild-anchor-with-more-context', 'apply'] };
    case 'ambiguous':
      return { action: 'reread', steps: ['read-current-bytes', 'ask-or-widen-context', 'apply'] };
    case 'permission':
      return { action: 'none', steps: ['report-permission-refusal'] };
    case 'missing_file':
      return { action: 'reread', steps: ['report-missing-file', 'wait-for-current-bytes'] };
    case 'conflict':
      return { action: 'reread', steps: ['read-current-bytes', 're-plan-against-current-file'] };
    case 'invalid':
      return { action: 'none', steps: ['report-invalid-request'] };
    default:
      return { action: 'reread', steps: ['read-current-bytes', 'retry-with-fresh-plan'] };
  }
}

/** One recovery strategy with its observed success evidence. */
export interface RepairStrategyEstimate {
  action: string;
  steps: string[];
  successes: number;
  failures: number;
  trials: number;
  /** Exact Beta posterior probability as `num/den`. */
  p: string;
  probability: number;
  samples: number;
  source: 'case-posterior' | 'uniform-prior';
  explanation: string;
  /** Exact Gittins index interval for sequential strategy choice. */
  gittins?: { lo: string; hi: string };
  rankReason?: string;
  behaviorStrength?: string;
  behaviorChosen?: boolean;
  expertWeight?: string;
  expertChosen?: boolean;
  conformalFailurePValue?: string;
  strategyRule?: { id: string; action: string; when: Record<string, string>; precision: string; bayesFactor: string; mdlGainBits: number };
  strategyRuleChosen?: boolean;
  /** Set when the learning store was unreadable; ranking fell back to ledger only. */
  learningError?: string;
}

function contextMatchesRow(tags: Record<string, any>, context?: CaseContext): boolean {
  if (!context) return true;
  for (const key of ['lang', 'tier', 'rule', 'shape'] as const) {
    const raw = context[key];
    if (raw === undefined || raw === null || raw === '') continue;
    const want = String(raw).toLowerCase();
    if (want === 'unknown' || want === 'other') continue;
    const got = String(tags?.[key] ?? '').toLowerCase();
    if (got !== want) return false;
  }
  return true;
}

function strategyActions(reason: string): string[] {
  const base = repairStepsFor(reason).action;
  const extra = reason === 'ambiguous'
    ? ['reread', 'ask', 'replace-all', 'none']
    : reason === 'missing_file'
      ? ['reread', 'fix-path', 'none']
      : reason === 'permission' || reason === 'invalid'
        ? ['none', 'skip', 'reread']
        : ['reread', 'ask', 'none'];
  return [...new Set([base, ...extra])];
}

/** Deterministic integer tier weights (common denominator 6): sharper anchors count more. */
function tierWeight(tier?: string): bigint {
  switch (String(tier ?? '').toLowerCase()) {
    case 'fuzzy': return 3n;
    case 'unified': return 4n;
    case 'collapsed':
    case 'loose': return 5n;
    default: return 6n;
  }
}

/**
 * Rank the recovery strategies for a failure signature by expected success rate.
 * Counts come from:
 *   - active positive cases for this signature/action (successes),
 *   - active negative/dead-end cases (failures),
 *   - recorded `tool_verdict` rows of the same kind/reason (ok/failed) credited
 *     to the default strategy for that reason.
 * A Beta(1,1) prior keeps a tiny sample honest, and the returned explanation
 * names the counts so a caller never has to trust a bare number.
 */
export function rankedRepairStrategies(
  root: string | null | undefined,
  failure: { kind: string; reason: string; path?: string | null; context?: CaseContext },
  opts: Opts = {},
  now = Date.now(),
): RepairStrategyEstimate[] {
  const signature = caseSignature(failure.kind, failure.reason, failure.context);
  const baseSig = caseSignature(failure.kind, failure.reason);
  const base = repairStepsFor(failure.reason);
  const actions = strategyActions(String(failure.reason || '').toLowerCase());
  const stepsFor = new Map<string, string[]>();
  stepsFor.set(base.action, base.steps);
  const counts = new Map<string, { ok: number; bad: number; wOk: bigint; wBad: bigint }>();
  const bump = (action: string, field: 'ok' | 'bad', weight = 1n) => {
    const c = counts.get(action) ?? { ok: 0, bad: 0, wOk: 0n, wBad: 0n };
    if (field === 'ok') { c.ok += 1; c.wOk += weight; }
    else { c.bad += 1; c.wBad += weight; }
    counts.set(action, c);
  };
  const view = root ? ledgerViewFor(root, opts, now) : null;
  const readOpts: Opts = view ? { ...opts, ledgerView: view } : opts;
  let entries: LearningEntry[] = [];
  let learningError: string | undefined;
  if (root) {
    try {
      entries = viewEntries(view!, now, 'case')
        .filter((e) => e.collection === 'case' && e.status === 'active');
    } catch (err) {
      entries = [];
      learningError = (err as Error).message;
    }
  }
  for (const entry of entries) {
    const value = entry.value as CaseValue;
    if (!value || (value.signature !== signature && value.signature !== baseSig)) continue;
    const action = String(value.action || base.action);
    const weight = tierWeight(value.context?.tier);
    if (value.negative) bump(action, 'bad', weight);
    else bump(action, 'ok', weight);
    if (value.steps?.length) stepsFor.set(action, value.steps.map(String));
  }
  if (root) {
    try {
      for (const row of readMetrics(root, readOpts)) {
        if (row.name !== 'tool_verdict') continue;
        const tags = row.tags || {};
        if (String(tags.kind ?? '') !== String(failure.kind ?? '')) continue;
        if (String(tags.reason ?? '') !== String(failure.reason ?? '')) continue;
        if (!contextMatchesRow(tags, failure.context)) continue;
        const strategy = String(tags.strategy ?? '').toLowerCase();
        if (strategy && !actions.includes(strategy)) continue;
        const action = strategy || base.action;
        const weight = tierWeight(tags.tier);
        if (tags.verdict === 'ok') bump(action, 'ok', weight);
        else if (tags.verdict === 'failed') bump(action, 'bad', weight);
      }
    } catch { /* unreadable ledger leaves case counts only */ }
  }
  const rows = actions.map((action, order) => {
    const c = counts.get(action) ?? { ok: 0, bad: 0, wOk: 0n, wBad: 0n };
    const est = betaEstimate(c.wOk, c.wBad);
    const gi = gittinsIndex(BigInt(c.ok + 1), BigInt(c.bad + 1), {
      gamma: rat(4n, 5n), iterations: 16,
    });
    return {
      action,
      steps: stepsFor.get(action) ?? [],
      successes: c.ok,
      failures: c.bad,
      trials: c.ok + c.bad,
      p: `${est.p.num}/${est.p.den}`,
      probability: Number(formatRational(est.p, 4)),
      samples: c.ok + c.bad,
      source: (c.ok + c.bad) > 0 ? 'case-posterior' as const : 'uniform-prior' as const,
      explanation: (c.ok + c.bad) > 0
        ? `${action}: ${c.ok} ${c.ok === 1 ? 'success' : 'successes'} out of ${c.ok + c.bad} ${c.ok + c.bad === 1 ? 'trial' : 'trials'} (Beta ${formatRational(est.p, 4)}, tier-weighted prior 1/1)`
        : `${action}: no recorded trials; uniform 1/1 prior`,
      weighted: { ok: c.wOk.toString(), bad: c.wBad.toString() },
      gi,
      order,
      overlaps: false,
      mean: est.p,
      bStrength: rat(0n, 1n),
      eWeight: rat(0n, 1n),
      expertWeight: '0/1',
      expertChosen: false,
      conformalFailurePValue: '1/1',
      strategyRuleChosen: false,
      strategyRule: undefined as RepairStrategyEstimate['strategyRule'],
      ...(learningError ? { learningError } : {}),
    };
  });
  const expert = posteriorMeanWeights(Object.fromEntries(
    rows.map((r) => [r.action, { successes: r.successes, failures: r.failures }]),
  ));
  const topExpert = expert.rows[0]?.expert;
  const ruleContext = { ...(failure.context || {}), kind: failure.kind, reason: failure.reason };
  const ruleEval = evaluateStrategyRules(root, ruleContext, readOpts, now);
  const preferredRule = ruleEval.preferred;
  for (const row of rows) {
    row.eWeight = expert.weights[row.action] ?? rat(0n, 1n);
    row.expertWeight = `${row.eWeight.num}/${row.eWeight.den}`;
    row.expertChosen = row.trials > 0 && topExpert === row.action;
    const conformal = binaryFailureConformal(row.successes, row.failures);
    row.conformalFailurePValue = `${conformal.num}/${conformal.den}`;
    if (preferredRule && preferredRule.action === row.action) {
      row.strategyRule = {
        id: preferredRule.id, action: preferredRule.action, when: preferredRule.when,
        precision: preferredRule.precision, bayesFactor: preferredRule.bayesFactor,
        mdlGainBits: preferredRule.mdlGainBits,
      };
      row.strategyRuleChosen = true;
    }
  }
  const behaviorState = root ? loadBehavior(root, readOpts, now) : null;
  const behaviorContext = `${failure.kind}:${failure.reason}`;
  const behaviorActive = !!behaviorState && behaviorState.ok && behaviorState.loaded;
  const behaviorChoice = behaviorActive && behaviorState
    ? behaviorState.operant.choose(behaviorContext, actions)
    : null;
  if (behaviorActive && behaviorState) {
    for (const row of rows) {
      row.bStrength = behaviorState.operant.get(behaviorContext, row.action)?.strength ?? rat(0n, 1n);
    }
  }
  const anyBehavior = behaviorActive && rows.some((r) => r.bStrength.num > 0n);
  for (const row of rows) {
    row.overlaps = rows.some((other) => other.action !== row.action && gittinsIntervalsOverlap(row.gi, other.gi));
  }
  return rows.map((row) => {
    const overlap = row.overlaps;
    return {
      ...row,
      gittins: { lo: `${row.gi.lo.num}/${row.gi.lo.den}`, hi: `${row.gi.hi.num}/${row.gi.hi.den}` },
      rankReason: overlap ? 'index interval overlaps; fell back to mean' : 'gittins index interval',
      explanation: `${row.explanation}; Gittins [${formatRational(row.gi.lo, 4)}, ${formatRational(row.gi.hi, 4)}]`
        + (overlap ? ' — interval overlaps; fell back to mean' : '')
        + (behaviorActive ? `; behavior strength=${formatRational(row.bStrength, 4)}` : '')
        + `; expert weight=${row.expertWeight}`
        + `; conformal failure p=${row.conformalFailurePValue}`
        + (row.strategyRuleChosen && row.strategyRule ? `; strategy rule ${row.strategyRule.action} (precision ${row.strategyRule.precision}, BF ${row.strategyRule.bayesFactor})` : ''),
      behaviorStrength: `${row.bStrength.num}/${row.bStrength.den}`,
      ...(behaviorChoice && behaviorChoice.action === row.action ? { behaviorChosen: true } : {}),
    };
  }).sort((a, b) => {
    if (anyBehavior) {
      const bc = compareRationals(b.bStrength, a.bStrength);
      if (bc !== 0) return bc;
    }
    if (!anyBehavior && preferredRule) {
      const ar = a.action === preferredRule.action ? 1 : 0;
      const br = b.action === preferredRule.action ? 1 : 0;
      if (ar !== br) return br - ar;
    }
    const overlap = gittinsIntervalsOverlap(a.gi, b.gi);
    if (!overlap) {
      // Disjoint intervals: the one whose whole interval is above the other wins.
      const aw = compareRationals(a.gi.lo, b.gi.hi);
      const bw = compareRationals(b.gi.lo, a.gi.hi);
      if (aw > 0) return -1;
      if (bw > 0) return 1;
    }
    // Overlapping intervals fall back to the exact tier-weighted posterior mean.
    return compareRationals(b.mean, a.mean)
      || b.successes - a.successes
      || b.samples - a.samples
      || compareRationals(b.eWeight, a.eWeight)
      || a.order - b.order;
  }).map(({ order: _order, weighted: _weighted, gi: _gi, overlaps: _overlaps, mean: _mean, bStrength: _bStrength, eWeight: _eWeight, ...row }) => row);
}

/** Append a case, superseding an older case with the same signature/binding. */
export function recordCase(
  root: string,
  input: {
    kind: string;
    reason: string;
    steps?: readonly string[];
    action?: string;
    path?: string;
    digest?: string;
    context?: CaseContext;
    checkpoints?: readonly string[];
    negative?: boolean;
    scope?: 'path' | 'directory' | 'lang' | 'generic';
    evidence?: readonly string[];
    reasonText?: string;
  },
  opts: Opts = {},
): { entry: LearningEntry; value: CaseValue } {
  const signature = caseSignature(input.kind, input.reason, input.context);
  let pathHash: string | undefined;
  let rel: string | null = null;
  if (input.path) {
    rel = normalizeRepoPath(root, input.path);
    if (!rel) throw new Error(`case target is outside the repository root: ${input.path}`);
    pathHash = pathHashFor(root, rel);
  }
  const policy = repairStepsFor(input.reason);
  const steps = input.steps && input.steps.length ? input.steps.map(String) : policy.steps;
  const action = input.action || policy.action;
  const digest = input.digest || (rel ? fileDigest(root, rel) : undefined);
  const context: Record<string, string> | undefined = input.context
    ? Object.fromEntries(Object.entries(input.context).filter(([, v]) => !!v).map(([k, v]) => [k, String(v).toLowerCase()]))
    : undefined;
  const effectiveScope = input.scope ?? (pathHash ? 'path' : 'generic');
  const value: CaseValue = {
    signature,
    kind: String(input.kind),
    reason: String(input.reason),
    action,
    steps,
    ...(context && Object.keys(context).length ? { context } : {}),
    ...(input.checkpoints && input.checkpoints.length ? { checkpoints: input.checkpoints.map(String) } : {}),
    ...(input.negative ? { negative: true } : {}),
    scope: effectiveScope,
    ...(pathHash ? { pathHash } : {}),
    ...(digest ? { digest } : {}),
    evidence: [...new Set((input.evidence || []).map(String))],
    ...(input.reasonText ? { reasonText: input.reasonText } : {}),
  };
  const id = `${input.negative ? 'neg:' : ''}${pathHash ? `${signature}@${pathHash}` : signature}`;
  const row = appendLearning(root, {
    collection: 'case',
    id,
    value,
    evidence: value.evidence,
    ...(digest ? { digest } : {}),
    reason: value.reasonText || `repair case for ${signature}`,
  }, opts);
  return { entry: { ...row, status: 'active' }, value };
}

/** All active cases, newest first. Throws if the learning store is corrupt. */
export function activeCases(root: string, opts: Opts = {}, now = Date.now()): Array<{ entry: LearningEntry; value: CaseValue }> {
  return activeLearning(root, 'case', opts, now)
    .map((entry) => ({ entry, value: entry.value as CaseValue }))
    .filter((c) => c.value && typeof c.value === 'object' && typeof c.value.signature === 'string')
    .sort((a, b) => Number(b.entry.seq) - Number(a.entry.seq));
}

/**
 * Retrieve a case by failure signature and re-prove it against current bytes.
 * A path-bound case is usable only while that path still has its pinned digest.
 */
export function resolveCase(
  root: string | null | undefined,
  failure: { kind: string; reason: string; path?: string | null; context?: CaseContext },
  opts: Opts = {},
  now = Date.now(),
): ResolvedCase {
  const signature = caseSignature(failure.kind, failure.reason, failure.context);
  const baseSig = caseSignature(failure.kind, failure.reason);
  if (!root) return { status: 'missing', signature, why: 'no repository root' };
  let entries: LearningEntry[];
  try {
    entries = foldLearning(readLearning(root, opts), now)
      .filter((e) => e.collection === 'case' && e.status === 'active');
  } catch (err) {
    return { status: 'unknown', signature, why: `learning store unreadable: ${(err as Error).message}` };
  }
  const matching = entries
    .map((entry) => ({ entry, value: entry.value as CaseValue }))
    .filter((c) => c.value && !c.value.negative && (c.value.signature === signature || c.value.signature === baseSig))
    .sort((a, b) => {
      const score = (v: CaseValue): number => (v.signature === signature ? 4 : 0) + (v.scope === 'path' ? 3 : v.scope === 'directory' ? 2 : v.scope === 'lang' ? 1 : 0);
      return score(b.value) - score(a.value) || Number(b.entry.seq) - Number(a.entry.seq);
    });
  if (!matching.length) return { status: 'missing', signature, why: 'no case for this signature' };
  let rel: string | null = null;
  if (failure.path) {
    try {
      rel = normalizeRepoPath(root, failure.path);
    } catch (err) {
      return {
        status: 'missing',
        signature,
        why: `case target is outside the repository root: ${(err as Error).message}`,
      };
    }
    if (!rel) {
      return {
        status: 'missing',
        signature,
        why: `case target is outside the repository root: ${String(failure.path)}`,
      };
    }
  }
  const hash = rel ? pathHashFor(root, rel) : null;
  const boundByPath = matching.filter((c) => c.value.pathHash === hash && !!hash);
  const bound = boundByPath.find((c) => {
    if (!c.value.digest) return true;
    const actual = rel ? fileDigest(root, rel) : 'absent';
    return c.value.digest === actual;
  });
  const generic = matching.find((c) => !c.value.pathHash);
  // Prefer the path-bound case when it proves current bytes; otherwise a generic
  // signature-only procedure is still safe because it names no bytes.
  if (bound) return { status: 'active', signature, case: bound.value, entry: bound.entry };
  if (generic) return { status: 'active', signature, case: generic.value, entry: generic.entry };
  return {
    status: 'stale',
    signature,
    why: 'the path-bound case no longer matches current bytes',
  };
}

/** Retrieve a recorded negative case (a dead-end repair for this signature). */
export function resolveNegativeCase(
  root: string | null | undefined,
  failure: { kind: string; reason: string; path?: string | null; context?: CaseContext },
  opts: Opts = {},
  now = Date.now(),
): ResolvedCase {
  const signature = caseSignature(failure.kind, failure.reason, failure.context);
  const baseSig = caseSignature(failure.kind, failure.reason);
  if (!root) return { status: 'missing', signature };
  let rel: string | null = null;
  if (failure.path) {
    try { rel = normalizeRepoPath(root, failure.path); } catch {
      return { status: 'missing', signature, why: `case target is outside the repository root: ${String(failure.path)}` };
    }
    if (!rel) return { status: 'missing', signature, why: `case target is outside the repository root: ${String(failure.path)}` };
  }
  const hash = rel ? pathHashFor(root, rel) : null;
  try {
    const hits = activeLearning(root, 'case', opts, now)
      .map((entry) => ({ entry, value: entry.value as CaseValue }))
      .filter((c) => c.value?.negative === true
        && (c.value.signature === signature || c.value.signature === baseSig));
    if (!hits.length) return { status: 'missing', signature };
    const actual = rel ? fileDigest(root, rel) : null;
    const score = (v: CaseValue): number =>
      (v.signature === signature ? 4 : 0)
      + (v.scope === 'path' ? 3 : v.scope === 'directory' ? 2 : v.scope === 'lang' ? 1 : 0);
    const ordered = hits.sort((a, b) => score(b.value) - score(a.value)
      || Number(b.entry.seq) - Number(a.entry.seq));
    const bound = ordered.find((c) => !!hash && c.value.pathHash === hash
      && (!c.value.digest || actual === null || c.value.digest === actual));
    if (bound) return { status: 'active', signature, case: bound.value, entry: bound.entry };
    const generic = ordered.find((c) => !c.value.pathHash);
    if (generic) return { status: 'active', signature, case: generic.value, entry: generic.entry };
    return {
      status: 'stale',
      signature,
      why: 'the path-bound negative case no longer matches current bytes',
    };
  } catch (err) {
    return { status: 'unknown', signature, why: `learning store unreadable: ${(err as Error).message}` };
  }
}
