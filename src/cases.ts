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

export type CaseStatus = 'active' | 'stale' | 'missing';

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
  const value: CaseValue = {
    signature,
    kind: String(input.kind),
    reason: String(input.reason),
    action,
    steps,
    ...(context && Object.keys(context).length ? { context } : {}),
    ...(input.checkpoints && input.checkpoints.length ? { checkpoints: input.checkpoints.map(String) } : {}),
    ...(input.negative ? { negative: true } : {}),
    ...(input.scope ? { scope: input.scope } : {}),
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
    return { status: 'missing', signature, why: `learning store unreadable: ${(err as Error).message}` };
  }
  const matching = entries
    .map((entry) => ({ entry, value: entry.value as CaseValue }))
    .filter((c) => c.value && !c.value.negative && (c.value.signature === signature || c.value.signature === baseSig))
    .sort((a, b) => {
      const score = (v: CaseValue): number => (v.signature === signature ? 4 : 0) + (v.scope === 'path' ? 3 : v.scope === 'directory' ? 2 : v.scope === 'lang' ? 1 : 0);
      return score(b.value) - score(a.value) || Number(b.entry.seq) - Number(a.entry.seq);
    });
  if (!matching.length) return { status: 'missing', signature, why: 'no case for this signature' };
  const rel = failure.path ? normalizeRepoPath(root, failure.path) : null;
  const hash = rel ? pathHashFor(root, rel) : null;
  const bound = matching.find((c) => c.value.pathHash === hash);
  const generic = matching.find((c) => !c.value.pathHash);
  // Prefer the path-bound case when it proves current bytes; otherwise a generic
  // signature-only procedure is still safe because it names no bytes.
  if (bound) {
    const actual = rel ? fileDigest(root, rel) : 'absent';
    if (!bound.value.digest || bound.value.digest === actual) {
      return { status: 'active', signature, case: bound.value, entry: bound.entry };
    }
  }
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
  if (!root) return { status: 'missing', signature };
  try {
    const hits = activeLearning(root, 'case', opts, now)
      .map((entry) => ({ entry, value: entry.value as CaseValue }))
      .filter((c) => c.value?.negative === true && c.value.signature === signature);
    if (!hits.length) return { status: 'missing', signature };
    const latest = hits.sort((a, b) => Number(b.entry.seq) - Number(a.entry.seq))[0]!;
    return { status: 'active', signature, case: latest.value, entry: latest.entry };
  } catch (err) {
    return { status: 'missing', signature, why: (err as Error).message };
  }
}
