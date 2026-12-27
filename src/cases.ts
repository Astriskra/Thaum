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

export interface CaseValue {
  signature: string;
  kind: string;
  reason: string;
  action: string;
  steps: string[];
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
export function caseSignature(kind: unknown, reason: unknown): string {
  const k = String(kind ?? 'unknown').toLowerCase().replace(/[^a-z0-9_-]/g, '_').slice(0, 20) || 'unknown';
  const r = String(reason ?? 'unknown').toLowerCase().replace(/[^a-z0-9_-]/g, '_').slice(0, 20) || 'unknown';
  return `${k}:${r}`;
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
    evidence?: readonly string[];
    reasonText?: string;
  },
  opts: Opts = {},
): { entry: LearningEntry; value: CaseValue } {
  const signature = caseSignature(input.kind, input.reason);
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
  const value: CaseValue = {
    signature,
    kind: String(input.kind),
    reason: String(input.reason),
    action,
    steps,
    ...(pathHash ? { pathHash } : {}),
    ...(digest ? { digest } : {}),
    evidence: [...new Set((input.evidence || []).map(String))],
    ...(input.reasonText ? { reasonText: input.reasonText } : {}),
  };
  const id = pathHash ? `${signature}@${pathHash}` : signature;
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
  failure: { kind: string; reason: string; path?: string | null },
  opts: Opts = {},
  now = Date.now(),
): ResolvedCase {
  const signature = caseSignature(failure.kind, failure.reason);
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
    .filter((c) => c.value && c.value.signature === signature)
    .sort((a, b) => Number(b.entry.seq) - Number(a.entry.seq));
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
