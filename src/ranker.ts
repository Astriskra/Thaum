// Content-addressed, stateless advisory ranker.
//
// The artifact is fixed integer weights over a fixed feature vocabulary; scoring
// is exact BigInt arithmetic, so no thread scheduling or reduction order can
// change the result. The model is never in the checking path:
//   * its evidence is always `{ kind: 'ranker', modelFree: false, modelSha }`;
//   * it returns every item in the input (rank, never prune);
//   * budget truncation returns the distinct state `unknown:truncated` and
//     callers must not collapse that into a bare `unknown`;
//   * a missing or mismatched `rankerModelSha` pin fails closed.

import { createHash } from 'node:crypto';
import type { EvidenceRef } from './claim.js';
import type { Opts } from './types.js';

export const RANKER_FORMAT = 'thaum-ranker-v1';
export const RANKER_TRUNCATED_REASON = 'unknown:truncated';

export interface RankerArtifact {
  format: typeof RANKER_FORMAT;
  id?: string;
  features: string[];
  weights: number[];
  bias?: number;
  [k: string]: unknown;
}

export interface RankerPin {
  ok: boolean;
  enabled: boolean;
  artifact?: RankerArtifact;
  modelSha?: string;
  reason?: string;
}

const sha256 = (text: string): string => createHash('sha256').update(text).digest('hex');

function stableJson(value: unknown): string {
  if (value === null || value === undefined) return 'null';
  if (typeof value === 'number') return Number.isFinite(value) ? JSON.stringify(value) : 'null';
  if (typeof value === 'boolean' || typeof value === 'string') return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(stableJson).join(',')}]`;
  if (typeof value !== 'object') return 'null';
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj).filter((k) => obj[k] !== undefined).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${stableJson(obj[k])}`).join(',')}}`;
}

export function canonicalRankerJson(artifact: RankerArtifact): string {
  return stableJson(artifact);
}

function validateArtifact(raw: unknown): { ok: true; artifact: RankerArtifact } | { ok: false; reason: string } {
  let value = raw;
  if (typeof value === 'string') {
    try { value = JSON.parse(value); } catch { return { ok: false, reason: 'ranker artifact string is not valid JSON' }; }
  }
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return { ok: false, reason: 'ranker artifact must be a JSON object' };
  }
  const obj = value as Record<string, unknown>;
  if (obj.format !== RANKER_FORMAT) return { ok: false, reason: `ranker artifact format must be ${RANKER_FORMAT}` };
  if (obj.id !== undefined && (typeof obj.id !== 'string' || !obj.id.trim() || obj.id.length > 80)) {
    return { ok: false, reason: 'ranker artifact id must be a short non-empty string' };
  }
  if (!Array.isArray(obj.features) || !obj.features.length || obj.features.length > 64) {
    return { ok: false, reason: 'ranker artifact features must be a non-empty array (<=64)' };
  }
  const features = obj.features.map((f) => String(f));
  if (features.some((f) => !/^[A-Za-z][A-Za-z0-9_]{0,47}$/.test(f))) {
    return { ok: false, reason: 'ranker feature names must match [A-Za-z][A-Za-z0-9_]*' };
  }
  if (new Set(features).size !== features.length) return { ok: false, reason: 'ranker features must be unique' };
  if (!Array.isArray(obj.weights) || obj.weights.length !== features.length) {
    return { ok: false, reason: 'ranker weights must align with features' };
  }
  const weights: number[] = [];
  for (const w of obj.weights) {
    if (typeof w !== 'number' || !Number.isSafeInteger(w) || Math.abs(w) > 1_000_000_000) {
      return { ok: false, reason: 'ranker weights must be bounded safe integers (quantized artifact)' };
    }
    weights.push(w);
  }
  const biasRaw = obj.bias ?? 0;
  if (typeof biasRaw !== 'number' || !Number.isSafeInteger(biasRaw) || Math.abs(biasRaw) > 1_000_000_000) {
    return { ok: false, reason: 'ranker bias must be a bounded safe integer' };
  }
  const artifact: RankerArtifact = {
    ...obj,
    format: RANKER_FORMAT,
    ...(obj.id !== undefined ? { id: String(obj.id) } : {}),
    features,
    weights,
    bias: biasRaw,
  };
  return { ok: true, artifact };
}

export function rankerSha(artifact: RankerArtifact): string {
  const checked = validateArtifact(artifact);
  if (!checked.ok) throw new Error(checked.reason);
  return sha256(stableJson(checked.artifact));
}

/**
 * Resolve the configured artifact and verify its content-address pin. Disabled
 * (no artifact) is distinct from invalid/mismatched (enabled with error).
 */
export function resolveRankerPin(input: Opts | Record<string, unknown> = {}): RankerPin {
  const opts = input as Record<string, unknown>;
  const raw = opts.rankerArtifact ?? opts.ranker;
  if (raw === undefined || raw === null || raw === '') {
    return { ok: false, enabled: false, reason: 'ranker artifact is not configured' };
  }
  const checked = validateArtifact(raw);
  if (!checked.ok) return { ok: false, enabled: true, reason: checked.reason };
  const sha = sha256(stableJson(checked.artifact));
  const pin = typeof opts.rankerModelSha === 'string' ? opts.rankerModelSha.trim().toLowerCase() : '';
  if (!pin) {
    return { ok: false, enabled: true, reason: 'rankerArtifact requires a rankerModelSha pin', modelSha: sha };
  }
  if (pin !== sha) {
    return { ok: false, enabled: true, reason: `ranker artifact pin mismatch: artifact is ${sha}, pin is ${pin}`, modelSha: sha };
  }
  return { ok: true, enabled: true, artifact: checked.artifact, modelSha: sha };
}

export function rankerEvidence(pin: RankerPin, note?: string): EvidenceRef | null {
  if (!pin.ok || !pin.enabled || !pin.modelSha) return null;
  const id = pin.artifact?.id ? String(pin.artifact.id) : `ranker:${pin.modelSha.slice(0, 12)}`;
  return {
    kind: 'ranker',
    id,
    digest: pin.modelSha,
    ...(note ? { note } : {}),
    modelFree: false,
    modelSha: pin.modelSha,
  };
}

function quantizeFeature(value: unknown): number | null {
  const n = Number(value ?? 0);
  if (!Number.isFinite(n)) return null;
  const rounded = Math.round(n);
  if (rounded > 1_000_000) return 1_000_000;
  if (rounded < -1_000_000) return -1_000_000;
  return rounded;
}

export type RankFeatureSource =
  | Record<string, number | undefined>
  | readonly number[];

export interface RankedItem<T> {
  item: T;
  index: number;
  score: number;
  scoreExact: string;
  features: number[];
}

export interface RankResult<T> {
  ok: boolean;
  enabled: boolean;
  modelSha?: string;
  reason?: string;
  ordered: T[];
  ranked: RankedItem<T>[];
  /** Original items in input order: never dropped by ranking. */
  unranked: T[];
  examined: T[];
  total: number;
  pruned: 0;
  truncated: boolean;
  allExamined: boolean;
  evidence?: EvidenceRef;
}

export interface RankBudgetResult<T> extends RankResult<T> {
  budget: number;
  status: 'complete' | 'unknown';
  unknownLabel?: typeof RANKER_TRUNCATED_REASON;
}

function emptyResult<T>(items: readonly T[], pin: RankerPin, reason?: string): RankResult<T> {
  const copy = [...items];
  return {
    ok: !reason && (!pin.enabled || pin.ok),
    enabled: pin.enabled,
    ...(pin.modelSha ? { modelSha: pin.modelSha } : {}),
    ...(reason ? { reason } : {}),
    ordered: copy,
    ranked: [],
    unranked: copy,
    examined: copy,
    total: copy.length,
    pruned: 0,
    truncated: false,
    allExamined: true,
    ...(pin.ok && pin.enabled ? { evidence: rankerEvidence(pin) ?? undefined } : {}),
  };
}

/**
 * Rank all items by exact integer score. Ordering is deterministic (score desc,
 * original index asc); `ordered`, `unranked` and `examined` always contain the
 * complete set. No pruning happens here.
 */
export function rankCandidates<T>(
  items: readonly T[],
  featureOf: (item: T, index: number) => RankFeatureSource,
  opts: Opts | Record<string, unknown> = {},
): RankResult<T> {
  const pin = resolveRankerPin(opts);
  if (!pin.enabled) return emptyResult(items, pin);
  if (!pin.ok || !pin.artifact || !pin.modelSha) {
    return emptyResult(items, pin, pin.reason || 'ranker pin is invalid');
  }
  const artifact = pin.artifact;
  const ranked: RankedItem<T>[] = [];
  for (let index = 0; index < items.length; index += 1) {
    const item = items[index]!;
    let source: RankFeatureSource;
    try { source = featureOf(item, index); } catch (err) {
      return emptyResult(items, pin, `ranker feature extraction failed: ${(err as Error).message}`);
    }
    const features: number[] = [];
    let score = BigInt(artifact.bias ?? 0);
    for (let f = 0; f < artifact.features.length; f += 1) {
      const name = artifact.features[f]!;
      const rawValue = Array.isArray(source) ? (source as readonly number[])[f] : (source as Record<string, number | undefined>)[name];
      const q = quantizeFeature(rawValue);
      if (q === null) return emptyResult(items, pin, `ranker feature ${name} is not finite`);
      features.push(q);
      score += BigInt(artifact.weights[f]!) * BigInt(q);
    }
    const scoreNumber = Number(score);
    ranked.push({
      item, index,
      score: Number.isSafeInteger(scoreNumber) ? scoreNumber : scoreNumber,
      scoreExact: score.toString(),
      features,
    });
  }
  ranked.sort((a, b) => {
    const as = BigInt(a.scoreExact);
    const bs = BigInt(b.scoreExact);
    if (as > bs) return -1;
    if (as < bs) return 1;
    return a.index - b.index;
  });
  const ordered = ranked.map((r) => r.item);
  return {
    ok: true,
    enabled: true,
    modelSha: pin.modelSha,
    ordered,
    ranked,
    unranked: [...items],
    examined: ordered,
    total: items.length,
    pruned: 0,
    truncated: false,
    allExamined: true,
    evidence: rankerEvidence(pin) ?? undefined,
  };
}

/**
 * Apply an examination budget to a ranking. The ranked list itself still keeps
 * every item (rank-don't-prune). If the budget is smaller than the candidate
 * set, the state is `unknown:truncated`, never a bare `unknown` or a `complete`
 * claim over the examined subset.
 */
export function withRankBudget<T>(result: RankResult<T>, maxCandidates: number): RankBudgetResult<T> {
  const budget = Number.isFinite(Number(maxCandidates))
    ? Math.max(0, Math.floor(Number(maxCandidates)))
    : result.total;
  if (!result.ok) {
    return {
      ...result,
      budget,
      examined: result.examined,
      truncated: false,
      allExamined: false,
      status: 'unknown',
      reason: result.reason || 'ranker is unavailable',
    };
  }
  if (budget >= result.total) {
    return {
      ...result,
      budget,
      examined: result.ordered,
      truncated: false,
      allExamined: true,
      status: 'complete',
    };
  }
  const examined = result.ranked.slice(0, budget).map((r) => r.item);
  return {
    ...result,
    budget,
    examined,
    truncated: true,
    allExamined: false,
    status: 'unknown',
    reason: RANKER_TRUNCATED_REASON,
    unknownLabel: RANKER_TRUNCATED_REASON,
  };
}

/** Convenience: rank and immediately apply a budget. */
export function rankWithBudget<T>(
  items: readonly T[],
  featureOf: (item: T, index: number) => RankFeatureSource,
  maxCandidates: number,
  opts: Opts | Record<string, unknown> = {},
): RankBudgetResult<T> {
  return withRankBudget(rankCandidates(items, featureOf, opts), maxCandidates);
}

/** True only for the explicit truncated-unknown state. */
export function isTruncatedUnknown<T>(result: RankBudgetResult<T>): boolean {
  return result.truncated === true && result.reason === RANKER_TRUNCATED_REASON;
}

export interface HarnessLabelExample {
  source: 'harness-verdict';
  id: string;
  label: 0 | 1;
  outcome: 'ok' | 'failed';
  kind?: string;
  reason?: string;
  lang?: string;
  tier?: string;
  shape?: string;
  candidates?: string;
}

export interface RejectedLabelRow {
  /** Original row index in the supplied ledger. */
  index: number;
  source: string;
  reason: string;
}

export interface HarnessLabelSet {
  source: 'harness-verdict-only';
  examples: HarnessLabelExample[];
  rejected: RejectedLabelRow[];
  totalRows: number;
}

/** Only a direct harness tool verdict is an admissible training label. */
export function isHarnessVerdictRow(row: Record<string, any> | null | undefined): boolean {
  if (!row || typeof row !== 'object') return false;
  if (row.name !== 'tool_verdict') return false;
  const tags = row.tags && typeof row.tags === 'object' ? row.tags : {};
  return tags.verdict === 'ok' || tags.verdict === 'failed';
}

/**
 * Extract ranker training labels from the ledger. Manual feedback, responses,
 * anchors, outcomes and unknown verdicts are rejected rather than coerced: the
 * harness verdict is the only ground truth, and the e-process is a validity
 * check on that loop, not a substitute for it.
 */
export function extractHarnessVerdictLabels(rows: readonly Record<string, any>[]): HarnessLabelSet {
  const examples: HarnessLabelExample[] = [];
  const rejected: RejectedLabelRow[] = [];
  rows.forEach((row, index) => {
    const name = String(row?.name ?? 'unknown');
    if (!row || typeof row !== 'object') {
      rejected.push({ index, source: name, reason: 'row is not an object' });
      return;
    }
    if (name !== 'tool_verdict') {
      rejected.push({
        index, source: name,
        reason: name === 'feedback' ? 'manual feedback is not a harness verdict' : 'not a direct harness tool verdict',
      });
      return;
    }
    const tags = row.tags && typeof row.tags === 'object' ? row.tags : {};
    const verdict = String(tags.verdict ?? '');
    if (verdict !== 'ok' && verdict !== 'failed') {
      rejected.push({ index, source: name, reason: `verdict "${verdict || 'missing'}" is not a harness label` });
      return;
    }
    const id = typeof row.hash === 'string' && row.hash ? row.hash : `seq:${String(row.seq ?? index)}`;
    const fixed = (value: unknown): string | undefined =>
      typeof value === 'string' && /^[a-z0-9_:.+-]{1,40}$/.test(value) ? value : undefined;
    examples.push({
      source: 'harness-verdict',
      id,
      label: verdict === 'ok' ? 1 : 0,
      outcome: verdict,
      ...(fixed(tags.kind) ? { kind: fixed(tags.kind)! } : {}),
      ...(fixed(tags.reason) ? { reason: fixed(tags.reason)! } : {}),
      ...(fixed(tags.lang) ? { lang: fixed(tags.lang)! } : {}),
      ...(fixed(tags.tier) ? { tier: fixed(tags.tier)! } : {}),
      ...(fixed(tags.shape) ? { shape: fixed(tags.shape)! } : {}),
      ...(fixed(tags.candidates) ? { candidates: fixed(tags.candidates)! } : {}),
    });
  });
  return { source: 'harness-verdict-only', examples, rejected, totalRows: rows.length };
}
