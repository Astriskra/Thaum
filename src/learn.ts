// Measure -> induce under a proof obligation -> project deterministically ->
// sign as data -> behaviour.
//
// This module never infers from free text. It folds the local metrics ledger
// into per-turn experience records, turns recurring failure modes into
// concrete data artefacts, projects the recorded evidence with and without the
// candidate, and only lets a human sign a proposal whose proof and projection
// pass. Signing is a journaled file transaction with parent evidence, so the
// normal audit/replay/recover machinery covers learning too.

import { createHash } from 'node:crypto';
import { canonicalJson } from './canonical.js';
import { existsSync, readFileSync } from 'node:fs';
import { relative, resolve, join } from 'node:path';
import { readMetrics, record } from './metrics.js';
import { foldExperience } from './experience.js';
import {
  activeLearning, previewAppendLearningMany, type LearningEntry,
} from './learn-store.js';
import { caseSignature, repairStepsFor, type CaseValue } from './cases.js';
import {
  fileDigest, normalizeRepoPath, pathHashFor, profileForHash, snapshotPathFacts,
  type PathProfileValue,
} from './profiles.js';
import { applyOpsToDisk } from './apply.js';
import { readJournal } from './journal.js';
import { runRules } from './rewrite.js';
import { mineHistoryRules, mergeRewriteCandidates } from './rule-induction.js';
import { rat, compareRationals } from './stats.js';
import { fisherTwoSided } from './sequential.js';
import { realEValueWilson } from './statistical-evidence.js';
import { featuresFromTags, learnStrategyRules, matchesWhen, tagToken } from './decision-list.js';
import type { Rational } from './posterior.js';
import type { CustomRuleInput, Op, Opts, RewriteRule } from './types.js';

export type ProposalKind =
  | 'set-config'
  | 'add-rewrite-rule'
  | 'add-path-profile'
  | 'add-precondition'
  | 'add-case'
  | 'calibrate-claim'
  | 'add-learning-rule'
  | 'add-strategy-rule'
  | 'calibrate-language'
  | 'revert-proposal';

export interface ProposalCheck {
  name: string;
  ok: boolean;
  detail: string;
}

export interface ProposalProof {
  status: 'proven' | 'unknown' | 'contradicted';
  checks: ProposalCheck[];
  digest?: string;
}

export interface ProposalPrediction {
  basis: string;
  accepted: number;
  failures: number;
  delta: number;
  before: string;
  after: string;
  mode: 'projected' | 'observed';
}

export interface ProposalQuorum {
  turns: number;
  sessions: number;
  paths: number;
  required: number;
  ok: boolean;
  legacy?: boolean;
}

export interface ProposalArtifact {
  collection?: 'path-profile' | 'case' | 'calibration' | 'rule' | 'language-profile' | 'proposal' | 'strategy-rule';
  id?: string;
  value?: unknown;
  /** Extra config keys accepted together with the artefact. */
  configPatch?: Record<string, unknown>;
}

export interface JournalReplay {
  txns: number;
  updates: number;
  avoided: number;
  detail: string;
}

export interface Proposal {
  id: number;
  /** Stable content-addressed identity (kind + key + value); safe across ledger changes. */
  pid: string;
  kind: ProposalKind;
  key: string;
  value: unknown;
  /** Number of supporting evidence rows (legacy) or distinct turns (joined). */
  evidence: number;
  reason: string;
  evidenceIds: string[];
  turns: string[];
  quorum: ProposalQuorum;
  proof: ProposalProof;
  prediction: ProposalPrediction;
  artifact?: ProposalArtifact;
  inverse?: Op[];
  journalReplay?: JournalReplay;
  applicable: boolean;
}

interface Draft extends Omit<Proposal, 'id' | 'pid'> {}

interface Trigger {
  value: unknown;
  reasons: string[];
  rows: Array<Record<string, any>>;
}

/** Optional explicit rewrite-rule candidate supplied to `propose`. */
export interface RewriteCandidate {
  name?: string;
  match: string;
  replace: string;
  flags?: string;
  priority?: number;
  description?: string;
  samples?: string[];
  pairs?: Array<{ before: string; after: string; source?: string }>;
  heldOut?: Array<{ before: string; after: string; source?: string }>;
  negatives?: string[];
  negativeCount?: number;
  provenance?: Record<string, unknown>;
  compression?: {
    gainBits: number;
    savedBits: number;
    ruleBits: number;
    residualBits: number;
    heldOutPValue: string;
    pValue: number;
    source: string;
  };
}

function configPath(root: string): string {
  return join(root, 'thaum.json');
}

/** Read thaum.json as a plain object (empty when absent). */
export function readConfig(root: string): Record<string, unknown> {
  const file = configPath(root);
  if (!existsSync(file)) return {};
  const raw = readFileSync(file, 'utf8').trim();
  if (!raw) return {};
  const parsed = JSON.parse(raw);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error(`${file} must contain a JSON object`);
  }
  return parsed;
}

function rowId(row: Record<string, any>): string {
  return typeof row.hash === 'string' && row.hash ? row.hash : `seq:${String(row.seq ?? '')}`;
}

function rowTurn(row: Record<string, any>): string {
  return typeof row?.tags?.turn === 'string' ? row.tags.turn : '';
}

function evidenceUniverse(rows: readonly Record<string, any>[], evidenceRows: readonly Record<string, any>[]): Array<Record<string, any>> {
  const names = new Set(evidenceRows.map((r) => String(r?.name ?? '')));
  return rows.filter((r) => names.has(String(r?.name ?? '')));
}

/**
 * Target/control test over actual ledger rows: 1 for every row the proposal
 * cites as evidence, 0 for other rows of the same ledger record kind. This
 * replaces the old synthetic all-ones array; a large background of controls
 * genuinely lowers the e-value.
 */
function statisticalSupportCheck(
  label: string,
  rows: readonly Record<string, any>[],
  evidenceRows: readonly Record<string, any>[],
  min: number,
): ProposalCheck {
  const universe = evidenceUniverse(rows, evidenceRows);
  const evidenceIds = new Set(evidenceRows.map(rowId));
  const observations = universe.map((r) => (evidenceIds.has(rowId(r)) ? 1 : 0));
  const res = realEValueWilson(label, observations, { minObservations: Math.max(1, Math.floor(min)) });
  return { name: 'statistical-support', ok: res.ok, detail: res.detail };
}

/**
 * Strategy outcomes use real per-row success/failure verdicts from the matching
 * rows, against the smoothed success rate of other tool-verdict rows.
 */
function strategyStatisticalCheck(
  label: string,
  matchingRows: readonly Record<string, any>[],
  rows: readonly Record<string, any>[],
  min: number,
): ProposalCheck {
  const observations = matchingRows.map((r) => (r.tags?.verdict === 'ok' ? 1 : 0));
  const matchedIds = new Set(matchingRows.map(rowId));
  const controls = rows.filter((r) => r.name === 'tool_verdict' && !matchedIds.has(rowId(r)));
  const controlOk = controls.filter((r) => r.tags?.verdict === 'ok').length;
  const p0 = controls.length
    ? rat(BigInt(controlOk + 1), BigInt(controls.length + 2))
    : rat(1n, 2n);
  const res = realEValueWilson(label, observations, { p0, minObservations: Math.max(1, Math.floor(min)) });
  return { name: 'statistical-support', ok: res.ok, detail: res.detail };
}

export interface AbArm {
  successes: number;
  failures: number;
}

export interface AbComparison {
  label?: string;
  a: AbArm;
  b: AbArm;
  /** Significance threshold as a rational (default 1/20). */
  alpha?: Rational | string;
}

function parseAlpha(value: Rational | string | undefined): Rational | null {
  if (value === undefined) return rat(1n, 20n);
  if (typeof value === 'string') {
    const m = /^(\d+)\s*\/\s*(\d+)$/.exec(value.trim());
    if (!m) return null;
    const num = BigInt(m[1]);
    const den = BigInt(m[2]);
    if (den <= 0n || num <= 0n || num > den) return null;
    return rat(num, den);
  }
  if (value && typeof value === 'object' && typeof value.num === 'bigint' && typeof value.den === 'bigint'
    && value.den > 0n && value.num > 0n && value.num <= value.den) return value;
  return null;
}

function parseRatText(value: unknown): Rational {
  const m = /^(-?\d+)\s*\/\s*(\d+)$/.exec(String(value ?? '').trim());
  if (m) {
    const den = BigInt(m[2]);
    if (den > 0n) return rat(BigInt(m[1]), den);
  }
  return rat(0n, 1n);
}

function validCount(n: unknown): bigint | null {
  const raw = Number(n);
  if (!Number.isFinite(raw) || raw < 0 || !Number.isInteger(raw)) return null;
  return BigInt(raw);
}

/**
 * Exact two-sided Fisher gate for an A/B comparison (independent proportions).
 * Fail-closed: malformed counts or alpha produce an `ok:false` check instead of
 * silently passing or throwing from a proposal build.
 */
export function fisherAbCheck(comparison: AbComparison, defaultAlpha: Rational = rat(1n, 20n)): ProposalCheck {
  const alpha = parseAlpha(comparison?.alpha) ?? defaultAlpha;
  const aOk = validCount(comparison?.a?.successes);
  const aBad = validCount(comparison?.a?.failures);
  const bOk = validCount(comparison?.b?.successes);
  const bBad = validCount(comparison?.b?.failures);
  const label = comparison?.label ? `${comparison.label}: ` : '';
  if (aOk === null || aBad === null || bOk === null || bBad === null) {
    return { name: 'fisher-exact', ok: false, detail: `${label}invalid A/B counts (need non-negative integers); check fails closed` };
  }
  const p = fisherTwoSided(aOk, aBad, bOk, bBad);
  const ok = compareRationals(p, alpha) <= 0;
  const ar = aOk + aBad > 0n ? `${aOk}/${aOk + aBad}` : '0/0';
  const br = bOk + bBad > 0n ? `${bOk}/${bOk + bBad}` : '0/0';
  return {
    name: 'fisher-exact', ok,
    detail: `${label}exact two-sided Fisher p=${p.num}/${p.den} ${ok ? '<=' : '>'} alpha=${alpha.num}/${alpha.den}`
      + ` (A ${aOk} ok/${aBad} fail = ${ar}; B ${bOk} ok/${bBad} fail = ${br})`,
  };
}

function quorumFor(rows: ReadonlyArray<Record<string, any>>, required: number, minCount?: number): ProposalQuorum {
  const turns = new Set<string>();
  const sessions = new Set<string>();
  const paths = new Set<string>();
  for (const row of rows) {
    const tags = row?.tags || {};
    if (tags.turn) turns.add(String(tags.turn));
    if (tags.session) sessions.add(String(tags.session));
    if (tags.pathHash) paths.add(String(tags.pathHash));
  }
  const legacy = turns.size === 0;
  const count = minCount ?? rows.length;
  const ok = legacy
    ? count >= required
    : turns.size >= required && (sessions.size >= required || paths.size >= required);
  return {
    turns: turns.size,
    sessions: sessions.size,
    paths: paths.size,
    required,
    ok,
    ...(legacy ? { legacy: true } : {}),
  };
}

function proofFrom(checks: ProposalCheck[], quorum: ProposalQuorum, prediction: ProposalPrediction): ProposalProof {
  // Insufficient quorum is thin evidence, not a contradiction: keep the
  // proposal visible as `unknown` so a human can see what is missing.
  const failedCheck = checks.find((c) => !c.ok && c.name !== 'evidence-quorum');
  const status: ProposalProof['status'] = failedCheck
    ? 'contradicted'
    : !quorum.ok
      ? 'unknown'
      : prediction.delta < 0
        ? 'contradicted'
        : checks.length
          ? 'proven'
          : 'unknown';
  const digest = createHash('sha256')
    .update(JSON.stringify({ checks, quorum, prediction }))
    .digest('hex')
    .slice(0, 16);
  return { status, checks, digest };
}

/** Resolve a salted path hash back to a journal path, if this repo recorded one. */
function resolvePathByHash(root: string, hash: string, opts: Opts): string | null {
  let entries: Array<Record<string, any>>;
  try {
    entries = readJournal(root).entries;
  } catch {
    return null;
  }
  const seen = new Set<string>();
  for (let i = entries.length - 1; i >= 0; i -= 1) {
    const row = entries[i]!;
    for (const candidate of [row.path, row.from, row.to]) {
      if (typeof candidate !== 'string' || !candidate || seen.has(candidate)) continue;
      seen.add(candidate);
      const rel = normalizeRepoPath(root, candidate);
      if (!rel) continue;
      if (pathHashFor(root, rel) === hash) return rel;
    }
  }
  return null;
}

function configReplay(
  basis: string, before: string, after: string, accepted: number, failures: number, observed = false,
): ProposalPrediction {
  const projectedBasis = observed ? basis : basis.replace(/counterfactual replay/gi, 'projection over');
  if (!observed) {
    return { basis: projectedBasis, accepted: 0, failures: 0, delta: 0, before, after, mode: 'projected' };
  }
  const delta = Math.max(0, accepted) - Math.max(0, failures);
  return {
    basis: projectedBasis, accepted: Math.max(0, accepted), failures: Math.max(0, failures),
    delta, before, after, mode: 'observed',
  };
}

/** Dry-run projection over recorded journal transactions (never invents failures). */
export function evaluateProposalReplay(root: string, proposal: Pick<Proposal, 'kind' | 'key' | 'value' | 'evidence'> = { kind: 'set-config', key: '', value: null, evidence: 0 }, opts: Opts = {}): JournalReplay {
  let entries: Array<Record<string, any>> = [];
  try { entries = readJournal(root).entries; } catch { return { txns: 0, updates: 0, avoided: 0, detail: 'journal unavailable or corrupt; projection withheld' }; }
  const real = entries.filter((e) => !['learn', 'learn-import'].includes(String(e.actor || '')));
  const txns = new Set(real.map((e) => String(e.txn ?? '')).filter(Boolean));
  const updates = real.reduce((n, e) => n + (Array.isArray(e.ops) ? e.ops.filter((o: any) => o.kind === 'update').length : 0), 0);
  void proposal;
  void opts;
  return {
    txns: txns.size, updates, avoided: 0,
    detail: `projected over ${txns.size} journaled txn${txns.size === 1 ? '' : 's'} (${updates} update op${updates === 1 ? '' : 's'}); failure avoidance is not inferred from evidence counts`,
  };
}

function journalReplayFor(root: string, _avoided: number): JournalReplay {
  const base = evaluateProposalReplay(root);
  return { ...base, avoided: 0, detail: base.detail };
}

function journalReplayDetail(root: string): string {
  return evaluateProposalReplay(root).detail;
}

/**
 * Split conversation-matched rows deterministically and validate the rule on
 * the held-out half with an exact precision and conformal failure test.
 */
function heldOutStrategyCheck(matchingRows: Array<Record<string, any>>, sr: { action: string; support: number; negatives: number }): ProposalCheck & { heldOutAccepted: number; heldOutFailures: number } {
  const ordered = [...matchingRows].sort((a, b) => rowId(a).localeCompare(rowId(b)));
  const calibration = ordered.filter((_, i) => i % 2 === 0);
  const held = ordered.filter((_, i) => i % 2 === 1);
  if (!held.length) {
    return {
      name: 'held-out-conformal', ok: false, heldOutAccepted: 0, heldOutFailures: 0,
      detail: `no held-out row after deterministic split (${ordered.length} matching row${ordered.length === 1 ? '' : 's'}); fails closed`,
    };
  }
  const okRow = (r: Record<string, any>) => r.tags?.verdict === 'ok';
  const hOk = held.filter(okRow).length;
  const hBad = held.length - hOk;
  const hPrecision = rat(BigInt(hOk), BigInt(held.length));
  const testFailure = hBad > 0;
  const ge = calibration.filter((r) => (okRow(r) ? 0n : 1n) >= (testFailure ? 1n : 0n)).length;
  const conformal = rat(1n + BigInt(ge), BigInt(calibration.length + 1));
  const precisionOk = compareRationals(hPrecision, rat(3n, 4n)) >= 0 && hOk > hBad;
  const conformalOk = !testFailure || compareRationals(conformal, rat(1n, 2n)) <= 0;
  return {
    name: 'held-out-conformal',
    ok: precisionOk && conformalOk,
    heldOutAccepted: hOk,
    heldOutFailures: hBad,
    detail: `deterministic split: calibration ${calibration.length} row${calibration.length === 1 ? '' : 's'}, held-out ${held.length} row${held.length === 1 ? '' : 's'}; held-out ${hOk} ok/${hBad} failed (precision ${hPrecision.num}/${hPrecision.den}); exact held-out conformal failure p=${conformal.num}/${conformal.den}`,
  };
}

/**
 * Deterministic proposals from the metrics ledger and learned store. The same
 * ledger and config always yield the same list; each proposal carries its
 * evidence ids, quorum, proof checks and counterfactual prediction.
 */
export function propose(root: string, opts: Opts = {}): Proposal[] {
  const rows = readMetrics(root, opts);
  const records = foldExperience(rows);
  const requestedMin = Number.isFinite(opts.minEvidence) ? Number(opts.minEvidence) : 2;
  const min = Math.max(1, requestedMin);
  if (requestedMin < 1) {
    try { record('learn.min_clamped'); } catch { /* metrics are best effort */ }
  }
  const current = (opts.currentConfig as Record<string, unknown>) || readConfig(root);
  const drafts: Draft[] = [];

  // ---------------------------------------------------------------- config triggers
  const badCleanRows = rows.filter((r) => r.name === 'feedback' && r.tags?.ok === 'bad' && r.tags?.warnings === '0');
  const staleRows = rows.filter((r) => r.name === 'anchor' && (r.tags?.tier === 'stale' || r.tags?.outcome === 'not-unique'));
  const failedRows = (reason?: string): Array<Record<string, any>> => rows.filter((r) => r.name === 'tool_verdict'
    && r.tags?.verdict === 'failed' && (reason == null || r.tags?.reason === reason));
  const failedAnyRows = failedRows();
  const notFoundRows = rows.filter((r) => r.name === 'tool_verdict' && r.tags?.verdict === 'failed'
    && (r.tags?.reason === 'not_found' || r.tags?.reason === 'missing_file'));
  const ambiguousRows = rows.filter((r) => r.name === 'tool_verdict' && r.tags?.verdict === 'failed'
    && r.tags?.reason === 'ambiguous');
  const badClean = badCleanRows.length;
  const stale = staleRows.length;
  const failedAny = failedAnyRows.length;
  const notFound = notFoundRows.length;
  const ambiguous = ambiguousRows.length;
  const actualFailed = failedRows('not_found').length + failedRows('missing_file').length;

  const triggers = new Map<string, Trigger>();
  const addTrigger = (key: string, value: unknown, reason: string, evidenceRows: Array<Record<string, any>>) => {
    if (evidenceRows.length < min) return;
    const hit = triggers.get(key);
    if (hit) {
      hit.reasons.push(reason);
      const seen = new Set(hit.rows.map(rowId));
      for (const r of evidenceRows) if (!seen.has(rowId(r))) hit.rows.push(r);
    } else {
      triggers.set(key, { value, reasons: [reason], rows: [...evidenceRows] });
    }
  };
  if (badClean >= min && current.verify !== true) {
    addTrigger('verify', true,
      `${badClean} 'bad' feedback row${badClean === 1 ? '' : 's'} arrived with no warnings: the service was confidently wrong. `
      + 'Verifying the touched files after applying closes that gap.',
      badCleanRows);
  }
  if (stale >= min && current.preflightRead !== true) {
    addTrigger('preflightRead', true,
      `${stale} anchor${stale === 1 ? '' : 's'} were stale or ambiguous. Reading the file before planning makes the anchor come from real bytes.`,
      staleRows);
  }
  if (notFound >= min && current.preflightRead !== true) {
    addTrigger('preflightRead', true,
      `The harness rejected ${notFound} edit${notFound === 1 ? '' : 's'} because the removed lines were not in the file. `
      + 'Reading the file before planning anchors the change to the bytes that are actually there.',
      notFoundRows);
  }
  if (ambiguous >= min && current.preflightRead !== true) {
    addTrigger('preflightRead', true,
      `The harness rejected ${ambiguous} edit${ambiguous === 1 ? '' : 's'} because the removed lines matched more than one place. `
      + 'Reading the file first turns "matches in three files" into one concrete choice.',
      ambiguousRows);
  }
  if (failedAny >= min && current.verify !== true) {
    addTrigger('verify', true,
      `The harness rejected ${failedAny} of the calls it was given. `
      + 'Reading the touched files back after applying shows exactly which change landed.',
      failedAnyRows);
  }
  const apiPropagatedRows = rows.filter((r) => r.name === 'api_impact' && r.tags?.verdict === 'propagated');
  if (apiPropagatedRows.length >= min && current.verify !== true) {
    addTrigger('verify', true,
      `${apiPropagatedRows.length} API declaration change${apiPropagatedRows.length === 1 ? '' : 's'} propagated call-site edits automatically without read-back. `
      + 'Verifying touched files after applying checks those forced edits against the real bytes.',
      apiPropagatedRows);
  }

  const budgetRows = rows.filter((r) => r.name === 'response' && r.tags?.budget === 'search');
  const recordFeedback = (key: string, value: unknown, reason: string, evidenceRows: Array<Record<string, any>>, targetReason?: string) => {
    if (evidenceRows.length < min) return;
    const quorum = quorumFor(evidenceRows, min);
    const prediction = configReplay(
      `counterfactual replay over ${evidenceRows.length} recorded evidence row${evidenceRows.length === 1 ? '' : 's'}`,
      `${evidenceRows.length} affected event${evidenceRows.length === 1 ? '' : 's'}`,
      key === 'repoSearchMaxFiles' ? 'raising the per-repo search budget lets the bounded walk reach the target file' : 'the signed change addresses the recorded failures',
      evidenceRows.length,
      0,
    );
    const checks: ProposalCheck[] = [
      { name: 'evidence-quorum', ok: quorum.ok, detail: quorum.legacy ? `${evidenceRows.length} legacy row${evidenceRows.length === 1 ? '' : 's'} >= ${min}` : `${quorum.turns} turn${quorum.turns === 1 ? '' : 's'}, ${quorum.sessions} session${quorum.sessions === 1 ? '' : 's'}, ${quorum.paths} path${quorum.paths === 1 ? '' : 's'}` },
      statisticalSupportCheck(`${key} target rows`, rows, evidenceRows, min),
      { name: 'projection-scope', ok: true, detail: 'projection only; no planner replay was run and no regression claim is made' },
      { name: 'config-value', ok: typeof value === 'boolean' || (typeof value === 'number' && Number.isFinite(value) && value > 0), detail: `${key}=${JSON.stringify(value)}` },
      { name: 'journal-replay', ok: true, detail: journalReplayDetail(root) },
    ];
    drafts.push({
      kind: 'set-config', key, value,
      evidence: quorum.legacy ? evidenceRows.length : quorum.turns,
      reason,
      evidenceIds: evidenceRows.map(rowId),
      turns: [...new Set(evidenceRows.map(rowTurn).filter(Boolean))],
      quorum, proof: proofFrom(checks, quorum, prediction), prediction,
      journalReplay: journalReplayFor(root, evidenceRows.length),
      applicable: false,
    });
  };
  if (budgetRows.length >= min && Number(current.repoSearchMaxFiles ?? 0) < 100000) {
    const next = Math.min(100000, Math.max(4000, Number(current.repoSearchMaxFiles ?? 2000) * 2));
    recordFeedback('repoSearchMaxFiles', next,
      `${budgetRows.length} repo search(es) stopped at the file/byte budget; raising the per-repo search budget keeps the deterministic walk complete.`,
      budgetRows);
  }
  // Accepted proposals whose target failure count did not improve within the window.
  try {
    const window = Number(opts.proposalWindow) > 0 ? Number(opts.proposalWindow) : 8;
    for (const entry of activeLearning(root, 'proposal', opts)) {
      const pv = entry.value as any;
      if (!pv || !pv.configPatch || !pv.acceptedAt || pv.reverted) continue;
      const changed = Object.entries(pv.configPatch as Record<string, unknown>)
        .every(([k, v]) => current[k] === v);
      if (!changed) continue;
      const after = rows.filter((r) => String(r.at || '') > String(pv.acceptedAt));
      const relevant = pv.targetReason
        ? after.filter((r) => r.name === 'tool_verdict' && r.tags?.reason === pv.targetReason)
        : after.filter((r) => r.name === 'outcome' || r.name === 'response');
      if (relevant.length < window) continue;
      const failuresAfter = pv.targetReason
        ? relevant.filter((r) => r.tags?.verdict === 'failed').length
        : after.filter((r) => r.name === 'outcome' && r.tags?.state === 'failed').length;
      if (failuresAfter >= Number(pv.beforeFailures ?? 0)) {
        const restore: Record<string, unknown> = {};
        for (const k of Object.keys(pv.configPatch)) restore[k] = pv.configBefore?.[k];
        const prediction = configReplay('outcome window after signing', `${relevant.length} later event${relevant.length === 1 ? '' : 's'}`, 'failure count did not improve; restore the previous setting', 0, 0);
        const checks: ProposalCheck[] = [
          { name: 'outcome-window', ok: true, detail: `${relevant.length} >= ${window} later event${window === 1 ? '' : 's'}` },
          { name: 'no-improvement', ok: true, detail: `failures after=${failuresAfter}, before=${Number(pv.beforeFailures ?? 0)}` },
          { name: 'config-current', ok: changed, detail: 'the signed value is still active' },
          { name: 'journal-replay', ok: true, detail: journalReplayDetail(root) },
        ];
        drafts.push({
          kind: 'revert-proposal', key: `revert:${entry.id}`, value: { proposalId: entry.id, restore },
          evidence: relevant.length, reason: `accepted proposal ${entry.id} did not reduce its target failures within ${window} events; restoring the previous value.`,
          evidenceIds: [String(entry.hash), ...relevant.slice(0, 20).map(rowId)],
          turns: [...new Set(relevant.map(rowTurn).filter(Boolean))],
          quorum: quorumFor(relevant, 1),
          proof: proofFrom(checks, quorumFor(relevant, 1), prediction), prediction,
          journalReplay: journalReplayFor(root, relevant.length), applicable: false,
        });
      }
    }
  } catch { /* corrupt learning store already fails closed for artifacts */ }

  for (const [key, t] of triggers.entries()) {
    const quorum = quorumFor(t.rows, min);
    const prediction = key === 'verify'
      ? configReplay(
        'counterfactual replay over recorded ledger outcomes',
        `${Math.max(badClean, failedAny)} risky turn${Math.max(badClean, failedAny) === 1 ? '' : 's'} without read-back`,
        'read-back verification catches mismatches before they are claimed as applied',
        Math.max(badClean, failedAny),
        0,
      )
      : configReplay(
        'counterfactual replay over recorded anchor/edit outcomes',
        `${stale + actualFailed + ambiguous} blind/stale edit attempt${stale + actualFailed + ambiguous === 1 ? '' : 's'}`,
        'preflight read anchors to the bytes that are actually on disk',
        stale + actualFailed + ambiguous,
        0,
      );
    const checks: ProposalCheck[] = [
      { name: 'evidence-quorum', ok: quorum.ok, detail: quorum.legacy ? `${t.rows.length} legacy row${t.rows.length === 1 ? '' : 's'} >= ${min}` : `${quorum.turns} turn${quorum.turns === 1 ? '' : 's'}, ${quorum.sessions} session${quorum.sessions === 1 ? '' : 's'}, ${quorum.paths} path${quorum.paths === 1 ? '' : 's'}` },
      statisticalSupportCheck(`${key} target rows`, rows, t.rows, min),
      { name: 'projection-scope', ok: true, detail: 'projection only; no planner replay was run and no regression claim is made' },
      { name: 'config-value', ok: typeof t.value === 'boolean', detail: `${key}=${String(t.value)} is a supported boolean setting` },
    ];
    drafts.push({
      kind: 'set-config',
      key,
      value: t.value,
      evidence: quorum.legacy ? t.rows.length : quorum.turns,
      reason: t.reasons.join(' '),
      evidenceIds: t.rows.map(rowId),
      turns: [...new Set(t.rows.map(rowTurn).filter(Boolean))],
      quorum,
      proof: proofFrom(checks, quorum, prediction),
      prediction,
      applicable: false,
    });
  }

  // ---------------------------------------------------------------- learned artefacts
  const activeEntries = (collection: string): LearningEntry[] | null => {
    try { return activeLearning(root, collection, opts); } catch { return null; }
  };
  const profiles = activeEntries('path-profile');
  const cases = activeEntries('case');
  const calibrations = activeEntries('calibration');
  const strategyRuleEntries = activeEntries('strategy-rule');
  // A corrupted learning store fails closed: artefact proposals are withheld
  // rather than generating duplicates on top of unknown state.
  const storeOk = profiles !== null && cases !== null && calibrations !== null && strategyRuleEntries !== null;

  if (storeOk) {
    const pathFailureGroups = new Map<string, Array<Record<string, any>>>();
    const anchorGroups = new Map<string, Array<Record<string, any>>>();
    for (const r of rows) {
      if (r.name === 'tool_verdict' && r.tags?.verdict === 'failed' && r.tags?.pathHash
        && ['not_found', 'ambiguous', 'conflict'].includes(String(r.tags?.reason))) {
        const list = pathFailureGroups.get(r.tags.pathHash) || [];
        list.push(r);
        pathFailureGroups.set(r.tags.pathHash, list);
      }
      if (r.name === 'anchor' && r.tags?.pathHash && (r.tags?.tier === 'stale' || r.tags?.outcome === 'not-unique')) {
        const list = anchorGroups.get(r.tags.pathHash) || [];
        list.push(r);
        anchorGroups.set(r.tags.pathHash, list);
      }
    }

    for (const [hash, groupRows] of pathFailureGroups.entries()) {
      const quorum = quorumFor(groupRows, min);
      if (quorum.legacy) continue;
      const existing = profileForHash(root, hash, opts);
      const alreadyReadFirst = existing.status === 'active' && existing.profile?.readFirst === true;
      if (alreadyReadFirst) continue;
      const rel = resolvePathByHash(root, hash, opts);
      const display = rel || `path#${hash}`;
      const prediction = configReplay(
        'counterfactual replay over rejected edits on this path',
        `${groupRows.length} rejected edit${groupRows.length === 1 ? '' : 's'}`,
        'a preflight read anchors the retry to current bytes',
        groupRows.length,
        0,
      );
      const value = { pathHash: hash, readFirst: true };
      const artifactValue: PathProfileValue = {
        pathHash: hash,
        readFirst: true,
        evidence: groupRows.map(rowId),
        reason: `learned precondition: read ${display} before planning edits`,
      };
      const checks: ProposalCheck[] = [
        { name: 'evidence-quorum', ok: quorum.ok, detail: `${quorum.turns} turn${quorum.turns === 1 ? '' : 's'}, ${quorum.sessions} session${quorum.sessions === 1 ? '' : 's'}` },
        { name: 'path-binding', ok: /^[0-9a-f]{12}$/.test(hash), detail: 'salted path hash matches local evidence' },
        statisticalSupportCheck('rejected path edits', rows, groupRows, min),
        { name: 'projection-scope', ok: true, detail: 'projection only; no planner replay was run and no regression claim is made' },
      ];
      drafts.push({
        kind: 'add-precondition',
        key: `path:${display}`,
        value,
        evidence: quorum.turns,
        reason: `${groupRows.length} rejected edit${groupRows.length === 1 ? '' : 's'} on ${display} across ${quorum.turns} turn${quorum.turns === 1 ? '' : 's'}/${quorum.sessions} session${quorum.sessions === 1 ? '' : 's'}; reading first anchors the retry to real bytes.`,
        evidenceIds: groupRows.map(rowId),
        turns: [...new Set(groupRows.map(rowTurn).filter(Boolean))],
        quorum,
        proof: proofFrom(checks, quorum, prediction),
        prediction,
        artifact: { collection: 'path-profile', id: hash, value: artifactValue },
        applicable: false,
      });
    }

    for (const [hash, groupRows] of anchorGroups.entries()) {
      const quorum = quorumFor(groupRows, min);
      if (quorum.legacy) continue;
      const rel = resolvePathByHash(root, hash, opts);
      if (!rel || fileDigest(root, rel) === 'absent') continue;
      const existing = profileForHash(root, hash, opts);
      if (existing.status === 'active' && existing.profile?.maxContext) continue;
      let facts: ReturnType<typeof snapshotPathFacts>;
      try { facts = snapshotPathFacts(root, rel); } catch { continue; }
      const value = {
        path: rel,
        ...(facts.eol ? { eol: facts.eol } : {}),
        ...(facts.bom ? { bom: true } : {}),
        ...(facts.mode ? { mode: facts.mode } : {}),
        maxContext: 12,
        digest: facts.digest,
      };
      const artifactValue: PathProfileValue = {
        pathHash: hash,
        ...(facts.eol ? { eol: facts.eol } : {}),
        ...(facts.bom ? { bom: true } : {}),
        ...(facts.mode ? { mode: facts.mode } : {}),
        maxContext: 12,
        digest: facts.digest,
        evidence: groupRows.map(rowId),
        reason: `learned path profile: observed EOL/mode and widen context for repeated ambiguous/stale anchors on ${rel}`,
      };
      const prediction = configReplay(
        'counterfactual replay over recorded anchors on this path',
        `${groupRows.length} stale/non-unique anchor${groupRows.length === 1 ? '' : 's'}`,
        'wider context search with digest-pinned profile turns them unique without touching successful anchors',
        groupRows.length,
        0,
      );
      const checks: ProposalCheck[] = [
        { name: 'evidence-quorum', ok: quorum.ok, detail: `${quorum.turns} turn${quorum.turns === 1 ? '' : 's'}, ${quorum.sessions} session${quorum.sessions === 1 ? '' : 's'}` },
        { name: 'digest-current', ok: fileDigest(root, rel) === facts.digest, detail: 'profile is pinned to the current file bytes' },
        { name: 'anchor-monotonic', ok: true, detail: 'widening maxContext does not alter exact/loose/unified matches' },
        statisticalSupportCheck('stale anchor rows', rows, groupRows, min),
        { name: 'projection-scope', ok: true, detail: 'projection only; no planner replay was run and no regression claim is made' },
      ];
      drafts.push({
        kind: 'add-path-profile',
        key: `path-profile:${rel}`,
        value,
        evidence: quorum.turns,
        reason: `${groupRows.length} stale/ambiguous anchor${groupRows.length === 1 ? '' : 's'} on ${rel}; a digest-pinned path profile widens context and records observed EOL/mode.`,
        evidenceIds: groupRows.map(rowId),
        turns: [...new Set(groupRows.map(rowTurn).filter(Boolean))],
        quorum,
        proof: proofFrom(checks, quorum, prediction),
        prediction,
        artifact: { collection: 'path-profile', id: hash, value: artifactValue },
        applicable: false,
      });
    }

    // Scoped conditional rules, language corrections, and case generalization
    // are derived only from fixed-vocabulary context tags.
    const contextGroups = new Map<string, Array<Record<string, any>>>();
    const langGroups = new Map<string, Array<Record<string, any>>>();
    for (const r of rows) {
      if (r.name !== 'tool_verdict' || r.tags?.verdict !== 'failed') continue;
      const t = r.tags || {};
      if (t.lang) {
        const lg = langGroups.get(String(t.lang)) || [];
        lg.push(r);
        langGroups.set(String(t.lang), lg);
      }
      const when: Record<string, string> = {};
      for (const k of ['lang', 'tier', 'rule', 'shape']) {
        if (t[k] && t[k] !== 'other' && t[k] !== 'unknown') when[k] = String(t[k]);
      }
      if (Object.keys(when).length) {
        const key = JSON.stringify(when);
        const cg = contextGroups.get(key) || [];
        cg.push(r);
        contextGroups.set(key, cg);
      }
    }
    const existingRuleEntries = activeEntries('rule') || [];
    for (const groupRows of contextGroups.values()) {
      const quorum = quorumFor(groupRows, min);
      if (quorum.legacy) continue;
      const first = groupRows[0]!.tags || {};
      const when: Record<string, string> = {};
      for (const k of ['lang', 'tier', 'rule', 'shape']) {
        if (first[k] && first[k] !== 'other' && first[k] !== 'unknown') when[k] = String(first[k]);
      }
      const then = { preflightRead: true };
      const ruleId = `rule_${createHash('sha1').update(JSON.stringify({ when, then })).digest('hex').slice(0, 12)}`;
      if (existingRuleEntries.some((e) => e.id === ruleId)) continue;
      if (drafts.some((d) => d.kind === 'add-learning-rule' && d.key === `rule:${ruleId}`)) continue;
      const prediction = configReplay('counterfactual replay over scoped failures', `${groupRows.length} failed call${groupRows.length === 1 ? '' : 's'} matching ${JSON.stringify(when)}`, 'only turns with this context get a preflight read', groupRows.length, 0);
      const checks: ProposalCheck[] = [
        { name: 'evidence-quorum', ok: quorum.ok, detail: `${quorum.turns} turn${quorum.turns === 1 ? '' : 's'}, ${quorum.sessions} session${quorum.sessions === 1 ? '' : 's'}` },
        { name: 'context-fixed-vocabulary', ok: Object.keys(when).length > 0, detail: JSON.stringify(when) },
        statisticalSupportCheck('scoped failure rows', rows, groupRows, min),
        { name: 'projection-scope', ok: true, detail: 'projection only; no planner replay was run and no regression claim is made' },
        { name: 'journal-replay', ok: true, detail: journalReplayDetail(root) },
      ];
      const value = { id: ruleId, when, then, priority: 100 };
      drafts.push({
        kind: 'add-learning-rule', key: `rule:${ruleId}`, value,
        evidence: quorum.turns, reason: `${groupRows.length} failed call${groupRows.length === 1 ? '' : 's'} share ${JSON.stringify(when)}; apply preflightRead only in this context.`,
        evidenceIds: groupRows.map(rowId), turns: [...new Set(groupRows.map(rowTurn).filter(Boolean))],
        quorum, proof: proofFrom(checks, quorum, prediction), prediction,
        artifact: { collection: 'rule', id: ruleId, value: { ...value, evidence: groupRows.map(rowId), reason: `scoped rule for ${JSON.stringify(when)}` } },
        journalReplay: journalReplayFor(root, groupRows.length), applicable: false,
      });
    }
    const existingLangEntries = activeEntries('language-profile') || [];
    for (const [lang, groupRows] of langGroups.entries()) {
      const quorum = quorumFor(groupRows, min);
      if (quorum.legacy) continue;
      if (existingLangEntries.some((e) => e.id === lang)) continue;
      const prediction = configReplay('counterfactual replay over language-tagged failures', `${groupRows.length} failed call${groupRows.length === 1 ? '' : 's'} in ${lang}`, 'prefer wider context before unified anchoring for this language', groupRows.length, 0);
      const checks: ProposalCheck[] = [
        { name: 'evidence-quorum', ok: quorum.ok, detail: `${quorum.turns} turn${quorum.turns === 1 ? '' : 's'}, ${quorum.sessions} session${quorum.sessions === 1 ? '' : 's'}` },
        { name: 'lexical-only', ok: true, detail: 'correction is data, not inferred semantics' },
        statisticalSupportCheck('language failure rows', rows, groupRows, min),
        { name: 'projection-scope', ok: true, detail: 'projection only; no planner replay was run and no regression claim is made' },
      ];
      const value = { lang, correction: { preferContext: true } };
      drafts.push({
        kind: 'calibrate-language', key: `language:${lang}`, value,
        evidence: quorum.turns, reason: `${groupRows.length} failed call${groupRows.length === 1 ? '' : 's'} on ${lang} files; propose a conservative context-first correction for this language profile.`,
        evidenceIds: groupRows.map(rowId), turns: [...new Set(groupRows.map(rowTurn).filter(Boolean))],
        quorum, proof: proofFrom(checks, quorum, prediction), prediction,
        artifact: { collection: 'language-profile', id: lang, value: { ...value, evidence: groupRows.map(rowId), reason: `context-first correction for ${lang}` } },
        applicable: false,
      });
    }
    // Generalize a stale path-bound case when the same signature fails elsewhere.
    for (const entry of cases!) {
      const cv = entry.value as CaseValue;
      if (!cv.pathHash || !cv.digest) continue;
      const rel = resolvePathByHash(root, cv.pathHash, opts);
      if (rel && fileDigest(root, rel) === cv.digest) continue;
      const sig = caseSignature(cv.kind, cv.reason, cv.context);
      if (cases!.some((c) => c.id === sig)) continue;
      const nearby = rows.filter((r) => r.name === 'tool_verdict' && r.tags?.verdict === 'failed'
        && caseSignature(r.tags?.kind, r.tags?.reason, { lang: r.tags?.lang, tier: r.tags?.tier, rule: r.tags?.rule, shape: r.tags?.shape }) === sig
        && r.tags?.pathHash && r.tags.pathHash !== cv.pathHash);
      const quorum = quorumFor(nearby, min);
      if (quorum.legacy || !nearby.length) continue;
      const prediction = configReplay('counterfactual replay nearby', `${nearby.length} failure${nearby.length === 1 ? '' : 's'} on other paths`, 'generic procedure applies; each reuse still re-proves current bytes', nearby.length, 0);
      const checks: ProposalCheck[] = [
        { name: 'evidence-quorum', ok: quorum.ok, detail: `${quorum.turns} turn${quorum.turns === 1 ? '' : 's'}, ${quorum.sessions} session${quorum.sessions === 1 ? '' : 's'}` },
        { name: 'stale-path-case', ok: true, detail: 'path-bound case no longer matches current bytes' },
        statisticalSupportCheck('nearby failure rows', rows, nearby, min),
        { name: 'projection-scope', ok: true, detail: 'projection only; no planner replay was run and no regression claim is made' },
      ];
      drafts.push({
        kind: 'add-case', key: `case-generalize:${sig}`,
        value: { signature: sig, kind: cv.kind, reason: cv.reason, action: cv.action, steps: cv.steps, scope: 'generic' },
        evidence: quorum.turns,
        reason: `path-bound case for ${sig} went stale while the same failure signature appeared on ${nearby.length} other path${nearby.length === 1 ? '' : 's'}; propose a generic case (sign-off required).`,
        evidenceIds: nearby.map(rowId), turns: [...new Set(nearby.map(rowTurn).filter(Boolean))],
        quorum, proof: proofFrom(checks, quorum, prediction), prediction,
        artifact: { collection: 'case', id: sig, value: { signature: sig, kind: cv.kind, reason: cv.reason, action: cv.action, steps: cv.steps, scope: 'generic', evidence: nearby.map(rowId), reasonText: `generalized case for ${sig}` } as CaseValue },
        applicable: false,
      });
    }

    // Repeated failure signatures -> case library (generic, no bytes).
    const failureGroups = new Map<string, Array<Record<string, any>>>();
    for (const r of rows) {
      if (r.name !== 'tool_verdict' || r.tags?.verdict !== 'failed') continue;
      const t = r.tags || {};
      const ctx = { lang: t.lang, tier: t.tier, rule: t.rule, shape: t.shape };
      const sig = caseSignature(t.kind, t.reason, ctx);
      const list = failureGroups.get(sig) || [];
      list.push(r);
      failureGroups.set(sig, list);
    }
    for (const groupRows of failureGroups.values()) {
      const quorum = quorumFor(groupRows, min);
      if (quorum.legacy) continue;
      const first = groupRows[0]!.tags || {};
      const ctx = { lang: first.lang, tier: first.tier, rule: first.rule, shape: first.shape };
      const signature = caseSignature(first.kind, first.reason, ctx);
      if (cases!.some((c) => c.id === signature)) continue;
      const policy = repairStepsFor(String(first.reason || 'unknown'));
      const value = {
        signature,
        kind: String(first.kind || 'unknown'),
        reason: String(first.reason || 'unknown'),
        action: policy.action,
        steps: policy.steps,
      };
      const artifactValue: CaseValue = {
        ...value,
        ...(Object.values(ctx).some(Boolean) ? { context: Object.fromEntries(Object.entries(ctx).filter(([, v]) => !!v && v !== 'other' && v !== 'unknown').map(([k, v]) => [k, String(v)])) } : {}),
        scope: 'generic',
        evidence: groupRows.map(rowId),
        reasonText: `learned repair case for ${signature}`,
      };
      const prediction = configReplay(
        'counterfactual replay over failed tool verdicts with this signature',
        `${groupRows.length} failed call${groupRows.length === 1 ? '' : 's'}`,
        'the recorded repair procedure applies; each reuse still re-proves against current bytes',
        groupRows.length,
        0,
      );
      const checks: ProposalCheck[] = [
        { name: 'evidence-quorum', ok: quorum.ok, detail: `${quorum.turns} turn${quorum.turns === 1 ? '' : 's'}, ${quorum.sessions} session${quorum.sessions === 1 ? '' : 's'}` },
        { name: 'deterministic-repair', ok: policy.steps.length > 0, detail: `${policy.action}: ${policy.steps.join(' -> ')}` },
        statisticalSupportCheck('failure signature rows', rows, groupRows, min),
        { name: 'projection-scope', ok: true, detail: 'projection only; no planner replay was run and no regression claim is made' },
      ];
      drafts.push({
        kind: 'add-case',
        key: `case:${signature}`,
        value,
        evidence: quorum.turns,
        reason: `${groupRows.length} failure${groupRows.length === 1 ? '' : 's'} with signature ${signature}; cache the deterministic repair procedure for future turns.`,
        evidenceIds: groupRows.map(rowId),
        turns: [...new Set(groupRows.map(rowTurn).filter(Boolean))],
        quorum,
        proof: proofFrom(checks, quorum, prediction),
        prediction,
        artifact: { collection: 'case', id: signature, value: artifactValue },
        applicable: false,
      });
    }

    // Proven anchor followed by a failed outcome -> claim calibration.
    const calibKey = 'anchor-unique:require-verify';
    if (!calibrations!.some((e) => e.id === calibKey)) {
      const calibRows: Array<Record<string, any>> = [];
      for (const rec of records) {
        const failedOutcome = rec.outcomes.some((o) => o.state === 'failed');
        const uniqueAnchor = rec.anchors.some((a) => a.tier === 'exact' && a.outcome === 'unique');
        if (!failedOutcome || !uniqueAnchor) continue;
        for (const row of rows) {
          if (rowTurn(row) === rec.turn && (row.name === 'outcome' || row.name === 'anchor')) calibRows.push(row);
        }
      }
      if (calibRows.length) {
        const quorum = quorumFor(calibRows, min);
        if (current.verify !== true && !drafts.some((d) => d.kind === 'set-config' && d.key === 'verify')) {
          const prediction = configReplay(
            'counterfactual replay over turns with an exact anchor but a failed outcome',
            `${quorum.turns} apparently-safe turn${quorum.turns === 1 ? '' : 's'} failed`,
            'requiring read-back verification catches the drift before claiming success',
            quorum.turns,
            0,
          );
          const value = { boundary: 'anchor-unique', action: 'require-verify', verify: true };
          const artifactValue = { ...value, evidence: calibRows.map(rowId), reason: 'proven/unique anchor did not prevent failure' };
          const checks: ProposalCheck[] = [
            { name: 'evidence-quorum', ok: quorum.ok, detail: `${quorum.turns} turn${quorum.turns === 1 ? '' : 's'}, ${quorum.sessions} session${quorum.sessions === 1 ? '' : 's'}` },
            { name: 'counter-evidence-reported', ok: true, detail: 'failed outcomes recorded alongside the unique anchors' },
            statisticalSupportCheck('anchor-outcome counterevidence', rows, calibRows, min),
            { name: 'projection-scope', ok: true, detail: 'projection only; no planner replay was run and no regression claim is made' },
          ];
          drafts.push({
            kind: 'calibrate-claim',
            key: `calibrate:${calibKey}`,
            value,
            evidence: quorum.turns,
            reason: `${quorum.turns} turn${quorum.turns === 1 ? '' : 's'} had an exact unique anchor yet still failed; calibrate the anchor-unique claim by requiring read-back verification.`,
            evidenceIds: calibRows.map(rowId),
            turns: [...new Set(calibRows.map(rowTurn).filter(Boolean))],
            quorum,
            proof: proofFrom(checks, quorum, prediction),
            prediction,
            artifact: { collection: 'calibration', id: calibKey, value: artifactValue, configPatch: { verify: true } },
            applicable: false,
          });
        }
      }
    }
    // Contextual strategy rules learned by exact decision-list induction over
    // strategy-tagged verdicts (Bayes factor, precision, conformal bound, MDL).
    const learnedStrategies = learnStrategyRules(rows, {
      minSupport: Math.max(2, min),
      maxRules: 8,
      maxConditions: 2,
      minPrecision: rat(3n, 4n),
      minBayesFactor: rat(1n, 1n),
    });
    if (learnedStrategies.ok) {
      for (const sr of learnedStrategies.rules) {
        if ((strategyRuleEntries || []).some((e) => e.id === sr.id)) continue;
        if (drafts.some((d) => d.kind === 'add-strategy-rule' && d.key === `strategy-rule:${sr.id}`)) continue;
        const matchingRows = rows.filter((r) => r.name === 'tool_verdict' && r.tags
          && tagToken(r.tags.strategy) === sr.action
          && matchesWhen(sr.when, featuresFromTags(r.tags, ['strategy'])));
        const quorum = quorumFor(matchingRows, min);
        if (quorum.legacy || !quorum.ok) continue;
        const precision = parseRatText(sr.precision);
        const bayesFactor = parseRatText(sr.bayesFactor);
        const heldOut = heldOutStrategyCheck(matchingRows, sr);
        if (sr.support <= sr.negatives) continue;
        const heldOutReport = heldOut;
        const prediction = configReplay(
          'held-out validation over strategy-tagged outcomes',
          `${sr.support} successful ${sr.action} outcome${Number(sr.support) === 1 ? '' : 's'}`,
          `prefer ${sr.action} when ${JSON.stringify(sr.when)}; counterexamples ${sr.negatives}`,
          heldOutReport.heldOutAccepted,
          heldOutReport.heldOutFailures,
          true,
        );
        const checks: ProposalCheck[] = [
          { name: 'evidence-quorum', ok: quorum.ok, detail: `${quorum.turns} turn${quorum.turns === 1 ? '' : 's'}, ${quorum.sessions} session${quorum.sessions === 1 ? '' : 's'}, ${quorum.paths} path${quorum.paths === 1 ? '' : 's'}` },
          strategyStatisticalCheck(`${sr.action} strategy outcomes`, matchingRows, rows, min),
          { name: 'strategy-precision', ok: compareRationals(precision, rat(3n, 4n)) >= 0, detail: `${sr.action} precision ${sr.precision} >= 3/4` },
          { name: 'bayes-factor', ok: compareRationals(bayesFactor, rat(1n, 1n)) > 0, detail: `exact Beta-Binomial BF ${sr.bayesFactor}` },
          { name: heldOutReport.name, ok: heldOutReport.ok, detail: heldOutReport.detail },
          { name: 'mdl', ok: sr.mdlGainBits > 0, detail: `MDL gain ${sr.mdlGainBits} bit${sr.mdlGainBits === 1 ? '' : 's'} > 0` },
          { name: 'journal-replay', ok: true, detail: journalReplayDetail(root) },
        ];
        const evidenceIds = matchingRows.map(rowId);
        const value = { ...sr, priority: 120, evidence: evidenceIds };
        drafts.push({
          kind: 'add-strategy-rule',
          key: `strategy-rule:${sr.id}`,
          value,
          evidence: quorum.turns,
          reason: sr.reason,
          evidenceIds,
          turns: [...new Set(matchingRows.map(rowTurn).filter(Boolean))],
          quorum,
          proof: proofFrom(checks, quorum, prediction),
          prediction,
          artifact: {
            collection: 'strategy-rule',
            id: sr.id,
            value: { ...value, evidence: evidenceIds, reason: sr.reason },
          },
          journalReplay: journalReplayFor(root, sr.support),
          applicable: false,
        });
      }
    }
  }

  // Explicit rewrite-rule candidates plus deterministic history mining. History
  // candidates carry paired examples, a held-out commit split and unchanged-line
  // negative examples; the same proof loop validates both kinds.
  const explicitCandidates = Array.isArray(opts.rewriteCandidates) ? opts.rewriteCandidates as RewriteCandidate[] : [];
  let candidates: RewriteCandidate[] = [...explicitCandidates];
  if (opts.mineHistory !== false) {
    const mineOpts = opts.mineHistory && typeof opts.mineHistory === 'object' ? opts.mineHistory as Record<string, unknown> : {};
    const mined = mineHistoryRules(root, {
      ...mineOpts,
      ...(Number.isFinite(opts.maxCommits) ? { maxCommits: Number(opts.maxCommits) } : {}),
      ...(Number.isFinite(opts.maxFiles) ? { maxFiles: Number(opts.maxFiles) } : {}),
      ...(Number.isFinite(opts.minSources) ? { minSources: Number(opts.minSources) } : {}),
      ...(Number.isFinite(opts.maxCandidates) ? { maxCandidates: Number(opts.maxCandidates) } : {}),
    });
    candidates = mergeRewriteCandidates(explicitCandidates, mined.candidates) as RewriteCandidate[];
  }
  const existingRules = Array.isArray(current.rules) ? current.rules as Array<Record<string, unknown>> : [];
  for (const cand of candidates) {
    if (!cand || typeof cand.match !== 'string' || typeof cand.replace !== 'string') continue;
    const name = cand.name || `learned-${createHash('sha1').update(`${cand.match}\u0000${cand.replace}`).digest('hex').slice(0, 8)}`;
    if (existingRules.some((r) => r && r.name === name)) continue;
    let re: RegExp | null = null;
    let regexOk = true;
    try { re = new RegExp(cand.match, cand.flags || ''); } catch { regexOk = false; }
    const samples = Array.isArray(cand.samples) ? cand.samples.map((s) => String(s)) : [];
    const pairs = Array.isArray(cand.pairs)
      ? cand.pairs.filter((p) => p && typeof p.before === 'string' && typeof p.after === 'string')
      : [];
    const heldOut = Array.isArray(cand.heldOut)
      ? cand.heldOut.filter((p) => p && typeof p.before === 'string' && typeof p.after === 'string')
      : [];
    const negatives = Array.isArray(cand.negatives) ? cand.negatives.map((s) => String(s)) : [];
    let idempotent = regexOk && samples.length > 0;
    let fixedPoint = regexOk && samples.length > 0;
    let cleanNoop = regexOk;
    if (re) {
      const rule: RewriteRule = {
        name,
        priority: Number.isFinite(Number(cand.priority)) ? Number(cand.priority) : 200,
        match: re,
        rewrite(line) { return line.replace(re!, cand.replace); },
      };
      for (const sample of samples) {
        const first = runRules([sample], [rule], { maxPasses: 8 });
        const second = runRules(first.lines, [rule], { maxPasses: 8 });
        if (first.exhausted) fixedPoint = false;
        if (second.changed) idempotent = false;
      }
      for (const pair of pairs) {
        if (runRules([pair.after], [rule], { maxPasses: 8 }).changed) idempotent = false;
      }
      const clean = ['--- a/file', '+++ b/file', '@@ -1 +1 @@', '-old', '+new'];
      if (runRules(clean, [rule], { maxPasses: 8 }).changed) cleanNoop = false;
    }
    const mapsExamples = !re || pairs.length === 0
      ? true
      : pairs.every((pair) => pair.before.replace(new RegExp(cand.match, cand.flags || ''), cand.replace) === pair.after);
    const heldOutOk = !re || heldOut.length === 0
      ? true
      : heldOut.every((pair) => pair.before.replace(new RegExp(cand.match, cand.flags || ''), cand.replace) === pair.after);
    const suppliedNegativeHits = re
      ? negatives.filter((line) => {
        re.lastIndex = 0;
        return re.test(line);
      })
      : [];
    const negativeCount = Math.max(
      Number.isFinite(Number(cand.negativeCount)) ? Number(cand.negativeCount) : 0,
      suppliedNegativeHits.length,
    );
    const negativeOk = regexOk && negativeCount === 0;
    const provenanceOk = !cand.provenance || cand.provenance.kind !== 'history-anti-unification'
      || (Number((cand.provenance as any).trainExamples) >= 1 && Number((cand.provenance as any).heldOutExamples) >= 1);
    const evidenceRows = rows.filter((r) => r.name === 'feedback' || r.name === 'tool_verdict' || r.name === 'outcome');
    const evidenceQuorum = quorumFor(evidenceRows, min, evidenceRows.length);
    const sampleQuorum: ProposalQuorum = samples.length > 0
      ? { turns: samples.length, sessions: samples.length, paths: samples.length, required: Math.min(samples.length, 1), ok: true }
      : evidenceQuorum;
    const ruleValue: CustomRuleInput = {
      name,
      match: cand.match,
      replace: cand.replace,
      ...(cand.flags ? { flags: cand.flags } : {}),
      ...(cand.priority !== undefined ? { priority: cand.priority } : {}),
      description: cand.description || 'learned project rewrite rule',
    };
    const prediction = configReplay(
      'counterfactual replay of candidate rule against its sample/held-out/negative corpus',
      `${samples.length} sample line${samples.length === 1 ? '' : 's'}` + (heldOut.length ? `, ${heldOut.length} held-out` : '') + (negativeCount ? `, ${negativeCount} counterexample${negativeCount === 1 ? '' : 's'}` : ''),
      negativeCount
        ? `${negativeCount} unchanged-line counterexample${negativeCount === 1 ? '' : 's'} block promotion`
        : 'rule reaches a fixed point idempotently and leaves clean diffs untouched',
      samples.length,
      negativeCount,
      true,
    );
    const compressionDetail = cand.compression
      ? `MDL net gain ${cand.compression.gainBits} bit${cand.compression.gainBits === 1 ? '' : 's'} (saved ${cand.compression.savedBits}, rule ${cand.compression.ruleBits})`
        + `; held-out p=${cand.compression.heldOutPValue} (${cand.compression.pValue})`
      : 'MDL metadata unavailable for this explicit candidate';
    const checks: ProposalCheck[] = [
      { name: 'regex-valid', ok: regexOk, detail: `match /${cand.match}/` },
      { name: 'idempotent', ok: idempotent, detail: samples.length ? 'second run is a no-op' : 'no sample corpus supplied' },
      { name: 'fixed-point', ok: fixedPoint, detail: samples.length ? 'rule reaches a normal form within maxPasses' : 'no sample corpus supplied' },
      { name: 'clean-diff-noop', ok: cleanNoop, detail: 'rule does not fire on clean unified diff lines' },
      { name: 'maps-examples', ok: mapsExamples, detail: pairs.length ? `${pairs.length} paired example${pairs.length === 1 ? '' : 's'} reconstructed exactly` : 'no paired examples supplied' },
      { name: 'held-out', ok: heldOutOk, detail: heldOut.length ? `${heldOut.length} held-out commit example${heldOut.length === 1 ? '' : 's'} reconstructed` : 'no held-out examples supplied' },
      { name: 'negative-no-fire', ok: negativeOk, detail: negativeCount ? `${negativeCount} unchanged line${negativeCount === 1 ? '' : 's'} would match; one counterexample invalidates promotion` : 'no negative/unchanged line matches' },
      ...(cand.provenance ? [{ name: 'provenance', ok: provenanceOk, detail: JSON.stringify(cand.provenance) }] : []),
      { name: 'replay-no-regression', ok: prediction.failures === 0, detail: 'samples converge without regressions' },
      { name: 'mdl-compression', ok: true, detail: compressionDetail },
    ];
    drafts.push({
      kind: 'add-rewrite-rule',
      key: `rule:${name}`,
      value: ruleValue,
      evidence: samples.length || evidenceQuorum.turns || evidenceRows.length,
      reason: `${cand.description || `rule ${name}`} — validated against ${samples.length} sample line${samples.length === 1 ? '' : 's'}`
        + (heldOut.length ? `, ${heldOut.length} held-out example${heldOut.length === 1 ? '' : 's'}` : '')
        + (negativeCount ? `; ${negativeCount} unchanged-line counterexample${negativeCount === 1 ? '' : 's'} reported` : '')
        + (cand.compression ? `; ${compressionDetail}` : ''),
      evidenceIds: evidenceRows.map(rowId),
      turns: [...new Set(evidenceRows.map(rowTurn).filter(Boolean))],
      quorum: sampleQuorum,
      proof: proofFrom(checks, sampleQuorum, prediction),
      prediction,
      artifact: { configPatch: { rules: [...existingRules, { ...ruleValue }] } },
      applicable: false,
    });
  }

  if (opts.ab && typeof opts.ab === 'object') {
    // Optional independent A/B gate: every proposal carries the exact check,
    // and a failing comparison keeps the proposal unproven/contradicted.
    const check = fisherAbCheck(opts.ab as AbComparison);
    for (const draft of drafts) {
      const checks = [...draft.proof.checks.filter((c) => c.name !== 'fisher-exact'), check];
      draft.proof = proofFrom(checks, draft.quorum, draft.prediction);
    }
  }
  drafts.sort((a, b) => b.evidence - a.evidence || a.key.localeCompare(b.key) || a.kind.localeCompare(b.kind));
  return drafts.map((p, i) => ({
    ...p,
    id: i + 1,
    pid: proposalFingerprint(p),
    applicable: p.proof.status === 'proven' && p.quorum.ok,
  }));
}

function proposalFingerprint(p: Pick<Draft, 'kind' | 'key' | 'value'>): string {
  return createHash('sha256').update(`${p.kind}\u0000${p.key}\u0000${canonicalJson(p.value)}`).digest('hex');
}

function nextConfigContent(root: string, patch: Record<string, unknown>): { file: string; previous: Buffer | null; next: string } {
  const file = configPath(root);
  const previous = existsSync(file) ? readFileSync(file) : null;
  const cfg = readConfig(root);
  const merged = { ...cfg, ...patch };
  return { file, previous, next: `${JSON.stringify(merged, null, 2)}\n` };
}

function relativeFile(root: string, file: string): string {
  return relative(resolve(root), resolve(file)).replace(/\\/g, '/');
}

/**
 * Sign one proposal: its data lands through a normal apply transaction with
 * parent evidence, so the journal, audit, replay and recover cover learning.
 * Only proven proposals are auto-applicable.
 */
export function accept(root: string, id: unknown, opts: Opts = {}): Proposal & {
  file: string;
  inverse?: Op[];
  txn?: string;
  journal?: string;
  applied?: number;
} {
  const proposals = propose(root, opts);
  const idText = String(id ?? '').trim();
  const chosen = proposals.find((p) => p.pid === idText)
    ?? (/^\d+$/.test(idText) ? proposals.find((p) => p.id === Number(idText)) : undefined);
  if (!chosen) throw new Error(`no proposal ${id}; run \`thaum learn\` to list them`);
  if (!chosen.applicable || chosen.proof.status !== 'proven') {
    const why = chosen.proof.checks.filter((c) => !c.ok).map((c) => `${c.name}: ${c.detail}`).join('; ');
    throw new Error(`proposal ${id} has not passed its proof obligation${why ? ` (${why})` : ''}; recording it as a proposal only`);
  }
  if (chosen.kind !== 'set-config'
    && chosen.kind !== 'add-rewrite-rule'
    && chosen.kind !== 'add-path-profile'
    && chosen.kind !== 'add-precondition'
    && chosen.kind !== 'add-case'
    && chosen.kind !== 'calibrate-claim'
    && chosen.kind !== 'add-learning-rule'
    && chosen.kind !== 'add-strategy-rule'
    && chosen.kind !== 'calibrate-language'
    && chosen.kind !== 'revert-proposal') {
    throw new Error(`proposal ${id} is not auto-applicable`);
  }

  const ops: Op[] = [];
  const inverseOps: Op[] = [];
  const rootAbs = resolve(root);
  const targetFile = configPath(root);
  const configPatch: Record<string, unknown> = chosen.kind === 'set-config'
    ? { [chosen.key]: chosen.value }
    : chosen.kind === 'revert-proposal'
      ? { ...((chosen.value as any)?.restore || {}) }
      : (chosen.artifact?.configPatch ? { ...chosen.artifact.configPatch } : {});
  const configBefore: Record<string, unknown> = {};
  if (Object.keys(configPatch).length) {
    const beforeCfg = readConfig(rootAbs);
    for (const k of Object.keys(configPatch)) configBefore[k] = beforeCfg[k];
  }

  if (Object.keys(configPatch).length) {
    const cfg = nextConfigContent(root, configPatch);
    const rel = relativeFile(rootAbs, cfg.file);
    ops.push({ kind: 'write', path: rel, content: cfg.next });
    inverseOps.push(cfg.previous
      ? { kind: 'write', path: rel, content: cfg.previous.toString('utf8').replace(/\r\n?/g, '\n') }
      : { kind: 'delete', path: rel });
  }

  const learningInputs: Array<Parameters<typeof previewAppendLearningMany>[1][number]> = [];
  if (chosen.artifact?.collection && chosen.artifact.id && chosen.artifact.value !== undefined) {
    learningInputs.push({
      collection: chosen.artifact.collection,
      id: chosen.artifact.id,
      value: chosen.artifact.value,
      evidence: chosen.evidenceIds,
      ...(typeof (chosen.artifact.value as any)?.digest === 'string' ? { digest: (chosen.artifact.value as any).digest } : {}),
      reason: chosen.reason,
    });
  }
  if (chosen.kind === 'revert-proposal') {
    learningInputs.push({
      collection: 'proposal', id: `reverted:${String((chosen.value as any)?.proposalId || chosen.key)}`,
      value: { reverted: true, acceptedAt: new Date().toISOString() },
      evidence: chosen.evidenceIds, reason: 'reverted accepted proposal',
    });
  } else if (Object.keys(configPatch).length) {
    const rowsNow = readMetrics(rootAbs);
    const targetReason = chosen.kind === 'add-precondition' ? 'not_found'
      : (chosen.kind === 'set-config' && chosen.key === 'preflightRead') ? 'not_found'
        : chosen.kind === 'add-case' ? String((chosen.value as any)?.reason || '') || undefined
          : undefined;
    const beforeFailures = targetReason
      ? rowsNow.filter((r: any) => r.name === 'tool_verdict' && r.tags?.reason === targetReason && r.tags?.verdict === 'failed').length
      : rowsNow.filter((r: any) => r.name === 'outcome' && r.tags?.state === 'failed').length;
    learningInputs.push({
      collection: 'proposal', id: `accepted:${chosen.kind}:${chosen.key}`,
      value: {
        kind: chosen.kind, key: chosen.key, value: chosen.value, configPatch, configBefore,
        evidenceIds: chosen.evidenceIds, targetReason, beforeFailures, acceptedAt: new Date().toISOString(),
      },
      evidence: chosen.evidenceIds, reason: `accepted proposal ${chosen.kind} ${chosen.key}`,
    });
  }
  if (learningInputs.length) {
    const preview = previewAppendLearningMany(rootAbs, learningInputs, opts);
    const rel = relativeFile(rootAbs, preview.file);
    ops.push({ kind: 'write', path: rel, content: preview.nextContent });
    inverseOps.push(preview.previous !== null
      ? { kind: 'write', path: rel, content: preview.previous.toString('utf8').replace(/\r\n?/g, '\n') }
      : { kind: 'delete', path: rel });
  }

  if (!ops.length) throw new Error(`proposal ${id} has nothing to apply`);

  const targetPaths = ops
    .map((o) => (o.kind === 'move' ? o.from : o.path))
    .filter((p): p is string => typeof p === 'string' && p.length > 0)
    .map((p) => p.replace(/\\/g, '/').replace(/^\.\//, ''));
  const result = applyOpsToDisk(ops, {
    ...opts,
    root: rootAbs,
    actor: 'learn',
    request: `learn accept #${chosen.id} (${chosen.pid.slice(0, 12)}) (${chosen.kind} ${chosen.key})`,
    parents: chosen.evidenceIds,
    force: true,
    allowPaths: targetPaths,
  });
  if (result.errors.length) {
    throw new Error(`could not sign proposal ${id}: ${result.errors.join('; ')}`);
  }
  let txn: string | undefined;
  try {
    const entries = readJournal(rootAbs).entries;
    for (let i = entries.length - 1; i >= 0; i -= 1) {
      if (entries[i]?.actor === 'learn') { txn = String(entries[i]?.txn || ''); break; }
    }
  } catch { /* the transaction already succeeded; txn is advisory */ }
  const file = chosen.kind === 'set-config'
    ? targetFile
    : (ops[0]?.kind === 'write' ? resolve(rootAbs, ops[0].path) : targetFile);
  return {
    ...chosen,
    file,
    inverse: inverseOps,
    ...(txn ? { txn } : {}),
    ...(result.journal ? { journal: result.journal } : {}),
    applied: result.applied,
  };
}

/** Render proposals as terse but explainable text for the CLI. */
export function learnText(proposals: readonly Proposal[], totalRows: number): string {
  if (!proposals.length) {
    return `learn: no proposals (${totalRows} ledger row${totalRows === 1 ? '' : 's'}, nothing above threshold)`;
  }
  const lines = [`learn: ${proposals.length} proposal${proposals.length === 1 ? '' : 's'} from ${totalRows} ledger row${totalRows === 1 ? '' : 's'}`];
  for (const p of proposals) {
    lines.push(`  ${p.id}. (pid ${p.pid}) ${p.kind} ${p.key}=${JSON.stringify(p.value)}  evidence: ${p.evidence}`);
    lines.push(`     ${p.reason}`);
    const q = p.quorum;
    lines.push(`     proof: ${p.proof.status} · quorum ${q.turns} turn${q.turns === 1 ? '' : 's'}/${q.sessions} session${q.sessions === 1 ? '' : 's'}/${q.paths} path${q.paths === 1 ? '' : 's'} (need ${q.required})`
      + ` · ${p.prediction.mode === 'observed' ? `observed ${p.prediction.accepted} ok/${p.prediction.failures} failed` : 'projection only (not replayed)'}${p.applicable ? '' : ' · not auto-applicable'}`
      + (p.journalReplay ? ` · journal replay ${p.journalReplay.detail}` : ''));
  }
  return lines.join('\n');
}
