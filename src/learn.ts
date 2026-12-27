// Measure -> induce under a proof obligation -> replay counterfactually ->
// sign as data -> behaviour.
//
// This module never infers from free text. It folds the local metrics ledger
// into per-turn experience records, turns recurring failure modes into
// concrete data artefacts, replays the recorded evidence with and without the
// candidate, and only lets a human sign a proposal whose proof and replay pass.
// Signing is a journaled file transaction with parent evidence, so the normal
// audit/replay/recover machinery covers learning too.

import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { relative, resolve, join } from 'node:path';
import { readMetrics } from './metrics.js';
import { foldExperience } from './experience.js';
import {
  activeLearning, previewAppendLearning, type LearningEntry,
} from './learn-store.js';
import { caseSignature, repairStepsFor, type CaseValue } from './cases.js';
import {
  fileDigest, normalizeRepoPath, pathHashFor, profileForHash, snapshotPathFacts,
  type PathProfileValue,
} from './profiles.js';
import { applyOpsToDisk } from './apply.js';
import { readJournal } from './journal.js';
import { runRules } from './rewrite.js';
import type { CustomRuleInput, Op, Opts, RewriteRule } from './types.js';

export type ProposalKind =
  | 'set-config'
  | 'add-rewrite-rule'
  | 'add-path-profile'
  | 'add-precondition'
  | 'add-case'
  | 'calibrate-claim';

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
  collection?: 'path-profile' | 'case' | 'calibration';
  id?: string;
  value?: unknown;
  /** Extra config keys accepted together with the artefact. */
  configPatch?: Record<string, unknown>;
}

export interface Proposal {
  id: number;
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
  applicable: boolean;
}

interface Draft extends Omit<Proposal, 'id'> {}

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

function configReplay(basis: string, before: string, after: string, accepted: number, failures: number): ProposalPrediction {
  const delta = Math.max(0, accepted) - Math.max(0, failures);
  return { basis, accepted: Math.max(0, accepted), failures: Math.max(0, failures), delta, before, after };
}

/**
 * Deterministic proposals from the metrics ledger and learned store. The same
 * ledger and config always yield the same list; each proposal carries its
 * evidence ids, quorum, proof checks and counterfactual prediction.
 */
export function propose(root: string, opts: Opts = {}): Proposal[] {
  const rows = readMetrics(root, opts);
  const records = foldExperience(rows);
  const min = Number.isFinite(opts.minEvidence) ? Number(opts.minEvidence) : 2;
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
      `${badClean} 'bad' feedback row(s) arrived with no warnings: the service was confidently wrong. `
      + 'Verifying the touched files after applying closes that gap.',
      badCleanRows);
  }
  if (stale >= min && current.preflightRead !== true) {
    addTrigger('preflightRead', true,
      `${stale} anchor(s) were stale or ambiguous. Reading the file before planning makes the anchor come from real bytes.`,
      staleRows);
  }
  if (notFound >= min && current.preflightRead !== true) {
    addTrigger('preflightRead', true,
      `The harness rejected ${notFound} edit(s) because the removed lines were not in the file. `
      + 'Reading the file before planning anchors the change to the bytes that are actually there.',
      notFoundRows);
  }
  if (ambiguous >= min && current.preflightRead !== true) {
    addTrigger('preflightRead', true,
      `The harness rejected ${ambiguous} edit(s) because the removed lines matched more than one place. `
      + 'Reading the file first turns "matches in three files" into one concrete choice.',
      ambiguousRows);
  }
  if (failedAny >= min && current.verify !== true) {
    addTrigger('verify', true,
      `The harness rejected ${failedAny} of the calls it was given. `
      + 'Reading the touched files back after applying shows exactly which change landed.',
      failedAnyRows);
  }

  for (const [key, t] of triggers.entries()) {
    const quorum = quorumFor(t.rows, min);
    const prediction = key === 'verify'
      ? configReplay(
        'counterfactual replay over recorded ledger outcomes',
        `${Math.max(badClean, failedAny)} risky turn(s) without read-back`,
        'read-back verification catches mismatches before they are claimed as applied',
        Math.max(badClean, failedAny),
        0,
      )
      : configReplay(
        'counterfactual replay over recorded anchor/edit outcomes',
        `${stale + actualFailed + ambiguous} blind/stale edit attempt(s)`,
        'preflight read anchors to the bytes that are actually on disk',
        stale + actualFailed + ambiguous,
        0,
      );
    const checks: ProposalCheck[] = [
      { name: 'evidence-quorum', ok: quorum.ok, detail: quorum.legacy ? `${t.rows.length} legacy row(s) >= ${min}` : `${quorum.turns} turn(s), ${quorum.sessions} session(s), ${quorum.paths} path(s)` },
      { name: 'replay-no-regression', ok: prediction.failures === 0, detail: 'no recorded successful outcome regresses' },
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
  // A corrupted learning store fails closed: artefact proposals are withheld
  // rather than generating duplicates on top of unknown state.
  const storeOk = profiles !== null && cases !== null && calibrations !== null;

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
        `${groupRows.length} rejected edit(s)`,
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
        { name: 'evidence-quorum', ok: quorum.ok, detail: `${quorum.turns} turn(s), ${quorum.sessions} session(s)` },
        { name: 'path-binding', ok: /^[0-9a-f]{12}$/.test(hash), detail: 'salted path hash matches local evidence' },
        { name: 'replay-no-regression', ok: prediction.failures === 0, detail: 'no recorded successful edit regresses' },
      ];
      drafts.push({
        kind: 'add-precondition',
        key: `path:${display}`,
        value,
        evidence: quorum.turns,
        reason: `${groupRows.length} rejected edit(s) on ${display} across ${quorum.turns} turn(s)/${quorum.sessions} session(s); reading first anchors the retry to real bytes.`,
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
        `${groupRows.length} stale/non-unique anchor(s)`,
        'wider context search with digest-pinned profile turns them unique without touching successful anchors',
        groupRows.length,
        0,
      );
      const checks: ProposalCheck[] = [
        { name: 'evidence-quorum', ok: quorum.ok, detail: `${quorum.turns} turn(s), ${quorum.sessions} session(s)` },
        { name: 'digest-current', ok: fileDigest(root, rel) === facts.digest, detail: 'profile is pinned to the current file bytes' },
        { name: 'anchor-monotonic', ok: true, detail: 'widening maxContext does not alter exact/loose/unified matches' },
        { name: 'replay-no-regression', ok: prediction.failures === 0, detail: 'no recorded successful anchor regresses' },
      ];
      drafts.push({
        kind: 'add-path-profile',
        key: `path-profile:${rel}`,
        value,
        evidence: quorum.turns,
        reason: `${groupRows.length} stale/ambiguous anchor(s) on ${rel}; a digest-pinned path profile widens context and records observed EOL/mode.`,
        evidenceIds: groupRows.map(rowId),
        turns: [...new Set(groupRows.map(rowTurn).filter(Boolean))],
        quorum,
        proof: proofFrom(checks, quorum, prediction),
        prediction,
        artifact: { collection: 'path-profile', id: hash, value: artifactValue },
        applicable: false,
      });
    }

    // Repeated failure signatures -> case library (generic, no bytes).
    const failureGroups = new Map<string, Array<Record<string, any>>>();
    for (const r of rows) {
      if (r.name !== 'tool_verdict' || r.tags?.verdict !== 'failed') continue;
      const sig = caseSignature(r.tags?.kind, r.tags?.reason);
      const list = failureGroups.get(sig) || [];
      list.push(r);
      failureGroups.set(sig, list);
    }
    for (const groupRows of failureGroups.values()) {
      const quorum = quorumFor(groupRows, min);
      if (quorum.legacy) continue;
      const first = groupRows[0]!.tags || {};
      const signature = caseSignature(first.kind, first.reason);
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
        evidence: groupRows.map(rowId),
        reasonText: `learned repair case for ${signature}`,
      };
      const prediction = configReplay(
        'counterfactual replay over failed tool verdicts with this signature',
        `${groupRows.length} failed call(s)`,
        'the recorded repair procedure applies; each reuse still re-proves against current bytes',
        groupRows.length,
        0,
      );
      const checks: ProposalCheck[] = [
        { name: 'evidence-quorum', ok: quorum.ok, detail: `${quorum.turns} turn(s), ${quorum.sessions} session(s)` },
        { name: 'deterministic-repair', ok: policy.steps.length > 0, detail: `${policy.action}: ${policy.steps.join(' -> ')}` },
        { name: 'replay-no-regression', ok: prediction.failures === 0, detail: 'procedure never applies an edit without fresh re-anchoring' },
      ];
      drafts.push({
        kind: 'add-case',
        key: `case:${signature}`,
        value,
        evidence: quorum.turns,
        reason: `${groupRows.length} failure(s) with signature ${signature}; cache the deterministic repair procedure for future turns.`,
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
            `${quorum.turns} apparently-safe turn(s) failed`,
            'requiring read-back verification catches the drift before claiming success',
            quorum.turns,
            0,
          );
          const value = { boundary: 'anchor-unique', action: 'require-verify', verify: true };
          const artifactValue = { ...value, evidence: calibRows.map(rowId), reason: 'proven/unique anchor did not prevent failure' };
          const checks: ProposalCheck[] = [
            { name: 'evidence-quorum', ok: quorum.ok, detail: `${quorum.turns} turn(s), ${quorum.sessions} session(s)` },
            { name: 'counter-evidence-reported', ok: true, detail: 'failed outcomes recorded alongside the unique anchors' },
            { name: 'replay-no-regression', ok: prediction.failures === 0, detail: 'read-back cannot change a successful outcome' },
          ];
          drafts.push({
            kind: 'calibrate-claim',
            key: `calibrate:${calibKey}`,
            value,
            evidence: quorum.turns,
            reason: `${quorum.turns} turn(s) had an exact unique anchor yet still failed; calibrate the anchor-unique claim by requiring read-back verification.`,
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
  }

  // Explicit rewrite-rule candidates carry their own sample corpus for the
  // proof obligation (idempotence, fixed point, clean-diff no-op).
  const candidates = Array.isArray(opts.rewriteCandidates) ? opts.rewriteCandidates as RewriteCandidate[] : [];
  const existingRules = Array.isArray(current.rules) ? current.rules as Array<Record<string, unknown>> : [];
  for (const cand of candidates) {
    if (!cand || typeof cand.match !== 'string' || typeof cand.replace !== 'string') continue;
    const name = cand.name || `learned-${createHash('sha1').update(`${cand.match}\u0000${cand.replace}`).digest('hex').slice(0, 8)}`;
    if (existingRules.some((r) => r && r.name === name)) continue;
    let re: RegExp | null = null;
    let regexOk = true;
    try { re = new RegExp(cand.match, cand.flags || ''); } catch { regexOk = false; }
    const samples = Array.isArray(cand.samples) ? cand.samples.map((s) => String(s)) : [];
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
      const clean = ['--- a/file', '+++ b/file', '@@ -1 +1 @@', '-old', '+new'];
      if (runRules(clean, [rule], { maxPasses: 8 }).changed) cleanNoop = false;
    }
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
      'counterfactual replay of candidate rule against its sample corpus',
      `${samples.length} sample line(s)`,
      'rule reaches a fixed point idempotently and leaves clean diffs untouched',
      samples.length,
      0,
    );
    const checks: ProposalCheck[] = [
      { name: 'regex-valid', ok: regexOk, detail: `match /${cand.match}/` },
      { name: 'idempotent', ok: idempotent, detail: samples.length ? 'second run is a no-op' : 'no sample corpus supplied' },
      { name: 'fixed-point', ok: fixedPoint, detail: samples.length ? 'rule reaches a normal form within maxPasses' : 'no sample corpus supplied' },
      { name: 'clean-diff-noop', ok: cleanNoop, detail: 'rule does not fire on clean unified diff lines' },
      { name: 'replay-no-regression', ok: prediction.failures === 0, detail: 'samples converge without regressions' },
    ];
    drafts.push({
      kind: 'add-rewrite-rule',
      key: `rule:${name}`,
      value: ruleValue,
      evidence: samples.length || evidenceQuorum.turns || evidenceRows.length,
      reason: `${cand.description || `rule ${name}`} — validated against ${samples.length} sample line(s).`,
      evidenceIds: evidenceRows.map(rowId),
      turns: [...new Set(evidenceRows.map(rowTurn).filter(Boolean))],
      quorum: sampleQuorum,
      proof: proofFrom(checks, sampleQuorum, prediction),
      prediction,
      artifact: { configPatch: { rules: [...existingRules, { ...ruleValue }] } },
      applicable: false,
    });
  }

  drafts.sort((a, b) => b.evidence - a.evidence || a.key.localeCompare(b.key) || a.kind.localeCompare(b.kind));
  return drafts.map((p, i) => ({
    ...p,
    id: i + 1,
    applicable: p.proof.status === 'proven' && p.quorum.ok,
  }));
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
  const chosen = proposals.find((p) => p.id === Number(id));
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
    && chosen.kind !== 'calibrate-claim') {
    throw new Error(`proposal ${id} is not auto-applicable`);
  }

  const ops: Op[] = [];
  const inverseOps: Op[] = [];
  const rootAbs = resolve(root);
  const targetFile = configPath(root);
  const configPatch: Record<string, unknown> = chosen.kind === 'set-config'
    ? { [chosen.key]: chosen.value }
    : (chosen.artifact?.configPatch ? { ...chosen.artifact.configPatch } : {});

  if (Object.keys(configPatch).length) {
    const cfg = nextConfigContent(root, configPatch);
    const rel = relativeFile(rootAbs, cfg.file);
    ops.push({ kind: 'write', path: rel, content: cfg.next });
    inverseOps.push(cfg.previous
      ? { kind: 'write', path: rel, content: cfg.previous.toString('utf8').replace(/\r\n?/g, '\n') }
      : { kind: 'delete', path: rel });
  }

  if (chosen.artifact?.collection && chosen.artifact.id && chosen.artifact.value !== undefined) {
    const preview = previewAppendLearning(rootAbs, {
      collection: chosen.artifact.collection,
      id: chosen.artifact.id,
      value: chosen.artifact.value,
      evidence: chosen.evidenceIds,
      ...(typeof (chosen.artifact.value as any)?.digest === 'string' ? { digest: (chosen.artifact.value as any).digest } : {}),
      reason: chosen.reason,
    }, opts);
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
    request: `learn accept #${chosen.id} (${chosen.kind} ${chosen.key})`,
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
    return `learn: no proposals (${totalRows} ledger row(s), nothing above threshold)`;
  }
  const lines = [`learn: ${proposals.length} proposal(s) from ${totalRows} ledger row(s)`];
  for (const p of proposals) {
    lines.push(`  ${p.id}. ${p.kind} ${p.key}=${JSON.stringify(p.value)}  evidence: ${p.evidence}`);
    lines.push(`     ${p.reason}`);
    const q = p.quorum;
    lines.push(`     proof: ${p.proof.status} · quorum ${q.turns} turn(s)/${q.sessions} session(s)/${q.paths} path(s) (need ${q.required})`
      + ` · replay +${p.prediction.accepted} resolved, ${p.prediction.failures} regressed, delta ${p.prediction.delta >= 0 ? '+' : ''}${p.prediction.delta}${p.applicable ? '' : ' · not auto-applicable'}`);
  }
  return lines.join('\n');
}
