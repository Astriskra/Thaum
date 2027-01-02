// In-memory (optionally persisted) memory of the patches this process planned,
// so an `undo` turn can emit the inverse tool calls instead of asking for a
// reverse diff.
//
// An entry is `planned` when the tool calls are emitted and `confirmed` once the
// harness reports a successful mutation. Undo only trusts confirmed entries, so
// it can never revert something that never landed. Persistence is opt-in
// (`SYMBOLIC_HISTORY_FILE` or `historyFile` in thaum.json) so importing the
// library never writes to the working directory.

import { readFileSync, writeFileSync, mkdirSync, openSync, closeSync, fsyncSync, renameSync, unlinkSync, statSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { hashText } from './cache.js';
import { config } from './config.js';
import { record } from './metrics.js';
import type { Op } from './types.js';

export const HISTORY_STATES = ['planned', 'confirmed'] as const;
export type PatchStatus = typeof HISTORY_STATES[number];

/** Explicit transition table for the bounded patch ring. */
export const HISTORY_TRANSITIONS = [
  { from: 'absent', event: 'rememberApplied', to: 'planned' },
  { from: 'planned', event: 'confirmApplied|confirmAllPending|confirmLanded', to: 'confirmed' },
  { from: 'planned', event: 'dropApplied|clearHistory|resetHistory', to: 'absent' },
  { from: 'confirmed', event: 'dropApplied|clearHistory|resetHistory', to: 'absent' },
] as const;

/**
 * What actually landed for a confirmed patch.
 *   'all'     — every operation of the patch arrived (landed is undefined)
 *   'partial' — only the operations listed in `landed` arrived
 *   'unknown' — not confirmed, or a legacy record with no outcome recorded
 */
export type LandingOutcome = 'all' | 'partial' | 'unknown';
export type ApplyResult = 'planned' | 'applied' | 'partial' | 'failed';

export interface PatchRecord {
  key: string;
  ops: Op[];
  status: PatchStatus;
  at: number;
  /** Stable hash of the patch payload (or synthesized ops) for evidence joins. */
  patchHash?: string;
  /** Caller-assigned per-plan identity; distinguishes repeated intent commands. */
  planId?: string;
  /** Hash of the original payload for joining callers that did not pass planId. */
  payloadKey?: string;
  /** Files the patch targets, in first-seen order. */
  files?: string[];
  /** Number of edits (update hunks or whole-file operations) in the patch. */
  editCount?: number;
  /** Outcome/verdict of the patch lifecycle, independent of undo status. */
  result?: ApplyResult;
  verdict?: ApplyResult;
  /** Session identity that planned/observed the patch. */
  sessionId?: string;
  session?: string;
  /** Harness rejection summary for failed/partial outcomes. */
  errors?: string[];
  /**
   * The ops each emitted call carries, keyed by the call's id.
   *
   * The plan is the only place where a call and the change it makes are in the
   * same hand, so the plan records that pairing and the harness's verdict is
   * joined back to it by call id. The text of a call cannot serve as the join
   * key: a repair turn re-anchors the hunk against the real file, so the same
   * change is emitted with the file's own indentation and context, and no text
   * match can recognise it as the change it came from.
   */
  landings?: Array<{ id: string; ops: Op[] }>;
  /** Explicit landing outcome; absent on legacy persisted records. */
  landedOutcome?: LandingOutcome;
  /**
   * The changes that actually landed.
   *
   * `undefined` with landedOutcome 'all' means the whole patch landed. A list
   * means only those changes did — which is the case when a patch of three
   * hunks had one of them rejected by the harness. Undo has to reverse exactly
   * what arrived, so this is what keeps it from reversing a change that never
   * happened.
   *
   * The list holds the changes themselves, not references to positions in
   * `ops`. A repair turn re-plans a narrowed list against the real file, so
   * an index would mean one thing in the turn that planned the patch and
   * another in the turn that repaired it.
   */
  landed?: Op[];
}

/**
 * The one place that answers "what may undo reverse for this record?".
 *
 * Every caller — chat intent, CLI, HTTP, MCP — reads the same rule:
 *   - landedOutcome 'partial' → only the landed subset;
 *   - landedOutcome 'all'     → the whole patch;
 *   - legacy records          → `landed` when present, otherwise the whole patch.
 */
export function undoTargets(record: PatchRecord | null | undefined): { ops: Op[]; outcome: LandingOutcome } {
  if (!record) return { ops: [], outcome: 'unknown' };
  if (record.status !== 'confirmed') return { ops: [], outcome: 'unknown' };
  if (record.result === 'failed' || record.verdict === 'failed') return { ops: [], outcome: 'unknown' };
  if (record.landedOutcome === 'partial') return { ops: record.landed ? record.landed : [], outcome: 'partial' };
  if (record.landedOutcome === 'all') return { ops: record.ops || [], outcome: 'all' };
  if (record.landed) return { ops: record.landed, outcome: 'partial' };
  return { ops: record.ops || [], outcome: 'all' };
}

const MAX = 16;
let loaded = false;
let loadedSig = '';
let entries: PatchRecord[] = [];

function fileSigOf(file: string): string {
  if (!file) return '';
  try {
    const st = statSync(file, { bigint: true });
    return `${st.dev}:${st.ino}:${st.size}:${st.mtimeNs}:${st.ctimeNs}`;
  } catch {
    return 'absent';
  }
}

function sleepSync(ms: number): void {
  try {
    Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
  } catch {
    /* sleeping is best effort */
  }
}

/**
 * The key one patch is stored under.
 *
 * The payload names the patch, so the same payload always finds the same
 * entry — across the plan turn, the repair turn and the turn that confirms
 * what landed.
 */
function entryKey(patchText: unknown, ops: readonly Op[] = [], planId?: unknown): string {
  const text = String(patchText ?? '');
  const plan = typeof planId === 'string' && planId.trim() ? planId.trim() : '';
  if (plan) return hashText(`plan:${plan}`);
  return hashText(text || JSON.stringify(ops));
}

/** A pasted diff is re-used across plan/repair/confirm turns; a command is a new plan each turn. */
function looksLikePatchPayload(text: string): boolean {
  return text.includes('\n')
    || /^(?:diff --git|--- |\+\+\+ |@@|\*\*\* (?:Begin Patch|Update File|Add File|Delete File)|--- a\/|<<<<<<< SEARCH)/m.test(text);
}

function metaPlanId(meta: unknown): string | undefined {
  if (typeof meta === 'string' && meta.trim()) return meta.trim();
  if (meta && typeof meta === 'object') {
    const p = (meta as { planId?: unknown }).planId;
    if (typeof p === 'string' && p.trim()) return p.trim();
  }
  return undefined;
}

function metaSessionId(meta: unknown): string | undefined {
  if (meta && typeof meta === 'object') {
    const s = (meta as { sessionId?: unknown }).sessionId;
    if (typeof s === 'string' && s.trim()) return s;
  }
  return undefined;
}

function findEntryByPayload(patchText: unknown, planId?: string): PatchRecord | undefined {
  const text = String(patchText ?? '');
  if (planId) {
    return entries.find((e) => e.planId === planId)
      || entries.find((e) => e.key === entryKey(text, [], planId));
  }
  const payload = hashText(text);
  if (!looksLikePatchPayload(text)) {
    for (let i = entries.length - 1; i >= 0; i -= 1) {
      const e = entries[i]!;
      if (e.key === payload || e.payloadKey === payload) return e;
    }
    return undefined;
  }
  return entries.find((e) => e.key === payload || e.payloadKey === payload);
}

/**
 * The ops a call carried, or null when the call's plan is not known here.
 *
 * The plan is the only place where a call and the change it makes are in the
 * same hand, so the plan records that pairing and the harness's verdict is
 * joined back to it by call id. The text of a call cannot serve as the join
 * key: a repair turn re-anchors the hunk against the real file, so the same
 * change is emitted with the file's own indentation and context, and no text
 * match can recognise it as the change it came from.
 */
export function landingFor(patchText: unknown, callId: string): Op[] | null {
  load();
  const hit = entries.find((e) => e.key === entryKey(patchText));
  if (!hit || !hit.landings) return null;
  const found = hit.landings.find((l) => l.id === String(callId ?? ''));
  return found ? found.ops : null;
}

function filePath() {
  return config.historyFile ? resolve(config.historyFile) : '';
}

function load() {
  const file = filePath();
  if (!file) {
    loaded = true;
    return;
  }
  const sig = fileSigOf(file);
  if (loaded && sig === loadedSig) return;
  loaded = true;
  loadedSig = sig;
  if (sig === 'absent') {
    entries = [];
    return;
  }
  try {
    const raw = JSON.parse(readFileSync(file, 'utf8'));
    if (Array.isArray(raw.entries)) entries = raw.entries.slice(-MAX);
    else entries = [];
  } catch {
    entries = [];
    try { record('history.load_failed'); } catch { /* metrics are best effort */ }
  }
}

let saveSeq = 0;

function acquireHistoryLock(file: string): string | null {
  const lock = `${file}.lock`;
  mkdirSync(dirname(lock), { recursive: true });
  for (let attempt = 0; attempt < 80; attempt += 1) {
    try {
      const fd = openSync(lock, 'wx', 0o600);
      try { writeFileSync(fd, `${process.pid}\n`); } finally { closeSync(fd); }
      return lock;
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code !== 'EEXIST') return null;
      try {
        const st = statSync(lock);
        if (Date.now() - st.mtimeMs > 10_000) {
          unlinkSync(lock);
          continue;
        }
      } catch { /* lock vanished; retry */ }
      sleepSync(5);
    }
  }
  return null;
}

function save() {
  const file = filePath();
  if (!file) return;
  const lock = acquireHistoryLock(file);
  const tmp = `${file}.${process.pid}.${(++saveSeq).toString(36)}.tmp`;
  try {
    mkdirSync(dirname(file), { recursive: true });
    const fd = openSync(tmp, 'w', 0o600);
    try {
      writeFileSync(fd, JSON.stringify({ version: 1, entries }, null, 2));
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
    renameSync(tmp, file);
    loadedSig = fileSigOf(file);
    try {
      const dirFd = openSync(dirname(file), 'r');
      try { fsyncSync(dirFd); } finally { closeSync(dirFd); }
    } catch { /* directory fsync is best effort on some platforms */ }
  } catch {
    try { unlinkSync(tmp); } catch { /* best effort */ }
    // History is best-effort; never fail a request because it could not persist.
  } finally {
    if (lock) { try { unlinkSync(lock); } catch { /* already gone */ } }
  }
}

function filesOfOps(ops: readonly Op[]): string[] {
  const files: string[] = [];
  const add = (value: unknown): void => {
    const p = String(value ?? '').replace(/\\/g, '/').replace(/^\.\//, '');
    if (p && !files.includes(p)) files.push(p);
  };
  for (const op of ops || []) {
    if (op.kind === 'move') { add(op.from); add(op.to); continue; }
    add(op.path);
  }
  return files;
}

function editCountOf(ops: readonly Op[]): number {
  let n = 0;
  for (const op of ops || []) {
    if (op.kind === 'update') n += Math.max(1, (op.hunks || []).length);
    else n += 1;
  }
  return n;
}

function errorLines(failed: ReadonlyArray<{ id?: string; path?: string | null; reason?: string; content?: string }>): string[] {
  return failed.map((f) => {
    const where = f.path || f.id || 'call';
    const said = String(f.content || f.reason || 'rejected').replace(/\s+/g, ' ').trim();
    return `${where}: ${said.slice(0, 300)}`;
  });
}

function stampMeta(
  hit: PatchRecord,
  opts: { sessionId?: string; ops?: readonly Op[]; planId?: string } = {},
): void {
  hit.patchHash = hit.patchHash || hit.key;
  if (opts.planId && !hit.planId) hit.planId = opts.planId;
  if (opts.ops?.length) {
    if (!hit.files?.length) hit.files = filesOfOps(opts.ops);
    if (hit.editCount == null) hit.editCount = editCountOf(opts.ops);
  } else {
    if (!hit.files?.length) hit.files = filesOfOps(hit.ops || []);
    if (hit.editCount == null) hit.editCount = editCountOf(hit.ops || []);
  }
  if (!hit.result) hit.result = 'planned';
  if (!hit.verdict) hit.verdict = hit.result;
  if (opts.sessionId) {
    hit.sessionId = opts.sessionId;
    hit.session = opts.sessionId;
  }
}

export function rememberApplied(
  patchText: unknown,
  ops: Op[],
  meta: { sessionId?: string; planId?: string } | string = {},
): void {
  load();
  if (!ops || !ops.length) return;
  const planId = metaPlanId(meta);
  const sessionId = metaSessionId(meta);
  const text = String(patchText ?? '');
  const payloadKey = hashText(text || JSON.stringify(ops));
  let key = entryKey(patchText, ops, planId);
  let existing = entries.find((e) => e.key === key || (planId ? e.planId === planId : false));
  if (!planId && existing && !looksLikePatchPayload(text)
    && (existing.status === 'confirmed' || (existing.landings?.length ?? 0) > 0 || existing.result === 'applied' || existing.result === 'partial')) {
    // A repeated single-line command is a new plan, not the already-landed one.
    let n = entries.length + 1;
    let fresh = hashText(`${payloadKey}:${n}`);
    while (entries.some((e) => e.key === fresh)) { n += 1; fresh = hashText(`${payloadKey}:${n}`); }
    key = fresh;
    existing = undefined;
  }
  if (existing) {
    stampMeta(existing, { sessionId, ops, ...(planId ? { planId } : {}) });
    if (!existing.payloadKey) existing.payloadKey = payloadKey;
    save();
    return;
  }
  const entry: PatchRecord = {
    key, ops, status: 'planned', at: Date.now(),
    patchHash: key, payloadKey, files: filesOfOps(ops), editCount: editCountOf(ops),
    result: 'planned', verdict: 'planned',
    ...(planId ? { planId } : {}),
    ...(sessionId ? { sessionId, session: sessionId } : {}),
  };
  entries.push(entry);
  while (entries.length > MAX) entries.shift();
  save();
}

/**
 * Record the ops each emitted call carries.
 *
 * The plan is the only place where a call and the change it makes are in the
 * same hand, so the plan records that pairing and the harness's verdict is
 * joined back to it by call id.
 */
export function recordLandings(
  patchText: unknown,
  landings: ReadonlyArray<{ id: string; ops: Op[] }>,
  meta: { planId?: string } | string = {},
): void {
  load();
  if (!landings || !landings.length) return;
  const planId = metaPlanId(meta);
  const key = entryKey(patchText, [], planId);
  let hit = findEntryByPayload(patchText, planId);
  if (!hit) {
    for (const l of landings) {
      const owner = entries.find((e) => e.landings?.some((t) => t.id === l.id));
      if (owner) { hit = owner; break; }
    }
  }
  if (!hit) {
    const allOps = landings.flatMap((l) => l.ops);
    if (!allOps.length) return;
    const text = String(patchText ?? '');
    hit = {
      key, ops: allOps, status: 'planned', at: Date.now(),
      patchHash: key, payloadKey: hashText(text || JSON.stringify(allOps)),
      files: filesOfOps(allOps), editCount: editCountOf(allOps),
      result: 'planned', verdict: 'planned',
      ...(planId ? { planId } : {}),
    };
    entries.push(hit);
    while (entries.length > MAX) entries.shift();
  }
  const table = hit.landings || [];
  for (const l of landings) {
    const at = table.findIndex((t) => t.id === l.id);
    if (at >= 0) table[at] = { id: l.id, ops: l.ops.map((o) => o) };
    else table.push({ id: l.id, ops: l.ops.map((o) => o) });
  }
  hit.landings = table;
  save();
}

/** Find the ops a call id carried, across history entries. */
export function landingForCall(callId: string): Op[] | null {
  load();
  const id = String(callId ?? '');
  for (let i = entries.length - 1; i >= 0; i -= 1) {
    const found = entries[i]!.landings?.find((l) => l.id === id);
    if (found) return found.ops;
  }
  return null;
}

/** Find the history record that owns a call id. */
export function recordForCall(callId: string): PatchRecord | null {
  load();
  const id = String(callId ?? '');
  for (let i = entries.length - 1; i >= 0; i -= 1) {
    if (entries[i]!.landings?.some((l) => l.id === id)) return entries[i]!;
  }
  return null;
}

/**
 * Mark planned patches confirmed after a successful mutating tool result.
 *
 * `paths` narrows the confirmation to entries that touch one of those files. A
 * blanket confirm is how an unrelated planned patch got silently treated as
 * landed and became an undo target, so callers with per-path results pass them.
 */
export function confirmAllPending(paths: Iterable<string> | null = null): void {
  load();
  const normPath = (value: unknown): string => String(value ?? '').replace(/\\/g, '/').replace(/^\.\//, '');
  const wanted: Set<string> | null = paths ? new Set([...paths].filter(Boolean).map(normPath)) : null;
  if (wanted && !wanted.size) return;
  const touches = (entry: PatchRecord): boolean => {
    if (!wanted) return true;
    for (const op of entry.ops || []) {
      if (op.kind === 'move') {
        if (wanted.has(normPath(op.from)) || wanted.has(normPath(op.to))) return true;
        continue;
      }
      if (op.path != null && wanted.has(normPath(op.path))) return true;
    }
    return false;
  };
  let changed = false;
  for (const e of entries) {
    if (e.status === 'confirmed' || !touches(e)) continue;
    // A failed patch never landed. Confirming it would make undo reverse
    // bytes that were never written.
    if (e.result === 'failed' || e.verdict === 'failed') continue;
    if (e.landedOutcome === 'partial' || e.landed) {
      e.status = 'confirmed';
    } else if (!e.result || e.result === 'planned' || e.result === 'applied' || e.landedOutcome === 'all') {
      e.status = 'confirmed';
      e.landedOutcome = e.landedOutcome ?? 'all';
      e.result = !e.result || e.result === 'planned' ? 'applied' : e.result;
      e.verdict = !e.verdict || e.verdict === 'planned' ? 'applied' : e.verdict;
    } else {
      continue;
    }
    changed = true;
  }
  if (changed) save();
}

export function confirmApplied(
  patchText: unknown,
  meta: { sessionId?: string; planId?: string } | string = {},
): PatchRecord | null {
  load();
  const planId = metaPlanId(meta);
  const hit = findEntryByPayload(patchText, planId);
  if (hit) {
    if (hit.result === 'failed' || hit.verdict === 'failed') {
      stampMeta(hit, { sessionId: metaSessionId(meta), ...(planId ? { planId } : {}) });
      save();
      return hit;
    }
    // A partial landing stays partial; repeated success notifications must not
    // widen undo to hunks that never landed.
    if (hit.landedOutcome === 'partial' || (Array.isArray(hit.landed) && hit.landed.length > 0)) {
      if (hit.status !== 'confirmed') hit.status = 'confirmed';
      stampMeta(hit, { sessionId: metaSessionId(meta), ...(planId ? { planId } : {}) });
      save();
      return hit;
    }
    hit.status = 'confirmed';
    hit.result = 'applied';
    hit.verdict = 'applied';
    hit.landedOutcome = 'all';
    hit.landed = undefined;
    delete hit.errors;
    stampMeta(hit, { sessionId: metaSessionId(meta), ...(planId ? { planId } : {}) });
    save();
  }
  return hit || null;
}

/**
 * Confirm the changes of a patch that the harness said landed.
 *
 * `landed` holds the changes that arrived; `null` means the whole patch
 * arrived. The point of the list is that a patch of three hunks whose second
 * one was rejected is not "not confirmed" — it is confirmed for the two that
 * landed, and undo reverses those two.
 */
export function confirmLanded(
  patchText: unknown,
  landed: readonly Op[] | null,
  meta: { sessionId?: string; planId?: string } | string = {},
): PatchRecord | null {
  load();
  const planId = metaPlanId(meta);
  const hit = findEntryByPayload(patchText, planId);
  if (!hit) return null;
  hit.status = 'confirmed';
  hit.landedOutcome = landed ? 'partial' : 'all';
  hit.landed = landed ? landed.map((o) => o) : undefined;
  hit.result = landed ? 'partial' : 'applied';
  hit.verdict = hit.result;
  stampMeta(hit, { sessionId: metaSessionId(meta), ...(planId ? { planId } : {}) });
  save();
  return hit;
}

export interface OutcomeCallFailure {
  id?: string;
  path?: string | null;
  reason?: string;
  content?: string;
}

export interface ApplyOutcomeInput {
  patchText?: unknown;
  okCalls?: readonly string[];
  failedCalls?: readonly OutcomeCallFailure[];
  sessionId?: string;
  planId?: string;
}

/**
 * Record the real outcome of a tool-result turn in the same history store the
 * status/greeting path reads.
 *
 * The old path joined only on the current payload hash. If the harness rewrote
 * or truncated the pasted diff between the plan turn and the confirmation turn
 * that lookup missed and the patch stayed "planned" forever. Joining by call id
 * first (and falling back to the payload hash) keeps the record attached to the
 * patch that actually landed. Failed and partial outcomes are recorded too so
 * they never vanish.
 */
export function recordApplyOutcome(input: ApplyOutcomeInput = {}): PatchRecord | null {
  load();
  const ok = [...(input.okCalls || [])];
  const failed = [...(input.failedCalls || [])];
  const callIds = [...ok, ...failed.map((f) => f.id).filter((id): id is string => !!id)];
  // Call IDs are unique per emitted call; they are the strongest join key.
  let hit: PatchRecord | undefined;
  for (const id of callIds) {
    const found = recordForCall(id);
    if (found) { hit = found; break; }
  }
  if (!hit && input.planId) hit = entries.find((e) => e.planId === input.planId);
  if (!hit && input.patchText) hit = findEntryByPayload(input.patchText);
  if (!hit) {
    if (!failed.length) return null;
    const files = [...new Set(failed
      .map((f) => f.path)
      .filter((p): p is string => !!p)
      .map((p) => p.replace(/\\/g, '/').replace(/^\.\//, '')))];
    const key = entryKey(input.patchText || files.join(',') || `failed:${failed.map((f) => f.reason || f.id || '').join('|')}`);
    hit = {
      key, ops: [], status: 'planned', at: Date.now(),
      patchHash: key, files, editCount: failed.length,
      result: 'failed', verdict: 'failed',
      errors: errorLines(failed),
      ...(input.sessionId ? { sessionId: input.sessionId, session: input.sessionId } : {}),
    };
    entries.push(hit);
    while (entries.length > MAX) entries.shift();
    save();
    return hit;
  }

  const table = hit.landings || [];
  const hasTable = table.length > 0;
  const okBelong = hasTable ? ok.filter((id) => table.some((l) => l.id === id)) : ok;
  const failedBelong = hasTable
    ? failed.filter((f) => !f.id || table.some((l) => l.id === f.id))
    : failed;
  const landed: Op[] = [];
  let allKnown = true;
  for (const id of okBelong) {
    const found = table.find((l) => l.id === id);
    if (found) landed.push(...found.ops.map((o) => o));
    else if (hasTable) allKnown = false;
  }
  stampMeta(hit, { sessionId: input.sessionId });
  hit.patchHash = hit.patchHash || hit.key;

  const hasFailure = failedBelong.length > 0;
  if (okBelong.length > 0) {
    hit.status = 'confirmed';
    const allLanded = !hasFailure && allKnown
      && (!hasTable || (table.length > 0 && table.every((l) => okBelong.includes(l.id))));
    if (allLanded) {
      hit.result = 'applied';
      hit.verdict = 'applied';
      hit.landedOutcome = 'all';
      hit.landed = undefined;
      delete hit.errors;
    } else {
      hit.result = 'partial';
      hit.verdict = 'partial';
      hit.landedOutcome = 'partial';
      hit.landed = landed;
      if (hasFailure) hit.errors = errorLines(failedBelong);
    }
  } else if (hasFailure) {
    // Nothing landed from this patch; keep it out of undo (status planned) but
    // preserve the failed outcome and its evidence for status/learning.
    if ((hit.status as string) === 'confirmed') {
      hit.status = 'planned';
      hit.landed = undefined;
      hit.landedOutcome = undefined;
    }
    hit.result = 'failed';
    hit.verdict = 'failed';
    hit.errors = errorLines(failedBelong);
  } else if (ok.length > 0 && !hasTable) {
    // Legacy record with no landing table: an acknowledged call means applied.
    hit.status = 'confirmed';
    hit.result = 'applied';
    hit.verdict = 'applied';
    hit.landedOutcome = 'all';
    hit.landed = undefined;
    delete hit.errors;
  } else if (ok.length > 0 && hasTable) {
    // The record has a landing table but none of the acknowledged calls belong
    // to it; fail closed instead of promoting an unrelated plan.
    hit.errors = [...(hit.errors || []), 'acknowledged call does not belong to this plan'];
  }
  save();
  return hit;
}

export function recallApplied(patchText: unknown): PatchRecord | null {
  load();
  return findEntryByPayload(patchText) || null;
}

/** Most recent planned patch, confirmed or not. */
export function lastApplied(): PatchRecord | null {
  load();
  return entries.length ? entries[entries.length - 1] : null;
}

/** Most recent patch the harness confirmed, which is the only safe undo target. */
export function lastConfirmed(): PatchRecord | null {
  load();
  for (let i = entries.length - 1; i >= 0; i -= 1) {
    if (entries[i].status === 'confirmed') return entries[i];
  }
  return null;
}

/**
 * The most recent `n` confirmed patches, newest first. `undo the last 3 edits`
 * reverses these in order; each carries its own ops and hash.
 */
export function recentConfirmed(n = 1): PatchRecord[] {
  load();
  const want = Math.max(1, Math.min(50, Number(n) || 1));
  const out: PatchRecord[] = [];
  for (let i = entries.length - 1; i >= 0 && out.length < want; i -= 1) {
    if (entries[i].status === 'confirmed') out.push(entries[i]);
  }
  return out;
}

export function dropApplied(patchText: unknown): void {
  load();
  const hit = findEntryByPayload(patchText);
  if (!hit) return;
  const i = entries.indexOf(hit);
  if (i >= 0) { entries.splice(i, 1); save(); }
}

export function clearHistory(): void {
  entries = [];
  loaded = true;
  save();
}

export function historySize(): number {
  load();
  return entries.length;
}

/** Read-only summary of the patch ring for the diagnostic state API/UI. */
export interface PatchSnapshot {
  key: string;
  status: PatchStatus;
  at: number;
  landedOutcome: LandingOutcome;
  ops: number;
  landings: number;
  paths: string[];
  patchHash: string;
  files: string[];
  editCount: number;
  result: ApplyResult;
  verdict: ApplyResult;
  sessionId: string | null;
  errors: string[];
}

export function historySnapshot(limit = MAX): PatchSnapshot[] {
  load();
  const shown = entries.slice(-Math.max(1, limit));
  return shown.map((entry) => {
    const paths: string[] = [];
    for (const op of entry.ops || []) {
      if (op.kind === 'move') {
        if (op.from && !paths.includes(op.from)) paths.push(op.from);
        if (op.to && !paths.includes(op.to)) paths.push(op.to);
        continue;
      }
      if (op.path && !paths.includes(op.path)) paths.push(op.path);
    }
    const files = entry.files?.length ? entry.files : filesOfOps(entry.ops || []);
    const result: ApplyResult = entry.result
      ?? (entry.status === 'confirmed' ? (entry.landedOutcome === 'partial' || entry.landed ? 'partial' : 'applied') : 'planned');
    return {
      key: String(entry.key).slice(0, 12),
      status: entry.status,
      at: entry.at,
      landedOutcome: entry.landedOutcome ?? (entry.landed ? 'partial' : entry.status === 'confirmed' ? 'all' : 'unknown'),
      ops: (entry.ops || []).length,
      landings: (entry.landings || []).length,
      paths,
      patchHash: entry.patchHash || entry.key,
      files,
      editCount: entry.editCount ?? editCountOf(entry.ops || []),
      result,
      verdict: entry.verdict || result,
      sessionId: entry.sessionId || entry.session || null,
      errors: [...(entry.errors || [])],
    };
  });
}

/** Test hook: forget the in-memory ring without touching the file. */
export function resetHistory() {
  entries = [];
  loaded = false;
}
