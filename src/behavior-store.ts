// Persistent behaviorist state and integration helpers.
//
// Conditioning snapshots live in the existing hash-chained learning store as
// collection `behavior` (id `policy`), so `thaum audit` verifies them and newer
// rows supersede older ones. Corrupt storage fails closed: callers get empty
// models plus an explicit error rather than silently unlearning.

import { statSync } from 'node:fs';
import { readMetrics } from './metrics.js';
import {
  appendLearning, foldLearning, learningFile, readLearning, type LearningRow,
} from './learn-store.js';
import {
  ClassicalConditioning, OperantConditioning,
  type ClassicalSnapshot, type OperantSnapshot, type Schedule,
  type AbcRecord, abcRecord, formatBehaviorRational,
} from './behavior.js';
import {
  rat, cmpR, formatRational, type Rational,
} from './posterior.js';
import type { Opts } from './types.js';
import type { LedgerView } from './ledger-view.js';
import { SnapshotCache } from './snapshot-cache.js';

const COLLECTION = 'behavior';
const POLICY_ID = 'policy';
const EVENT_COLLECTION = 'behavior-event';
const CHECKPOINT_INTERVAL = 32;

interface StoredBehaviorEvent {
  version: 1;
  context: string;
  response: string;
  kind: 'reinforcement' | 'punishment' | 'extinction';
  magnitude: string;
  schedule?: Schedule;
  reason?: string;
}

let behaviorEventCounter = 0;
const behaviorPending = new Map<string, { sig: string; pending: number }>();

function magnitudeText(value: Rational | string | number | undefined): string {
  if (value && typeof value === 'object' && 'num' in value && 'den' in value) {
    return `${(value as Rational).num}/${(value as Rational).den}`;
  }
  return value === undefined ? '1/2' : String(value);
}

function storedEventOf(input: BehaviorEventInput): StoredBehaviorEvent {
  const context = String(input.context || 'context').slice(0, 80);
  const response = String(input.response || 'response').slice(0, 80);
  const kind = input.kind === 'punishment' || input.kind === 'extinction' ? input.kind : 'reinforcement';
  return {
    version: 1,
    context,
    response,
    kind,
    magnitude: magnitudeText(input.magnitude),
    ...(input.schedule ? { schedule: input.schedule } : {}),
    ...(input.reason ? { reason: String(input.reason) } : {}),
  };
}

function eventFromStored(value: unknown): BehaviorEventInput | null {
  if (!value || typeof value !== 'object') return null;
  const v = value as Partial<StoredBehaviorEvent>;
  if (typeof v.context !== 'string' || typeof v.response !== 'string') return null;
  const kind = v.kind === 'punishment' || v.kind === 'extinction' ? v.kind : 'reinforcement';
  return {
    context: v.context,
    response: v.response,
    kind,
    ...(v.magnitude !== undefined ? { magnitude: String(v.magnitude) } : {}),
    ...(v.schedule ? { schedule: v.schedule as Schedule } : {}),
    ...(v.reason ? { reason: String(v.reason) } : {}),
  };
}

function storedEventId(): string {
  behaviorEventCounter += 1;
  return `event:${Date.now().toString(36)}-${process.pid.toString(36)}-${behaviorEventCounter.toString(36)}`;
}

export type BehaviorState =
  | {
    kind: 'ready';
    classical: ClassicalConditioning;
    operant: OperantConditioning;
    loaded: boolean;
    ok: true;
    error?: undefined;
    expired?: undefined;
  }
  | {
    kind: 'expired';
    classical: ClassicalConditioning;
    operant: OperantConditioning;
    loaded: boolean;
    ok: false;
    error: string;
    expired: true;
  }
  | {
    kind: 'corrupt';
    classical: ClassicalConditioning;
    operant: OperantConditioning;
    loaded: false;
    ok: false;
    error: string;
    expired?: undefined;
  };

export interface BehaviorSummary {
  ok: boolean;
  loaded: boolean;
  error?: string;
  expired?: boolean;
  events?: number;
  classical: {
    associations: Array<{ cs: string; us: string; strength: string; probability: number; trials: number; extinctLost: string }>;
    habituation: Record<string, { exposures: number; intensity: string; probability: number }>;
  };
  operant: {
    contexts: Record<string, Array<{
      response: string; strength: string; probability: number; responses: number;
      reinforcements: number; punishments: number; extinctions: number; tokens: string;
    }>>;
  };
  strongest?: { context: string; response: string; strength: string; probability: number };
  explanation: string;
}

export function readyBehaviorState(): BehaviorState {
  return emptyBehaviorState(true);
}

export function corruptBehaviorState(error?: string): BehaviorState {
  return emptyBehaviorState(false, error || 'behavior store is unreadable');
}

export function emptyBehaviorState(ok = true, error?: string, expired = false): BehaviorState {
  if (expired) {
    return {
      kind: 'expired',
      classical: new ClassicalConditioning(),
      operant: new OperantConditioning(),
      loaded: false,
      ok: false,
      error: error || 'behavior policy has expired; using unlearned behavior',
      expired: true,
    };
  }
  if (!ok) {
    return {
      kind: 'corrupt',
      classical: new ClassicalConditioning(),
      operant: new OperantConditioning(),
      loaded: false,
      ok: false,
      error: error || 'behavior store is unreadable',
    };
  }
  return {
    kind: 'ready',
    classical: new ClassicalConditioning(),
    operant: new OperantConditioning(),
    loaded: false,
    ok: true,
  };
}

export function expiredBehaviorState(loaded: boolean, error = 'behavior policy has expired; using unlearned behavior'): BehaviorState {
  return {
    kind: 'expired',
    classical: new ClassicalConditioning(),
    operant: new OperantConditioning(),
    loaded,
    ok: false,
    error,
    expired: true,
  };
}

const BEHAVIOR_CACHE_LIMIT = 64;
const BEHAVIOR_CACHE_MAX_BYTES = 8 * 1024 * 1024;
const behaviorCache = new SnapshotCache<Record<string, unknown>>({
  limit: BEHAVIOR_CACHE_LIMIT,
  maxBytes: BEHAVIOR_CACHE_MAX_BYTES,
});

function behaviorFileSig(file: string): string {
  try {
    const st = statSync(file, { bigint: true });
    return `${st.dev}:${st.ino}:${st.size}:${st.mtimeNs}:${st.ctimeNs}`;
  } catch {
    return 'absent';
  }
}

function stateFromBehaviorValue(value: Record<string, unknown>): BehaviorState {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return emptyBehaviorState(false, 'behavior store entry is not an object');
  }
  return {
    kind: 'ready',
    classical: ClassicalConditioning.fromSnapshot(value.classical as ClassicalSnapshot | undefined),
    operant: OperantConditioning.fromSnapshot(value.operant as OperantSnapshot | undefined),
    loaded: true,
    ok: true,
  };
}

function behaviorValueExpired(entry: { at: string; ttlMs?: number }, now: number): boolean {
  return typeof entry.ttlMs === 'number'
    && Number.isFinite(entry.ttlMs)
    && entry.ttlMs >= 0
    && now - Date.parse(entry.at) > entry.ttlMs;
}

/** Load the latest persisted behavior snapshot; corrupt entries fail closed. */
export function loadBehavior(root: string, opts: Opts = {}, now = Date.now()): BehaviorState {
  const view = opts.ledgerView as LedgerView | undefined;
  if (view && view.root === root) {
    if (view.behavior) return view.behavior;
    return emptyBehaviorState(false, view.behaviorError || 'behavior store unavailable');
  }
  try {
    const file = learningFile(root, opts);
    const sigBefore = behaviorFileSig(file);
    behaviorCache.invalidateMismatch(file, sigBefore, 'behavior file changed');
    const cached = behaviorCache.get(file, sigBefore);
    if (cached) {
      if (behaviorValueExpired(cached, now)) {
        return emptyBehaviorState(false, 'behavior policy has expired; using unlearned behavior', true);
      }
      return stateFromBehaviorValue(cached.value);
    }
    const entries = foldLearning(readLearning(root, opts), now);
    const checkpoints = entries.filter((e) => e.collection === COLLECTION && e.id === POLICY_ID);
    const latestAny = checkpoints[checkpoints.length - 1];
    if (latestAny?.status === 'expired') {
      return emptyBehaviorState(false, 'behavior policy has expired; using unlearned behavior', true);
    }
    const activeCheckpoint = [...checkpoints].reverse().find((e) => e.status === 'active');
    const eventEntries = entries
      .filter((e) => e.collection === EVENT_COLLECTION && e.status === 'active' && (!activeCheckpoint || e.seq > activeCheckpoint.seq))
      .sort((a, b) => a.seq - b.seq);
    if (!activeCheckpoint && !eventEntries.length) return emptyBehaviorState();
    let state = emptyBehaviorState();
    if (activeCheckpoint) {
      const value = activeCheckpoint.value as Record<string, unknown> | null;
      if (!value || typeof value !== 'object' || Array.isArray(value)) {
        return emptyBehaviorState(false, 'behavior store entry is not an object');
      }
      state = stateFromBehaviorValue(value as Record<string, unknown>);
    }
    const events: StoredBehaviorEvent[] = [];
    for (const row of eventEntries) {
      const ev = eventFromStored(row.value);
      if (!ev) return emptyBehaviorState(false, 'behavior event entry is not a valid event');
      applyBehaviorInput(state, ev);
      const raw = row.value as StoredBehaviorEvent;
      events.push(raw);
    }
    const snapshotValue = {
      version: 2,
      classical: state.classical.snapshot(),
      operant: state.operant.snapshot(),
      events: events.length,
    } as Record<string, unknown>;
    // Only cache when the learning file did not change during the read.
    if (behaviorFileSig(file) === sigBefore) {
      const rawBytes = JSON.stringify(snapshotValue).length * 2;
      behaviorPending.set(file, { sig: sigBefore, pending: events.length });
      behaviorCache.set(file, {
        sig: sigBefore,
        value: snapshotValue,
        at: String(activeCheckpoint?.at ?? eventEntries[eventEntries.length - 1]?.at ?? new Date(now).toISOString()),
        ...(activeCheckpoint?.ttlMs !== undefined ? { ttlMs: activeCheckpoint.ttlMs } : {}),
        bytes: rawBytes,
      }, 'behavior-load');
    }
    return state.kind === 'ready' ? { ...state, loaded: true } : state;
  } catch (err) {
    return emptyBehaviorState(false, (err as Error).message);
  }
}

function appendBehaviorEvents(
  root: string,
  inputs: readonly BehaviorEventInput[],
  saved: { classical: ClassicalConditioning; operant: OperantConditioning; loaded?: boolean; expired?: boolean },
  opts: Opts,
  meta: { reason?: string; evidence?: readonly string[]; now?: number },
): { ok: boolean; error?: string } {
  try {
    const file = learningFile(root, opts);
    const sigBefore = behaviorFileSig(file);
    const cachedPending = behaviorPending.get(file);
    const at = meta.now !== undefined ? new Date(meta.now).toISOString() : undefined;
    for (const input of inputs) {
      const event = storedEventOf(input);
      appendLearning(root, {
        collection: EVENT_COLLECTION,
        id: storedEventId(),
        value: event,
        evidence: [...new Set((input.evidence || []).map(String))],
        reason: input.reason || `${event.kind} ${event.context}/${event.response}`,
        ...(at ? { at } : {}),
      }, opts);
    }
    let pending: number;
    if (cachedPending && cachedPending.sig === sigBefore) {
      pending = cachedPending.pending + inputs.length;
    } else {
      const entries = foldLearning(readLearning(root, opts), meta.now ?? Date.now());
      const checkpoints = entries.filter((e) => e.collection === COLLECTION && e.id === POLICY_ID);
      const activeCheckpoint = [...checkpoints].reverse().find((e) => e.status === 'active');
      pending = entries.filter((e) => e.collection === EVENT_COLLECTION && e.status === 'active'
        && (!activeCheckpoint || e.seq > activeCheckpoint.seq)).length;
    }
    const needsCheckpoint = saved.expired === true || pending >= CHECKPOINT_INTERVAL;
    if (needsCheckpoint) {
      saved.classical.prune();
      saved.operant.prune();
      appendLearning(root, {
        collection: COLLECTION,
        id: POLICY_ID,
        value: {
          version: 2,
          classical: saved.classical.snapshot(),
          operant: saved.operant.snapshot(),
          events: pending,
          checkpoint: true,
        },
        evidence: [...new Set((meta.evidence || []).map(String))],
        reason: meta.reason || 'behavior checkpoint',
        ...(at ? { at } : {}),
      }, opts);
    }
    behaviorPending.set(file, { sig: behaviorFileSig(file), pending: needsCheckpoint ? 0 : pending });
    return { ok: true };
  } catch (err) {
    return { ok: false, error: (err as Error).message };
  }
}

export function saveBehavior(
  root: string,
  classical: ClassicalConditioning,
  operant: OperantConditioning,
  opts: Opts = {},
  meta: { reason?: string; evidence?: readonly string[]; events?: number; now?: number } = {},
): { ok: boolean; row?: LearningRow; error?: string } {
  try {
    classical.prune();
    operant.prune();
    const value = {
      version: 2,
      classical: classical.snapshot(),
      operant: operant.snapshot(),
      ...(meta.events !== undefined ? { events: meta.events } : {}),
    };
    const row = appendLearning(root, {
      collection: COLLECTION,
      id: POLICY_ID,
      value,
      evidence: [...new Set((meta.evidence || []).map(String))],
      reason: meta.reason || 'behaviorist conditioning update',
      ...(meta.now !== undefined ? { at: new Date(meta.now).toISOString() } : {}),
    }, opts);
    // Do not cache after writing: a concurrent writer may append between our
    // write and the final stat, and caching that merged signature under our own
    // older value would hide the other writer's row on the next load.
    return { ok: true, row };
  } catch (err) {
    return { ok: false, error: (err as Error).message };
  }
}

export interface BehaviorEventInput {
  context: string;
  response: string;
  kind: 'reinforcement' | 'punishment' | 'extinction';
  magnitude?: Rational | string | number;
  schedule?: Schedule;
  evidence?: readonly string[];
  reason?: string;
}

interface AppliedBehaviorEvent {
  delivered?: boolean;
  strength?: Rational;
  explanation?: string;
  classical?: { prediction?: Rational; error?: Rational };
  reason: string;
  evidence: string[];
}

function applyBehaviorInput(state: BehaviorState, rawInput: BehaviorEventInput): AppliedBehaviorEvent {
  const input = rawInput || { context: 'context', response: 'response', kind: 'reinforcement' };
  const context = String(input.context || 'context').slice(0, 80);
  const response = String(input.response || 'response').slice(0, 80);
  const kind = input.kind === 'punishment' || input.kind === 'extinction' ? input.kind : 'reinforcement';
  const model = state.operant;
  const result = input.schedule
    ? model.respond(context, response, input.schedule, input.magnitude ?? rat(1n, 2n))
    : model.consequence(context, response, kind, input.magnitude ?? rat(1n, 2n));
  let cond: { prediction?: Rational; error?: Rational } = {};
  try {
    if (kind === 'reinforcement') {
      const r = state.classical.condition([context], 'success');
      cond = { prediction: r.prediction, error: r.error };
    } else if (kind === 'extinction') {
      const r = state.classical.extinguish([context], 'success');
      cond = { prediction: r.prediction, error: r.error };
    } else {
      const r = state.classical.condition([context], 'failure');
      cond = { prediction: r.prediction, error: r.error };
    }
  } catch { /* classical conditioning is advisory; operant consequence still lands */ }
  return {
    delivered: (result as { delivered?: boolean }).delivered ?? undefined,
    strength: result.strength,
    explanation: result.explanation,
    classical: cond,
    reason: input.reason || `${kind} ${context}/${response}`,
    evidence: [...new Set((input.evidence || []).map(String))],
  };
}

/**
 * Apply one consequence to the persistent operant/classical models. A
 * reinforcement also conditions context→success; punishment conditions
 * context→failure; extinction extinguishes context→success.
 */
export function recordBehaviorEvent(root: string, input: BehaviorEventInput, opts: Opts = {}): {
  ok: boolean; error?: string; expired?: boolean; delivered?: boolean; strength?: Rational; explanation?: string;
  classical?: { prediction?: Rational; error?: Rational };
} {
  const loaded = loadBehavior(root, opts);
  if (!loaded.ok && !loaded.expired) return { ok: false, error: loaded.error || 'behavior store is unreadable' };
  const state = loaded.expired ? emptyBehaviorState() : loaded;
  const applied = applyBehaviorInput(state, input);
  const saved = appendBehaviorEvents(root, [input], {
    classical: state.classical,
    operant: state.operant,
    loaded: loaded.loaded,
    expired: Boolean(loaded.expired),
  }, opts, {
    reason: loaded.expired ? `learning resumed after TTL expiry (${applied.reason})` : applied.reason,
    evidence: applied.evidence,
  });
  if (!saved.ok) return { ok: false, error: saved.error || 'could not persist behavior update' };
  return {
    ok: true,
    ...(loaded.expired ? { expired: true } : {}),
    ...(applied.delivered !== undefined ? { delivered: applied.delivered } : {}),
    strength: applied.strength,
    explanation: applied.explanation,
    classical: applied.classical,
  };
}

/**
 * Apply several consequences in order and persist them as one superseding row.
 * This keeps multi-event callers linear in the number of new rows instead of
 * rewriting the behavior snapshot once per event.
 */
export function recordBehaviorEvents(root: string, inputs: readonly BehaviorEventInput[], opts: Opts = {}): {
  ok: boolean; error?: string; expired?: boolean; events: number;
  results: Array<{ delivered?: boolean; strength?: Rational; explanation?: string; classical?: { prediction?: Rational; error?: Rational } }>;
} {
  const list = Array.isArray(inputs) ? inputs : [];
  if (!list.length) return { ok: true, events: 0, results: [] };
  const loaded = loadBehavior(root, opts);
  if (!loaded.ok && !loaded.expired) return { ok: false, error: loaded.error || 'behavior store is unreadable', events: 0, results: [] };
  const state = loaded.expired ? emptyBehaviorState() : loaded;
  const applied: AppliedBehaviorEvent[] = [];
  for (const input of list) applied.push(applyBehaviorInput(state, input));
  const evidence = [...new Set(applied.flatMap((a) => a.evidence))];
  const reason = loaded.expired
    ? `learning resumed after TTL expiry; batch ${list.length} behavior event${list.length === 1 ? '' : 's'}`
    : list.length === 1
      ? applied[0]!.reason
      : `batch ${list.length} behavior event${list.length === 1 ? '' : 's'}: ${applied.slice(0, 3).map((a) => a.reason).join('; ')}${list.length > 3 ? '; ...' : ''}`;
  const saved = appendBehaviorEvents(root, list, {
    classical: state.classical,
    operant: state.operant,
    loaded: loaded.loaded,
    expired: Boolean(loaded.expired),
  }, opts, {
    reason,
    evidence,
  });
  if (!saved.ok) return { ok: false, error: saved.error || 'could not persist behavior update', events: list.length, results: [] };
  return {
    ok: true,
    ...(loaded.expired ? { expired: true } : {}),
    events: list.length,
    results: applied.map((a) => ({
      ...(a.delivered !== undefined ? { delivered: a.delivered } : {}),
      strength: a.strength,
      explanation: a.explanation,
      classical: a.classical,
    })),
  };
}

function defaultActionForReason(reason: string): string {
  switch (String(reason || '').toLowerCase()) {
    case 'not_found':
    case 'ambiguous':
    case 'missing_file':
    case 'conflict':
      return 'reread';
    case 'permission':
    case 'invalid':
      return 'none';
    default:
      return 'reread';
  }
}

/**
 * Deterministically rebuild conditioning from the metrics ledger (idempotent —
 * replaying the same ledger yields the same exact snapshot). Harness verdicts
 * are the primary reinforcement source; explicit manual feedback is included as
 * social reinforcement.
 */
export function rebuildBehaviorFromMetrics(root: string, opts: Opts = {}, now = Date.now()): {
  ok: boolean; error?: string; events: number; saved?: boolean; summary?: BehaviorSummary;
} {
  let rows: Array<Record<string, any>>;
  try { rows = readMetrics(root, opts); } catch (err) { return { ok: false, error: (err as Error).message, events: 0 }; }
  const classical = new ClassicalConditioning();
  const operant = new OperantConditioning();
  let events = 0;
  const ordered = [...rows].sort((a, b) => Number(a.seq || 0) - Number(b.seq || 0));
  for (const row of ordered) {
    const tags = row?.tags && typeof row.tags === 'object' ? row.tags as Record<string, any> : {};
    if (row?.name === 'tool_verdict') {
      const verdict = String(tags.verdict ?? '');
      if (verdict !== 'ok' && verdict !== 'failed') continue;
      const kind = String(tags.kind ?? 'unknown');
      const reason = String(tags.reason ?? 'unknown');
      const context = `${kind}:${reason}`;
      const response = String(tags.strategy ?? defaultActionForReason(reason));
      if (verdict === 'ok') {
        operant.consequence(context, response, 'reinforcement', '1');
        classical.condition([context], 'success');
      } else {
        operant.consequence(context, response, 'punishment', '1');
        classical.condition([context], 'failure');
      }
      events += 1;
    } else if (row?.name === 'feedback') {
      const ok = String(tags.ok ?? '');
      if (ok !== 'ok' && ok !== 'bad') continue;
      const code = String(tags.code ?? tags.reason ?? 'general');
      const context = `feedback:${code}`;
      if (ok === 'ok') {
        operant.consequence(context, 'manual', 'reinforcement', '1');
        classical.condition([context], 'success');
      } else {
        operant.consequence(context, 'manual', 'punishment', '1');
        classical.condition([context], 'failure');
      }
      events += 1;
    }
  }
  const row = saveBehavior(root, classical, operant, opts, {
    reason: 'rebuilt behaviorist conditioning from metrics ledger',
    events,
    now,
  });
  if (!row.ok) return { ok: false, error: row.error, events };
  return { ok: true, events, saved: true, summary: behaviorSummary(root, opts, now) };
}

export function behaviorSummary(root: string, opts: Opts = {}, now = Date.now()): BehaviorSummary {
  const state = loadBehavior(root, opts, now);
  if (!state.ok && state.expired) {
    return {
      ok: true,
      loaded: false,
      expired: true,
      classical: { associations: [], habituation: {} },
      operant: { contexts: {} },
      explanation: 'behavior policy has expired; using an unlearned baseline until new learning events arrive',
    };
  }
  if (!state.ok) {
    return {
      ok: false, loaded: false, error: state.error || 'behavior store is unreadable',
      classical: { associations: [], habituation: {} }, operant: { contexts: {} },
      explanation: `behavior summary unavailable: ${state.error || 'behavior store is unreadable'}`,
    };
  }
  const cs = state.classical.snapshot();
  const ops = state.operant.snapshot();
  const contexts: BehaviorSummary['operant']['contexts'] = {};
  let strongest: BehaviorSummary['strongest'];
  for (const r of ops.records) {
    const strengthNum = Number.parseFloat(r.strength.split('/')[0] ?? '0');
    const strengthDen = Number.parseFloat(r.strength.split('/')[1] ?? '1');
    const dec = strengthDen ? strengthNum / strengthDen : 0;
    (contexts[r.context] ||= []).push({
      response: r.response,
      strength: r.strength,
      probability: Number(dec.toFixed(6)),
      responses: r.responses,
      reinforcements: r.reinforcements,
      punishments: r.punishments,
      extinctions: r.extinctions,
      tokens: r.tokens,
    });
    if (!strongest || dec > strongest.probability
      || (dec === strongest.probability && `${r.context}/${r.response}` < `${strongest.context}/${strongest.response}`)) {
      strongest = { context: r.context, response: r.response, strength: r.strength, probability: Number(dec.toFixed(6)) };
    }
  }
  const associations = cs.associations.map((a) => {
    const [n, d] = a.strength.split('/').map(Number) as [number, number];
    return { ...a, probability: Number((n / (d || 1)).toFixed(6)) };
  });
  const habituation: BehaviorSummary['classical']['habituation'] = {};
  for (const [k, h] of Object.entries(cs.habituation)) {
    const [n, d] = h.intensity.split('/').map(Number) as [number, number];
    habituation[k] = { exposures: h.exposures, intensity: h.intensity, probability: Number((n / (d || 1)).toFixed(6)) };
  }
  const strongestText = strongest
    ? `strongest response ${strongest.context}/${strongest.response} strength=${strongest.strength}`
    : 'no operant responses recorded';
  return {
    ok: true,
    loaded: state.loaded,
    classical: { associations, habituation },
    operant: { contexts },
    ...(strongest ? { strongest } : {}),
    explanation: `${state.loaded ? 'loaded' : 'empty'} behavior state: ${associations.length} association${associations.length === 1 ? '' : 's'}, ${ops.records.length} operant record${ops.records.length === 1 ? '' : 's'}; ${strongestText}`,
  };
}

export function recommendBehavior(
  root: string,
  input: { context: string; candidates: readonly string[] },
  opts: Opts = {},
): {
  ok: boolean; error?: string; context?: string; source?: 'operant-behaviorist';
  action?: string; strength?: string; reason?: string;
  alternatives?: Array<{ response: string; strength: string; responses: number }>;
  loaded?: boolean;
} {
  const state = loadBehavior(root, opts);
  if (!state.ok) return { ok: false, error: state.error || 'behavior store is unreadable' };
  const choice = state.operant.choose(String(input.context || 'context'), input.candidates || []);
  return {
    ok: true,
    context: String(input.context || 'context'),
    source: 'operant-behaviorist',
    action: choice.action,
    strength: `${choice.strength.num}/${choice.strength.den}`,
    reason: choice.reason,
    alternatives: choice.alternatives,
    loaded: state.loaded,
  };
}

export function behaviorShapingAdvice(
  root: string,
  context: string,
  chain: readonly string[],
  opts: Opts & { threshold?: Rational | string | number } = {},
): { ok: boolean; error?: string; plan?: ReturnType<OperantConditioning['shapingPlan']> } {
  const state = loadBehavior(root, opts);
  if (!state.ok) return { ok: false, error: state.error || 'behavior store is unreadable' };
  return { ok: true, plan: state.operant.shapingPlan(String(context || 'context'), chain, { threshold: opts.threshold }) };
}

/** JSON-safe human summary for CLI/status surfaces. */
export function behaviorText(summary: BehaviorSummary): string {
  const lines = [summary.explanation];
  if (summary.error) lines.push(`error: ${summary.error}`);
  if (summary.strongest) lines.push(`  strongest: ${summary.strongest.context}/${summary.strongest.response} ${summary.strongest.strength}`);
  for (const a of summary.classical.associations.slice(0, 12)) {
    lines.push(`  classical: ${a.cs} → ${a.us} V=${a.strength} trials=${a.trials} lost=${a.extinctLost}`);
  }
  for (const [ctx, list] of Object.entries(summary.operant.contexts).slice(0, 12)) {
    for (const r of list.slice(0, 8)) {
      lines.push(`  operant: ${ctx}/${r.response} strength=${r.strength} responses=${r.responses} R=${r.reinforcements} P=${r.punishments} E=${r.extinctions} tokens=${r.tokens}`);
    }
  }
  return lines.join('\n');
}

export { abcRecord, formatBehaviorRational, cmpR, formatRational };
export type { AbcRecord };

/** Alias kept for CLI/surface naming symmetry. */
export const behaviorShaping = behaviorShapingAdvice;
