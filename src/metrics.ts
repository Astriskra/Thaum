// Deterministic, local-only usage evidence.
//
// Every response already contains a verdict about the paste (which anchoring
// tier fired, whether it was stale, which dialect and language spoke, which
// normalization rules ran). This module keeps those verdicts as counts and
// quantized tags so the service can notice how it is used without profiling
// anyone:
//
//   * tags are a fixed vocabulary; unknown keys are dropped;
//   * values are short lowercase tokens, never paths or file contents;
//   * durations/tokens go into fixed histograms, not raw values;
//   * the ring buffer is flushed to `.thaum/metrics.jsonl` as a hash chain
//     (same scheme as the apply journal), so `thaum audit` verifies both;
//   * nothing leaves the machine.

import { createHash, randomBytes } from 'node:crypto';
import {
  appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, statSync, writeFileSync,
} from 'node:fs';
import { join, resolve } from 'node:path';
import type { Decision, Opts } from './types.js';
import type { LedgerView } from './ledger-view.js';
import { languageInfoForPath } from './lang-profile.js';

const BUCKETS = [1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000, 60000];
const MAX_PENDING = 200;
const RING_MAX = 2000;

// Fixed tag vocabulary. Anything else is dropped, so a caller cannot smuggle a
// path or a line of source into the ledger.
const TAG_KEYS = new Set([
  'tier', 'outcome', 'format', 'strategy', 'intent', 'dialect', 'lang',
  'cached', 'warnings', 'ok', 'action', 'code', 'le',
  'verdict', 'reason', 'kind',
  'turn', 'state', 'session', 'pathHash', 'artifact', 'rule', 'profile', 'case',
  'fact', 'proof', 'replay', 'quorum',
  'size', 'candidates', 'shape', 'transition', 'txn', 'call', 'harness', 'budget',
  'method', 'ratio', 'margin', 'scope', 'probe', 'drift',
  'candidate', 'correct', 'policy',
]);

const SAFE = /^[a-z0-9_:.+-]{1,40}$/;

/**
 * Fixed audit counter vocabulary for the evidence path. Names are constants so
 * callers cannot smuggle paths or prose into the ledger; tags stay in TAG_KEYS.
 */
export const FIXED_AUDIT_COUNTERS = [
  'journal.head_recovered',
  'journal.head_reconciled',
  'journal.head_reconciled_after_append',
  'journal.head_reconciled_after_rotate',
  'journal.torn_tail_dropped',
  'history.load_failed',
  'drift.explained',
  'drift.ratio',
  'scope.resolved',
  'scope.unresolved',
  'scope.heuristic',
  'probe.auto_bound',
  'probe.asked',
  'learn.min_clamped',
] as const;
export type FixedAuditCounter = typeof FIXED_AUDIT_COUNTERS[number];

/** One recorded event, as it sits in the pending buffer and the recent ring. */
interface MetricRow {
  seq: number;
  at: string;
  name: string;
  tags: Record<string, string>;
}

interface CounterCell {
  name: string;
  tags: Record<string, string>;
  count: number;
}

interface HistogramCell {
  name: string;
  tags: Record<string, string>;
  buckets: Record<string, number>;
  count: number;
  sum: number;
}

let seq = 0;
let pending: MetricRow[] = [];
let droppedPending = 0;
const counters = new Map<string, CounterCell>();
const histograms = new Map<string, HistogramCell>();
let ring: MetricRow[] = [];
let ringHead = 0;
const MAX_COUNTED = 8192;

function pushRing(row: MetricRow): void {
  if (ring.length < RING_MAX) { ring.push(row); return; }
  ring[ringHead] = row;
  ringHead = (ringHead + 1) % RING_MAX;
}

function recentRing(n: number): MetricRow[] {
  if (ring.length < RING_MAX) return ring.slice(-n);
  const ordered: MetricRow[] = [];
  for (let i = 0; i < ring.length; i += 1) ordered.push(ring[(ringHead + i) % RING_MAX]);
  return ordered.slice(-n);
}

/**
 * The calls whose verdict has already been counted.
 *
 * A rejected edit stays in the conversation, so every later turn would see it
 * again and count it again. The ledger must count an event once, not once per
 * turn that mentions it, so the ids are remembered for the life of the
 * process. The ids are random per call, so this cannot collide.
 */
const countedCalls = new Set<string>();
const countedOutcomes = new Set<string>();

function safePathHash(root: string | null, value: unknown): string | null {
  if (!root) return null;
  const raw = String(value ?? '').replace(/\\/g, '/').replace(/^\.\//, '').trim().normalize('NFC');
  if (!raw || raw.includes('\0')) return null;
  try { return hashTag(root, raw); } catch { return null; }
}

function sizeBucket(root: string | null, value: unknown): string | undefined {
  if (!root) return undefined;
  const raw = String(value ?? '').replace(/\\/g, '/').replace(/^\.\//, '').trim();
  if (!raw || raw.includes('\0')) return undefined;
  try {
    const n = statSync(resolve(root, raw)).size;
    return n < 4096 ? 'tiny' : n < 65536 ? 'small' : n < 1048576 ? 'medium' : 'large';
  } catch {
    return undefined;
  }
}

function candidateBucket(value: unknown): string | undefined {
  if (value == null || value === '') return undefined;
  const n = Number(value);
  if (!Number.isFinite(n) || n < 0) return undefined;
  const v = Math.floor(n);
  return v === 0 ? '0' : v === 1 ? '1' : v <= 3 ? '2_3' : v <= 10 ? '4_10' : '11plus';
}

function apiImpactTags(meta: any, joinTags: Record<string, string>): Record<string, string> | null {
  const outcome = meta?.apiImpactOutcome && typeof meta.apiImpactOutcome === 'object'
    ? meta.apiImpactOutcome as Record<string, any> : null;
  const signal = meta?.apiImpactSignal && typeof meta.apiImpactSignal === 'object'
    ? meta.apiImpactSignal as Record<string, any> : null;
  const impact = meta?.apiImpact && typeof meta.apiImpact === 'object'
    ? meta.apiImpact as Record<string, any> : null;
  if (!outcome && !signal && !impact) return null;
  const changes = impact && Array.isArray(impact.changes) ? impact.changes as Array<Record<string, any>> : [];
  const kinds = [...new Set(changes.map((c) => String(c?.kind ?? '').toLowerCase()).filter(Boolean))];
  const kindRaw = String(
    outcome?.kind ?? signal?.kind ?? (kinds.length === 1 ? kinds[0] : kinds.length > 1 ? 'mixed' : 'none'),
  ).toLowerCase().replace(/[^a-z0-9_-]+/g, '_').slice(0, 32) || 'other';
  const shapeRaw = String(
    outcome?.shape ?? signal?.shape ?? (changes.some((c) => c?.breaking === true) ? 'breaking' : 'compatible'),
  );
  const shape = shapeRaw === 'breaking' ? 'breaking' : 'compatible';
  const candidateRaw = outcome?.candidates ?? signal?.candidates ?? impact?.callSiteCount ?? 0;
  const candidates = typeof candidateRaw === 'string' && /^(0|1|2_3|4_10|11plus)$/.test(candidateRaw)
    ? candidateRaw
    : (candidateBucket(candidateRaw) ?? '0');
  const verdictRaw = String(
    outcome?.verdict ?? signal?.verdict ?? (String(meta?.format ?? '') === 'api-sync' ? 'asked' : 'warned'),
  );
  const verdict = ['asked', 'applied', 'dismissed', 'warned', 'propagated', 'empty'].includes(verdictRaw)
    ? verdictRaw : 'warned';
  return { kind: kindRaw, shape, candidates, verdict, ...joinTags };
}

function transitionOf(tier: unknown): string {
  switch (String(tier ?? '').toLowerCase()) {
    case 'exact': return 'exact';
    case 'merge3': return 'stale_repaired';
    case 'collapsed':
    case 'unified':
    case 'fuzzy': return 'exact_reanchored';
    case 'stale': return 'stale';
    case 'truncated': return 'truncated';
    case 'append': return 'append';
    default: return 'other';
  }
}

/** Normalize a reason code to the fixed, short lowercase vocabulary. */
export function reasonCode(value: unknown): string | undefined {
  const token = String(value ?? '').trim().toLowerCase().replace(/[^a-z0-9_-]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 24);
  return token || undefined;
}

/** Normalize an attribution id (txn/call) without ever storing raw free text. */
function attributionId(root: string | null, value: unknown): string | undefined {
  const raw = String(value ?? '').trim();
  if (!raw) return undefined;
  if (/^[A-Za-z0-9_:.+-]{1,40}$/.test(raw)) return raw.toLowerCase();
  return root ? hashTag(root, raw) : createHash('sha1').update(raw).digest('hex').slice(0, 12);
}

function langOf(path: unknown, opts: Opts = {}): string | undefined {
  if (!path) return undefined;
  const info = languageInfoForPath(path, opts);
  return info?.id && SAFE.test(info.id) ? info.id : undefined;
}

function canonical(tags: Record<string, unknown>): string {
  return Object.keys(tags || {}).sort().map((k) => `${k}=${tags[k]}`).join(',');
}

function sanitizeTags(tags: Record<string, unknown>): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(tags || {})) {
    if (!TAG_KEYS.has(k) || v == null) continue;
    const s = typeof v === 'boolean' ? (v ? '1' : '0') : String(v);
    if (SAFE.test(s)) out[k] = s;
  }
  return out;
}

function pushRow(name: string, tags: Record<string, string>): void {
  const row: MetricRow = { seq: seq++, at: new Date().toISOString(), name, tags };
  pending.push(row);
  if (pending.length > MAX_PENDING) {
    pending.shift();
    droppedPending += 1;
  }
  pushRing(row);
}

/**
 * Explicit state of the pending ledger buffer. `dropped` is the number of rows
 * evicted before a flush could persist them; once non-zero, shouldFlush() is
 * true and the next flush records the batch (the honest count of what survived).
 */
export interface LedgerState {
  pending: number;
  dropped: number;
  ring: number;
  counted: number;
}

export function ledgerState(): LedgerState {
  return {
    pending: pending.length,
    dropped: droppedPending,
    ring: ring.length,
    counted: countedCalls.size,
  };
}

/** True when the buffer is full or overflowed and should be flushed. */
export function shouldFlush(): boolean {
  return pending.length >= MAX_PENDING || droppedPending > 0;
}

/** Take every pending row for a flush, resetting the overflow counter. */
export function takePending(): MetricRow[] {
  const rows = pending;
  pending = [];
  droppedPending = 0;
  return rows;
}

/** Count one event. Tags are quantized against the fixed vocabulary. */
export function record(name: string, tags: Record<string, unknown> = {}): void {
  const t = sanitizeTags(tags);
  const key = `${name}|${canonical(t)}`;
  const hit = counters.get(key);
  if (hit) hit.count += 1;
  else counters.set(key, { name, tags: t, count: 1 });
  pushRow(name, t);
}

/** Observe a numeric value in a fixed histogram (milliseconds, tokens, counts). */
export function observe(name: string, value: number, tags: Record<string, unknown> = {}): void {
  if (!Number.isFinite(value)) return;
  const t = sanitizeTags(tags);
  const key = `${name}|${canonical(t)}`;
  let h = histograms.get(key);
  if (!h) {
    h = { name, tags: t, buckets: {}, count: 0, sum: 0 };
    for (const b of BUCKETS) h.buckets[b] = 0;
    h.buckets.inf = 0;
    histograms.set(key, h);
  }
  h.count += 1;
  h.sum += value;
  const bucket = BUCKETS.find((b) => value <= b) ?? 'inf';
  h.buckets[bucket] += 1;
  pushRow(name, { ...t, le: String(bucket) });
}

/** Snapshot of the in-memory counters, histograms and recent rows. */
export function snapshot() {
  return {
    counters: [...counters.values()].map((c) => ({ ...c })),
    histograms: [...histograms.values()].map((h) => ({ ...h, buckets: { ...h.buckets } })),
    recent: recentRing(50),
    pending: pending.length,
    dropped: droppedPending,
    seq,
  };
}

const metricName = (name: unknown): string => `thaum_${String(name).replace(/[^a-z0-9_]/gi, '_')}`;

function labels(tags: Record<string, unknown>): string {
  const entries = Object.entries(tags || {});
  if (!entries.length) return '';
  return `{${entries.map(([k, v]) => `${k}="${String(v).replace(/["\\]/g, '_')}"`).join(',')}}`;
}

/** Prometheus text exposition for the in-memory snapshot. */
export function prometheus(snap = snapshot()): string {
  const lines: string[] = [];
  const seen = new Set<string>();
  for (const c of snap.counters) {
    const name = `${metricName(c.name)}_total`;
    if (!seen.has(name)) {
      lines.push(`# TYPE ${name} counter`);
      seen.add(name);
    }
    lines.push(`${name}${labels(c.tags)} ${c.count}`);
  }
  for (const h of snap.histograms) {
    const base = metricName(h.name);
    if (!seen.has(base)) {
      lines.push(`# TYPE ${base} histogram`);
      seen.add(base);
    }
    let cumulative = 0;
    for (const b of BUCKETS) {
      cumulative += h.buckets[b] || 0;
      lines.push(`${base}_bucket${labels({ ...h.tags, le: String(b) })} ${cumulative}`);
    }
    cumulative += h.buckets.inf || 0;
    lines.push(`${base}_bucket${labels({ ...h.tags, le: '+Inf' })} ${cumulative}`);
    lines.push(`${base}_sum${labels(h.tags)} ${h.sum}`);
    lines.push(`${base}_count${labels(h.tags)} ${h.count}`);
  }
  return lines.join('\n');
}

function metricsPath(root: string, opts: Opts = {}): string {
  return join(root, opts.journalDir || '.thaum', 'metrics.jsonl');
}

function lastHash(file: string): string {
  if (!existsSync(file)) return '';
  const lines = readFileSync(file, 'utf8').split('\n').filter(Boolean);
  if (!lines.length) return '';
  try {
    return String(JSON.parse(lines[lines.length - 1]).hash || '');
  } catch {
    return '';
  }
}

/** Append pending rows as a hash chain. Safe to call with an empty buffer. */
export function flush(root: string, opts: Opts = {}): { written: number; file: string | null } {
  if (!pending.length) {
    droppedPending = 0;
    return { written: 0, file: null };
  }
  const dir = join(root, opts.journalDir || '.thaum');
  mkdirSync(dir, { recursive: true });
  const file = metricsPath(root, opts);
  const rotateBytes = Number(process.env.SYMBOLIC_METRICS_ROTATE_BYTES || 5 * 1024 * 1024);
  if (Number.isFinite(rotateBytes) && rotateBytes > 0 && existsSync(file) && statSync(file).size >= rotateBytes) {
    let index = 1;
    while (existsSync(join(dir, `metrics.${index}.jsonl`))) index += 1;
    renameSync(file, join(dir, `metrics.${index}.jsonl`));
  }
  let prev = lastHash(file);
  const lines: string[] = [];
  const rows = takePending();
  for (const row of rows) {
    const body = { seq: row.seq, at: row.at, name: row.name, tags: row.tags, prev };
    const hash = createHash('sha256').update(prev + JSON.stringify(body)).digest('hex');
    lines.push(JSON.stringify({ ...body, hash }));
    prev = hash;
  }
  appendFileSync(file, `${lines.join('\n')}\n`);
  const written = lines.length;
  return { written, file };
}

/** Read the persisted ledger (empty when nothing was flushed yet). */
const METRICS_READ_CACHE = new Map<string, { sig: string; rows: Array<Record<string, any>> }>();
const METRICS_READ_CACHE_LIMIT = 8;

function metricsFileSig(file: string): string {
  try {
    const s = statSync(file, { bigint: true });
    return `${s.dev}:${s.ino}:${s.size}:${s.mtimeNs}:${s.ctimeNs}`;
  } catch {
    return 'absent';
  }
}

export function readMetrics(root: string, opts: Opts = {}): Array<Record<string, any>> {
  const view = opts.ledgerView as LedgerView | undefined;
  if (view && view.root === root) {
    if (view.metricsRows === null) throw new Error(view.metricsError || 'metrics ledger unreadable');
    return view.metricsRows as Array<Record<string, any>>;
  }
  const file = metricsPath(root, opts);
  if (!existsSync(file)) return [];
  const sig = metricsFileSig(file);
  const cached = METRICS_READ_CACHE.get(file);
  if (cached && cached.sig === sig) {
    METRICS_READ_CACHE.delete(file);
    METRICS_READ_CACHE.set(file, cached);
    return cached.rows;
  }
  const rows: Array<Record<string, any>> = [];
  for (const line of readFileSync(file, 'utf8').split('\n')) {
    if (!line.trim()) continue;
    try {
      rows.push(JSON.parse(line));
    } catch {
      // A malformed line is left out; audit reports the break as a missing link.
    }
  }
  METRICS_READ_CACHE.delete(file);
  METRICS_READ_CACHE.set(file, { sig, rows });
  while (METRICS_READ_CACHE.size > METRICS_READ_CACHE_LIMIT) {
    const oldest = METRICS_READ_CACHE.keys().next().value as string | undefined;
    if (oldest === undefined) break;
    METRICS_READ_CACHE.delete(oldest);
  }
  return rows;
}

/** Verify the metrics hash chain exactly like the apply journal. */
export function auditMetrics(root: string, opts: Opts = {}) {
  const rows = readMetrics(root, opts);
  let prev = '';
  for (let i = 0; i < rows.length; i += 1) {
    const { hash, ...body } = rows[i];
    const expect = createHash('sha256').update(prev + JSON.stringify(body)).digest('hex');
    if (hash !== expect) {
      return { ok: false, entries: rows.length, at: i, expected: expect, found: hash || null };
    }
    prev = hash;
  }
  return { ok: true, entries: rows.length, head: prev };
}

function saltFor(root: string): string {
  const dir = join(root, '.thaum');
  const file = join(dir, 'salt');
  if (existsSync(file)) return readFileSync(file, 'utf8').trim();
  mkdirSync(dir, { recursive: true });
  const salt = randomBytes(16).toString('hex');
  try {
    writeFileSync(file, salt, { flag: 'wx' });
    return salt;
  } catch {
    return existsSync(file) ? readFileSync(file, 'utf8').trim() : salt;
  }
}

/** One-way tag for text that must not be stored (unknown intent lines). */
export function hashTag(root: string, value: unknown): string {
  return createHash('sha256').update(saltFor(root) + String(value)).digest('hex').slice(0, 12);
}

/** Record the verdicts already computed for a response. */
export function recordOutcome(result: Decision, extra: Record<string, any> = {}): void {
  const meta = result?.meta || ({} as Decision['meta']);
  const turn = String(meta.turnId || extra.turnId || '').trim();
  const root = extra.root ? String(extra.root) : null;
  const sessionTag = (root && extra.sessionId) ? hashTag(root, String(extra.sessionId)) : '';
  const joinTags = {
    ...(turn ? { turn } : {}),
    ...(sessionTag ? { session: sessionTag } : {}),
  };
  const budgetTag = (meta.warnings || []).some((w: string) => /stopped at (?:its|the) .*budget|repo search stopped at its budget|walk stopped at its budget/i.test(String(w)))
    ? 'search' : undefined;
  const tags = {
    format: meta.format,
    strategy: meta.strategy,
    intent: meta.intent,
    dialect: extra.dialect,
    cached: meta.cache,
    warnings: (meta.warnings || []).length,
    budget: budgetTag,
    harness: (meta as any).harnessProfile?.fingerprint,
    ...joinTags,
  };
  record('response', tags);
  const apiTags = apiImpactTags(meta, joinTags);
  const wroteApi = !!apiTags;
  if (apiTags) record('api_impact', apiTags);
  // The harness's verdicts for the calls this turn made. Each call is counted
  // once, however many later turns quote it.
  const verdicts = (meta.verdicts as Array<{ id?: string; verdict?: string; reason?: string; kind?: string; path?: string | null }> | undefined) || [];
  recordVerdicts(verdicts, root, extra.cfg || {}, joinTags);
  for (const r of meta.receipts || []) {
    const receipt = r as any;
    const receiptTurnTags = {
      ...joinTags,
      ...(root && receipt.path ? { pathHash: safePathHash(root, receipt.path) } : {}),
      lang: langOf(receipt.path, extra.cfg || {}),
      rule: receipt.rule,
      shape: receipt.shape,
      transition: transitionOf(receipt.tier),
      size: sizeBucket(root, receipt.path),
      candidates: candidateBucket(receipt.candidates),
    };
    record('anchor', { tier: r.tier, outcome: r.unique ? 'unique' : 'not-unique', ...receiptTurnTags });
    // How far the anchor sat from where the paste said it belonged, and how much
    // context had to be grown to make it unique. These are the per-hunk signals
    // `thaum learn` proposes per-repo settings from.
    if (typeof r.drift === 'number' && Number.isFinite(r.drift)) observe('anchor_drift', r.drift, { tier: r.tier });
    if (typeof r.pad === 'number' && Number.isFinite(r.pad)) observe('anchor_pad', r.pad, { tier: r.tier });
  }
  const outcome = outcomeOf(result);
  let wroteOutcome = false;
  if (outcome && turn) {
    const key = `${turn}|${outcome.state}|${outcome.reason || ''}`;
    if (!countedOutcomes.has(key)) {
      countedOutcomes.add(key);
      if (countedOutcomes.size > MAX_COUNTED) {
        const oldest = countedOutcomes.values().next().value;
        if (oldest !== undefined) countedOutcomes.delete(oldest);
      }
      record('outcome', {
        state: outcome.state,
        turn,
        format: meta.format,
        ...(outcome.reason ? { reason: outcome.reason } : {}),
        ...(sessionTag ? { session: sessionTag } : {}),
      });
      wroteOutcome = true;
    }
  }
  if (Number.isFinite(extra.ms)) observe('response_ms', extra.ms, { dialect: extra.dialect });
  if (Number.isFinite(meta.inTokens)) observe('in_tokens', meta.inTokens);
  if (Number.isFinite(meta.outTokens)) observe('out_tokens', meta.outTokens);
  if (root && (wroteOutcome || wroteApi || shouldFlush())) flush(root, extra.cfg || {});
}

/** Derive the consequence state of a decision from its own verdicts/format. */
export function outcomeOf(result: Decision): { state: string; reason?: string } | null {
  const meta: any = result?.meta || {};
  if (meta.canned) return null;
  const format = String(meta.format || '');
  const toolCalls = Array.isArray(result?.toolCalls) ? result.toolCalls.length : 0;
  if (result.mode === 'tools' && toolCalls > 0 && format !== 'verified') return null;
  const verdicts = (meta.turnVerdicts || meta.verdicts || []) as Array<{ verdict?: string; reason?: string }>;
  const failed = verdicts.filter((v) => v?.verdict === 'failed');
  const ok = verdicts.filter((v) => v?.verdict === 'ok');
  if (format === 'verified') return { state: 'confirmed' };
  if (format === 'verify-failed' || format === 'repair-failed' || format === 'repair-declined' || format === 'blocked'
    || format === 'truncated-read' || format === 'repair-stale' || format === 'ask-empty' || format === 'ask-expired') {
    return { state: 'failed', ...(failed[0]?.reason ? { reason: String(failed[0].reason) } : {}) };
  }
  if (verdicts.length) {
    if (failed.length && ok.length) {
      return { state: 'partial', ...(failed[0]?.reason ? { reason: String(failed[0].reason) } : {}) };
    }
    if (failed.length) {
      return { state: 'failed', ...(failed[0]?.reason ? { reason: String(failed[0].reason) } : {}) };
    }
    if (ok.length && (format === 'terminal' || format === 'repair')) return { state: 'applied' };
  }
  return null;
}

/** Record explicit satisfaction and flush immediately (rare, valuable). */
export function recordFeedback(
  ok: unknown,
  warnings: unknown,
  root: string | null,
  opts: Opts = {},
  join: { turn?: string; sessionId?: string; reason?: string; reasonCode?: string; txn?: string; call?: string } = {},
): void {
  const turn = String(join.turn || '').trim();
  const sessionTag = root && join.sessionId ? hashTag(root, String(join.sessionId)) : '';
  const code = reasonCode(join.reasonCode ?? join.reason);
  const txn = attributionId(root, join.txn);
  const call = attributionId(root, join.call);
  record('feedback', {
    ok: ok === 'bad' ? 'bad' : 'ok',
    warnings: Number(warnings) || 0,
    ...(turn ? { turn } : {}),
    ...(sessionTag ? { session: sessionTag } : {}),
    ...(code ? { reason: code } : {}),
    ...(txn ? { txn } : {}),
    ...(call ? { call } : {}),
  });
  if (root) flush(root, opts);
}

/**
 * Record what the harness said about each tool call.
 *
 * This is the evidence the whole feedback loop rests on: the harness's own
 * verdict for each call, kept as counts. A rejected edit is the one piece of
 * ground truth about whether the engine's plan was right, so it is worth
 * keeping — and a call is counted once, no matter how many later turns quote
 * it.
 */
export function recordVerdicts(
  verdicts: readonly {
    id?: string; verdict?: string; reason?: string; kind?: string; path?: string | null;
    rule?: string; shape?: string; tier?: string; transition?: string; candidates?: number | string;
    strategy?: string;
  }[] | null | undefined,
  root: string | null = null,
  opts: Opts = {},
  join: { turn?: string; session?: string } = {},
): void {
  if (!verdicts || !verdicts.length) return;
  for (const v of verdicts) {
    const rawId = String(v?.id ?? '');
    const id = rawId.length > 128 ? createHash('sha1').update(rawId).digest('hex') : rawId;
    if (!id || countedCalls.has(id)) continue;
    countedCalls.add(id);
    if (countedCalls.size > MAX_COUNTED) {
      const oldest = countedCalls.values().next().value;
      if (oldest !== undefined) countedCalls.delete(oldest);
    }
    const verdict = v?.verdict === 'ok' ? 'ok' : v?.verdict === 'failed' ? 'failed' : 'unknown';
    const tags: Record<string, unknown> = { verdict, kind: String(v?.kind ?? '') };
    if (v?.reason) tags.reason = v.reason;
    if (join.turn) tags.turn = join.turn;
    if (join.session) tags.session = join.session;
    const pathHash = safePathHash(root, v?.path);
    if (pathHash) tags.pathHash = pathHash;
    const call = attributionId(root, rawId);
    if (call) tags.call = call;
    const lang = langOf(v?.path, opts);
    if (lang) tags.lang = lang;
    const size = sizeBucket(root, v?.path);
    if (size) tags.size = size;
    if (v?.rule) tags.rule = String(v.rule).toLowerCase();
    if (v?.shape) tags.shape = String(v.shape).toLowerCase();
    if (v?.strategy) tags.strategy = String(v.strategy).toLowerCase();
    if (v?.tier) {
      tags.tier = String(v.tier).toLowerCase();
      tags.transition = transitionOf(v.tier);
    } else if (v?.transition) {
      tags.transition = String(v.transition).toLowerCase();
    }
    const candidates = candidateBucket(v?.candidates);
    if (candidates) tags.candidates = candidates;
    record('tool_verdict', tags);
  }
  if (root) flush(root, opts);
}

/** Aggregated counts for `thaum stats` / `GET /stats`. */
export {
  hash64, thetaSketch, mergeThetaSketches, estimateThetaSketch, distinctCountEstimate,
  type ThetaSketch, type CardinalityEstimate,
} from './cardinality.js';

export function summary(root: string, opts: Opts = {}): {
  entries: number;
  counts: Array<{ key: string; count: number }>;
} {
  const counts = new Map<string, number>();
  for (const row of readMetrics(root, opts)) {
    const key = `${row.name} ${canonical(row.tags)}`.trim();
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  return {
    entries: [...counts.values()].reduce((a, b) => a + b, 0),
    counts: [...counts.entries()].sort((a, b) => b[1] - a[1]).map(([key, count]) => ({ key, count })),
  };
}

/** Test helper: drop all in-memory state. */
export function reset(): void {
  seq = 0;
  pending = [];
  droppedPending = 0;
  counters.clear();
  histograms.clear();
  ring = [];
  ringHead = 0;
  countedCalls.clear();
  countedOutcomes.clear();
}
