// Proof-carrying continual learning store.
//
// Learned artefacts are data, not weights: each append is a hash-chained row
// with its evidence, digest and optional TTL. Folding the log yields the active
// view; a newer row for the same (collection, id) supersedes the oldest, and a
// TTL expiry retires an entry without erasing it.
//
// Fail-closed: a corrupted or unreadable store is an error, never an empty
// clean store. Callers that cannot use learned data must degrade to their
// unlearned behaviour and say so.

import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import type { Opts } from './types.js';

export type LearningCollection =
  | 'path-profile'
  | 'case'
  | 'fact'
  | 'calibration'
  | 'rewrite-rule'
  | 'rule'
  | 'proposal'
  | 'harness-profile'
  | 'language-profile'
  | 'behavior'
  | 'strategy-rule';

export interface LearningRow {
  seq: number;
  at: string;
  collection: string;
  id: string;
  value: unknown;
  evidence?: string[];
  digest?: string;
  ttlMs?: number;
  supersedes?: string;
  reason?: string;
  prev: string;
  hash: string;
}

export interface LearningEntry extends LearningRow {
  status: 'active' | 'superseded' | 'expired';
}

export class LearningStoreError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'LearningStoreError';
  }
}

/** The repo-local learning log. Never part of the metrics ledger. */
export function learningFile(root: string, opts: Opts = {}): string {
  return join(root, opts.journalDir || '.thaum', 'learning.jsonl');
}

/** Read and verify the learning log. Throws on corruption instead of returning []. */
export function readLearning(root: string, opts: Opts = {}): LearningRow[] {
  const file = learningFile(root, opts);
  if (!existsSync(file)) return [];
  let raw: string;
  try {
    raw = readFileSync(file, 'utf8');
  } catch (err) {
    throw new LearningStoreError(`learning store cannot be read: ${(err as Error).message}`);
  }
  const rows: LearningRow[] = [];
  let prev = '';
  const lines = raw.split('\n');
  for (let i = 0; i < lines.length; i += 1) {
    const text = lines[i];
    if (!text.trim()) continue;
    let parsed: any;
    try {
      parsed = JSON.parse(text);
    } catch (err) {
      throw new LearningStoreError(`learning store line ${i + 1} is not JSON: ${(err as Error).message}`);
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new LearningStoreError(`learning store line ${i + 1} is not an object`);
    }
    const { hash, ...body } = parsed as Record<string, unknown>;
    if (typeof hash !== 'string' || !hash) {
      throw new LearningStoreError(`learning store line ${i + 1} has no hash`);
    }
    if (body.prev !== prev) {
      throw new LearningStoreError(`learning store chain broke at line ${i + 1}: prev mismatch`);
    }
    const expect = createHash('sha256').update(prev + JSON.stringify(body)).digest('hex');
    if (hash !== expect) {
      throw new LearningStoreError(`learning store chain broke at line ${i + 1}: hash mismatch`);
    }
    rows.push({ ...(body as Omit<LearningRow, 'hash'>), hash });
    prev = hash;
  }
  return rows;
}

/**
 * Compute the row and exact file bytes an append would produce without
 * writing. `accept` uses this to land the append through applyOpsToDisk so the
 * learning store gets a normal journal row with parents and a reverse diff.
 */
/** Preview several appends as one atomic next file (used by signed import). */
export function previewAppendLearningMany(
  root: string,
  inputs: ReadonlyArray<{
    collection: LearningCollection | string; id: string; value: unknown;
    evidence?: readonly string[]; digest?: string; ttlMs?: number; supersedes?: string;
    reason?: string; at?: string;
  }>,
  opts: Opts = {},
): { rows: LearningRow[]; file: string; previous: Buffer | null; nextContent: string } {
  const file = learningFile(root, opts);
  const previous = existsSync(file) ? readFileSync(file) : null;
  const raw = previous ? previous.toString('utf8') : '';
  const existing = readLearning(root, opts);
  let seq = existing.length ? existing[existing.length - 1]!.seq + 1 : 0;
  let prev = existing.length ? existing[existing.length - 1]!.hash : '';
  const built: LearningRow[] = [];
  for (const input of inputs) {
    const body: Omit<LearningRow, 'hash'> = {
      seq: seq++, at: input.at || new Date().toISOString(), collection: String(input.collection), id: String(input.id), value: input.value,
      ...(input.evidence && input.evidence.length ? { evidence: [...new Set(input.evidence.map(String))] } : {}),
      ...(input.digest !== undefined ? { digest: input.digest } : {}),
      ...(input.ttlMs !== undefined ? { ttlMs: input.ttlMs } : {}),
      ...(input.supersedes ? { supersedes: input.supersedes } : {}),
      ...(input.reason ? { reason: input.reason } : {}),
      prev,
    };
    const hash = createHash('sha256').update(prev + JSON.stringify(body)).digest('hex');
    const row: LearningRow = { ...body, hash };
    built.push(row);
    prev = hash;
  }
  const normalized = raw.replace(/\r\n?/g, '\n');
  const prefix = normalized && !normalized.endsWith('\n') ? `${normalized}\n` : normalized;
  const nextContent = `${prefix}${built.map((r) => `${JSON.stringify(r)}\n`).join('')}`;
  return { rows: built, file, previous, nextContent };
}

/** Preview several appends as one atomic next file (used by signed import). */
export function previewAppendLearning(
  root: string,
  input: {
    collection: LearningCollection | string;
    id: string;
    value: unknown;
    evidence?: readonly string[];
    digest?: string;
    ttlMs?: number;
    supersedes?: string;
    reason?: string;
    at?: string;
  },
  opts: Opts = {},
): {
  row: LearningRow;
  file: string;
  previous: Buffer | null;
  nextContent: string;
} {
  const file = learningFile(root, opts);
  const previous = existsSync(file) ? readFileSync(file) : null;
  const raw = previous ? previous.toString('utf8') : '';
  const rows = readLearning(root, opts);
  const seq = rows.length ? rows[rows.length - 1]!.seq + 1 : 0;
  const prev = rows.length ? rows[rows.length - 1]!.hash : '';
  const body: Omit<LearningRow, 'hash'> = {
    seq,
    at: input.at || new Date().toISOString(),
    collection: String(input.collection),
    id: String(input.id),
    value: input.value,
    ...(input.evidence && input.evidence.length ? { evidence: [...new Set(input.evidence.map(String))] } : {}),
    ...(input.digest !== undefined ? { digest: input.digest } : {}),
    ...(input.ttlMs !== undefined ? { ttlMs: input.ttlMs } : {}),
    ...(input.supersedes ? { supersedes: input.supersedes } : {}),
    ...(input.reason ? { reason: input.reason } : {}),
    prev,
  };
  const hash = createHash('sha256').update(prev + JSON.stringify(body)).digest('hex');
  const row: LearningRow = { ...body, hash };
  // Keep canonical LF bytes here; applyOpsToDisk re-encodes to the existing
  // file's EOL on write, so returning CRLF would double the carriage returns.
  const normalized = raw.replace(/\r\n?/g, '\n');
  const prefix = normalized && !normalized.endsWith('\n') ? `${normalized}\n` : normalized;
  const nextContent = `${prefix}${JSON.stringify(row)}${'\n'}`;
  return { row, file, previous, nextContent };
}

/** Append one immutable learned artefact row. */
export function appendLearning(
  root: string,
  input: {
    collection: LearningCollection | string;
    id: string;
    value: unknown;
    evidence?: readonly string[];
    digest?: string;
    ttlMs?: number;
    supersedes?: string;
    reason?: string;
    at?: string;
  },
  opts: Opts = {},
): LearningRow {
  const preview = previewAppendLearning(root, input, opts);
  const file = preview.file;
  mkdirSync(dirname(file), { recursive: true });
  appendFileSync(file, `${JSON.stringify(preview.row)}\n`);
  return preview.row;
}

/** Fold the append-only log into active/superseded/expired entries. */
export function foldLearning(rows: readonly LearningRow[], now = Date.now()): LearningEntry[] {
  const groups = new Map<string, LearningRow[]>();
  for (const row of rows) {
    const key = `${row.collection}\u0000${row.id}`;
    const list = groups.get(key) || [];
    list.push(row);
    groups.set(key, list);
  }
  const out: LearningEntry[] = [];
  for (const list of groups.values()) {
    list.sort((a, b) => a.seq - b.seq);
    const latest = list[list.length - 1]!;
    const expired = typeof latest.ttlMs === 'number'
      && Number.isFinite(latest.ttlMs)
      && latest.ttlMs >= 0
      && now - Date.parse(latest.at) > latest.ttlMs;
    for (const row of list.slice(0, -1)) out.push({ ...row, status: 'superseded' });
    out.push({ ...latest, status: expired ? 'expired' : 'active' });
  }
  out.sort((a, b) => a.seq - b.seq);
  return out;
}

/** Active entries, optionally filtered to one collection. Throws on corrupt data. */
export function activeLearning(
  root: string,
  collection?: LearningCollection | string,
  opts: Opts = {},
  now = Date.now(),
): LearningEntry[] {
  const entries = foldLearning(readLearning(root, opts), now);
  return entries.filter((e) => e.status === 'active' && (!collection || e.collection === collection));
}

/** Non-throwing audit for CLI/state surfaces. */
export function auditLearning(root: string, opts: Opts = {}): {
  ok: boolean;
  entries: number;
  head: string | null;
  error?: string;
} {
  try {
    const rows = readLearning(root, opts);
    return { ok: true, entries: rows.length, head: rows.length ? rows[rows.length - 1]!.hash : null };
  } catch (err) {
    return { ok: false, entries: 0, head: null, error: (err as Error).message };
  }
}
