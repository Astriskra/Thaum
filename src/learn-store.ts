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
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync, openSync, fsyncSync, closeSync, statSync, readSync } from 'node:fs';
import { dirname, join } from 'node:path';
import type { Opts } from './types.js';
import type { LedgerView } from './ledger-view.js';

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

interface ParsedLearning {
  rows: LearningRow[];
  /** Accepted LF-normalized prefix; a dropped torn tail is excluded. */
  prefix: string;
  tornTail: boolean;
}

function parseLearningRaw(raw: string, _file: string, initialPrev = ''): ParsedLearning {
  const rows: LearningRow[] = [];
  let prev = initialPrev;
  const lines = raw.split('\n');
  const tornTailAllowed = !raw.endsWith('\n');
  let droppedTail = false;
  for (let i = 0; i < lines.length; i += 1) {
    const text = lines[i]!;
    if (!text.trim()) continue;
    let parsed: any;
    try {
      parsed = JSON.parse(text);
    } catch (err) {
      if (tornTailAllowed && i === lines.length - 1) { droppedTail = true; break; } // crash-torn final append
      throw new LearningStoreError(`learning store line ${i + 1} is not JSON: ${(err as Error).message}`);
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      if (tornTailAllowed && i === lines.length - 1) { droppedTail = true; break; }
      throw new LearningStoreError(`learning store line ${i + 1} is not an object`);
    }
    const { hash, ...body } = parsed as Record<string, unknown>;
    if (typeof hash !== 'string' || !hash) {
      if (tornTailAllowed && i === lines.length - 1) { droppedTail = true; break; }
      throw new LearningStoreError(`learning store line ${i + 1} has no hash`);
    }
    if (body.prev !== prev) {
      if (tornTailAllowed && i === lines.length - 1 && rows.length === 0) { droppedTail = true; break; }
      throw new LearningStoreError(`learning store chain broke at line ${i + 1}: prev mismatch`);
    }
    const expect = createHash('sha256').update(prev + JSON.stringify(body)).digest('hex');
    if (hash !== expect) {
      if (tornTailAllowed && i === lines.length - 1) { droppedTail = true; break; }
      throw new LearningStoreError(`learning store chain broke at line ${i + 1}: hash mismatch`);
    }
    rows.push({ ...(body as Omit<LearningRow, 'hash'>), hash });
    prev = hash;
  }
  let prefix: string;
  if (droppedTail) {
    const lastIndex = lines.length - 1;
    const kept = lines.slice(0, lastIndex);
    prefix = kept.length ? `${kept.join('\n')}\n` : '';
  } else {
    const normalized = raw.replace(/\r\n?/g, '\n');
    prefix = normalized && !normalized.endsWith('\n') ? `${normalized}\n` : normalized;
  }
  return { rows, prefix, tornTail: droppedTail };
}

/** Read and verify the learning log. Throws on corruption instead of returning []. */
const LEARNING_READ_CACHE = new Map<string, { sig: string; rows: LearningRow[]; bytes: number }>();
const LEARNING_READ_CACHE_LIMIT = 16;

function learningFileSig(file: string): string {
  try {
    const s = statSync(file, { bigint: true });
    return `${s.dev}:${s.ino}:${s.size}:${s.mtimeNs}:${s.ctimeNs}`;
  } catch {
    return 'absent';
  }
}

export function readLearning(root: string, opts: Opts = {}): LearningRow[] {
  const view = opts.ledgerView as LedgerView | undefined;
  if (view && view.root === root) {
    if (view.learningRows === null) {
      throw new LearningStoreError(view.learningError || 'learning store unreadable');
    }
    return view.learningRows;
  }
  const file = learningFile(root, opts);
  if (!existsSync(file)) return [];
  const sig = learningFileSig(file);
  const cached = LEARNING_READ_CACHE.get(file);
  if (cached && cached.sig === sig) {
    LEARNING_READ_CACHE.delete(file);
    LEARNING_READ_CACHE.set(file, cached);
    return cached.rows;
  }
  // Append-only fast path: verify only newly appended rows from the last cached
  // hash. A torn or rewritten history falls back to a full verified parse.
  if (cached && cached.bytes >= 0) {
    try {
      const size = statSync(file).size;
      if (size > cached.bytes) {
        const fd = openSync(file, 'r');
        let tail = '';
        try {
          const buf = Buffer.alloc(size - cached.bytes);
          const n = readSync(fd, buf, 0, buf.length, cached.bytes);
          tail = buf.subarray(0, n).toString('utf8');
        } finally {
          closeSync(fd);
        }
        if (tail && tail.endsWith('\n')) {
          const lastHash = cached.rows.length ? cached.rows[cached.rows.length - 1]!.hash : '';
          const parsedTail = parseLearningRaw(tail, file, lastHash);
          if (!parsedTail.tornTail) {
            for (const row of parsedTail.rows) cached.rows.push(row);
            cached.bytes = size;
            cached.sig = sig;
            LEARNING_READ_CACHE.delete(file);
            LEARNING_READ_CACHE.set(file, cached);
            return cached.rows;
          }
        }
      }
    } catch {
      /* fall back to the full read below */
    }
  }
  let raw: string;
  try {
    raw = readFileSync(file, 'utf8');
  } catch (err) {
    throw new LearningStoreError(`learning store cannot be read: ${(err as Error).message}`);
  }
  const parsed = parseLearningRaw(raw, file);
  const rows = parsed.rows;
  const bytes = parsed.tornTail ? -1 : (existsSync(file) ? statSync(file).size : Buffer.byteLength(parsed.prefix, 'utf8'));
  LEARNING_READ_CACHE.delete(file);
  LEARNING_READ_CACHE.set(file, { sig, rows, bytes });
  while (LEARNING_READ_CACHE.size > LEARNING_READ_CACHE_LIMIT) {
    const oldest = LEARNING_READ_CACHE.keys().next().value as string | undefined;
    if (oldest === undefined) break;
    LEARNING_READ_CACHE.delete(oldest);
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
  const parsed = parseLearningRaw(raw, file);
  const existing = parsed.rows;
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
  const nextContent = `${parsed.prefix}${built.map((r) => `${JSON.stringify(r)}\n`).join('')}`;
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
  /** True only when the existing file is healthy and ends with a newline. */
  canAppend: boolean;
} {
  const file = learningFile(root, opts);
  const previous = existsSync(file) ? readFileSync(file) : null;
  const raw = previous ? previous.toString('utf8') : '';
  const parsed = parseLearningRaw(raw, file);
  const rows = parsed.rows;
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
  const nextContent = `${parsed.prefix}${JSON.stringify(row)}${'\n'}`;
  const healthyExisting = previous != null && !parsed.tornTail && raw.endsWith('\n');
  return { row, file, previous, nextContent, canAppend: healthyExisting };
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
  if (preview.canAppend) {
    // Healthy existing log: append one JSON line durably. A crash can leave a
    // torn final line, which readLearning tolerates; the next append then takes
    // the atomic full-rewrite path to drop the torn tail cleanly.
    const fd = openSync(file, 'a', 0o600);
    try {
      writeFileSync(fd, `${JSON.stringify(preview.row)}\n`);
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
    return preview.row;
  }
  // First row or repair of a torn tail: write the complete next hash-chain
  // image to a sibling temp file, fsync it, then rename atomically.
  const tmp = `${file}.${process.pid}.tmp`;
  writeFileSync(tmp, preview.nextContent, { mode: 0o600 });
  try {
    const fd = openSync(tmp, 'r+');
    try { fsyncSync(fd); } finally { closeSync(fd); }
  } catch { /* fsync is best-effort on filesystems that do not support it */ }
  renameSync(tmp, file);
  return preview.row;
}

const FOLD_GROUP_CACHE = new WeakMap<readonly LearningRow[], { length: number; groups: Map<string, LearningRow[]> }>();

/** Fold the append-only log into active/superseded/expired entries. */
export function foldLearning(rows: readonly LearningRow[], now = Date.now()): LearningEntry[] {
  let cached = FOLD_GROUP_CACHE.get(rows);
  if (!cached || rows.length < cached.length) {
    const groups = new Map<string, LearningRow[]>();
    for (const row of rows) {
      const key = `${row.collection}\u0000${row.id}`;
      const list = groups.get(key) || [];
      list.push(row);
      groups.set(key, list);
    }
    cached = { length: rows.length, groups };
    FOLD_GROUP_CACHE.set(rows, cached);
  } else if (rows.length > cached.length) {
    for (let i = cached.length; i < rows.length; i += 1) {
      const row = rows[i]!;
      const key = `${row.collection}\u0000${row.id}`;
      const list = cached.groups.get(key) || [];
      list.push(row);
      cached.groups.set(key, list);
    }
    cached.length = rows.length;
  }
  const groups = cached.groups;
  const out: LearningEntry[] = [];
  for (const list of groups.values()) {
    list.sort((a, b) => a.seq - b.seq);
    const latest = list[list.length - 1]!;
    let expired = false;
    if (typeof latest.ttlMs === 'number' && Number.isFinite(latest.ttlMs) && latest.ttlMs >= 0) {
      const at = Date.parse(latest.at);
      expired = !Number.isFinite(at) || now - at > latest.ttlMs;
    }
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
