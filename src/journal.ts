// The provenance journal: an append-only, hash-chained JSONL log of every
// transaction the applier ever committed, plus a content-addressed backup per
// pre-image.
//
// Three properties matter, in this order:
//
//   1. **It never fails open.** A journal that cannot be read is not an empty
//      journal. `readJournal` reports every unparsable line it found and keeps
//      the good ones; `auditJournal` fails on a read error instead of cheerfully
//      reporting `ok` for zero entries. A crash-truncated *final* line is the one
//      tolerated case, and it is reported as a tail rather than as corruption.
//
//   2. **Appending is O(1) in the journal's length.** The log only ever grows, so
//      re-reading and re-parsing all of it on every transaction made the cost of
//      an edit quadratic over a project's life. The active file rotates into
//      `segments/` at a fixed row count, `head.json` carries the chain head and
//      the active row count, and `idem.jsonl` is a small side index so the
//      idempotency check does not have to parse every historical op payload.
//
//   3. **Durability before acknowledgement.** Rows are fsync'd before the commit
//      reports success, and the head is replaced atomically. The log must be on
//      disk before the data it describes is.

import {
  readFileSync, writeFileSync, existsSync, mkdirSync, renameSync, readdirSync,
  openSync, fsyncSync, closeSync, statSync, readSync, unlinkSync,
} from 'node:fs';
import { join, resolve } from 'node:path';
import { createHash } from 'node:crypto';
import { config } from './config.js';
import { writeJournalEcc } from './journal-ecc.js';
import { record } from './metrics.js';

/** The directory holding the journal, backups and index for one repo root. */
export function journalDir(root: string): string {
  return config.journalDir ? resolve(root, config.journalDir) : join(root, '.thaum');
}

const PATH_INDEX = 'path-index.json';
const OPS_DIR = 'ops';
export const OPS_INLINE_LIMIT = 4096;

export interface JournalPathEntry {
  path: string;
  hash: string;
  txn: string;
  op: string;
  after: string | null;
}

const pathIndexCache = new Map<string, { sig: string; head: string; map: Map<string, JournalPathEntry> }>();
const PATH_INDEX_CACHE_LIMIT = 16;

/**
 * Persisted per-path index: newest journal row for each path. It is a hint
 * keyed to the chain head; a missing/stale/corrupt sidecar returns null and
 * callers fall back to the reverse scan (never a wrong answer).
 */
export function journalPathIndexMap(root: string): Map<string, JournalPathEntry> | null {
  const dir = journalDir(root);
  const file = join(dir, PATH_INDEX);
  const head = readHead(root);
  if (!head || !head.hash) return null;
  const sig = fileStamp(file);
  const key = `${resolve(root)}|${dir}`;
  const cached = pathIndexCache.get(key);
  if (cached && cached.sig === sig && cached.head === head.hash) {
    return new Map(cached.map);
  }
  if (sig === 'absent') return null;
  try {
    const raw = JSON.parse(readFileSync(file, 'utf8'));
    if (!raw || raw.version !== 1 || raw.head !== head.hash || !raw.entries || typeof raw.entries !== 'object') return null;
    const map = new Map<string, JournalPathEntry>();
    for (const [path, entry] of Object.entries(raw.entries as Record<string, unknown>)) {
      if (!entry || typeof entry !== 'object') return null;
      const e = entry as Record<string, unknown>;
      if (typeof e.hash !== 'string' || typeof e.txn !== 'string' || typeof e.op !== 'string') return null;
      map.set(path, {
        path,
        hash: e.hash,
        txn: e.txn,
        op: e.op,
        after: e.after == null ? null : String(e.after),
      });
    }
    if (pathIndexCache.size >= PATH_INDEX_CACHE_LIMIT && !pathIndexCache.has(key)) {
      const oldest = pathIndexCache.keys().next().value;
      if (oldest !== undefined) pathIndexCache.delete(oldest);
    }
    pathIndexCache.set(key, { sig, head: head.hash, map: new Map(map) });
    return map;
  } catch {
    return null;
  }
}

function writePathIndex(root: string, headHash: string, map: Map<string, JournalPathEntry>): void {
  const dir = journalDir(root);
  const file = join(dir, PATH_INDEX);
  const entries: Record<string, JournalPathEntry> = {};
  for (const [path, entry] of [...map.entries()].sort((a, b) => a[0].localeCompare(b[0]))) entries[path] = entry;
  const payload = `${JSON.stringify({ version: 1, head: headHash, entries })}\n`;
  const tmp = `${file}.${process.pid}.${Date.now().toString(36)}.tmp`;
  try {
    writeDurable(tmp, payload);
    renameSync(tmp, file);
    const key = `${resolve(root)}|${dir}`;
    pathIndexCache.set(key, { sig: fileStamp(file), head: headHash, map: new Map(map) });
  } catch {
    try { unlinkSync(tmp); } catch { /* best effort */ }
  }
}

function rebuildPathIndex(root: string, headHash: string): Map<string, JournalPathEntry> {
  const map = new Map<string, JournalPathEntry>();
  for (const row of readJournal(root).entries) {
    const path = typeof row.path === 'string' ? row.path : '';
    if (!path || typeof row.hash !== 'string') continue;
    map.set(path, {
      path,
      hash: row.hash,
      txn: String(row.txn ?? ''),
      op: String(row.op ?? ''),
      after: row.after == null ? null : String(row.after),
    });
  }
  writePathIndex(root, headHash, map);
  return map;
}

function updatePathIndex(root: string, row: JournalRow, hash: string, previousHead: string): void {
  const dir = journalDir(root);
  const file = join(dir, PATH_INDEX);
  let map: Map<string, JournalPathEntry>;
  try {
    const raw = JSON.parse(readFileSync(file, 'utf8'));
    if (raw && raw.version === 1 && raw.head === previousHead && raw.entries && typeof raw.entries === 'object') {
      map = new Map<string, JournalPathEntry>();
      for (const [path, entry] of Object.entries(raw.entries as Record<string, unknown>)) {
        const e = entry as Record<string, unknown>;
        if (!e || typeof e.hash !== 'string') continue;
        map.set(path, { path, hash: e.hash, txn: String(e.txn ?? ''), op: String(e.op ?? ''), after: e.after == null ? null : String(e.after) });
      }
    } else {
      map = rebuildPathIndex(root, hash);
      return;
    }
  } catch {
    map = rebuildPathIndex(root, hash);
    return;
  }
  const path = typeof row.path === 'string' ? row.path : '';
  if (path) {
    map.set(path, {
      path,
      hash,
      txn: String(row.txn ?? ''),
      op: String(row.op ?? ''),
      after: row.after == null ? null : String(row.after),
    });
  }
  writePathIndex(root, hash, map);
}

/** Store a large ops array content-addressed and return its sha256 address. */
export function writeJournalOpsBlob(root: string, ops: unknown): { hash: string; size: number } {
  const json = JSON.stringify(ops ?? []);
  const hash = createHash('sha256').update(json).digest('hex');
  const dir = join(journalDir(root), OPS_DIR);
  const file = join(dir, hash);
  mkdirSync(dir, { recursive: true });
  if (!existsSync(file)) {
    const tmp = `${file}.${process.pid}.${Date.now().toString(36)}.tmp`;
    writeDurable(tmp, json);
    renameSync(tmp, file);
    try {
      const dfd = openSync(dir, 'r');
      try { fsyncSync(dfd); } finally { closeSync(dfd); }
    } catch { /* directory fsync is best-effort */ }
  }
  return { hash, size: Buffer.byteLength(json, 'utf8') };
}

/** Read and hash-verify a content-addressed ops payload. */
export function readJournalOpsBlob(root: string, hash: unknown): { ok: true; ops: unknown[] } | { ok: false; reason: string } {
  const name = String(hash ?? '');
  if (!/^[a-f0-9]{64}$/.test(name)) return { ok: false, reason: 'ops blob address is not a sha256 digest' };
  const file = join(journalDir(root), OPS_DIR, name);
  let raw: string;
  try {
    raw = readFileSync(file, 'utf8');
  } catch {
    return { ok: false, reason: `ops blob ${name.slice(0, 12)} is missing or unreadable` };
  }
  const actual = createHash('sha256').update(raw).digest('hex');
  if (actual !== name) return { ok: false, reason: `ops blob ${name.slice(0, 12)} content does not match its content address` };
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return { ok: false, reason: 'ops blob is not an operation array' };
    return { ok: true, ops: parsed };
  } catch (err) {
    return { ok: false, reason: `ops blob is not JSON: ${(err as Error).message}` };
  }
}

/**
 * One journal row. Deliberately `any`-valued: rows are JSON read back from disk,
 * and their fields have changed shape across releases (a row written by 1.4 has
 * no `ops`, a 1.5 row has `inputHash`), so readers must tolerate both rather than
 * pretend the on-disk format is a closed type.
 */
export type JournalRow = Record<string, any>;

/** Journal schema version emitted for new rows. */
export const JOURNAL_SCHEMA_VERSION = 2;
export type JournalBeforeKind = 'file' | 'symlink' | 'absent';
export type JournalAfterKind = JournalBeforeKind;
export interface JournalV2Meta {
  schema: typeof JOURNAL_SCHEMA_VERSION;
  beforeKind: JournalBeforeKind;
  afterKind: JournalAfterKind;
  contentEncoding: 'utf8';
  eol: string;
  bom: boolean;
}

export type DecodedJournalRowMeta =
  | { ok: true; version: 1 }
  | {
      ok: true; version: 2;
      beforeKind: JournalBeforeKind;
      afterKind: JournalAfterKind;
      eol: '\n' | '\r\n' | '\r';
      bom: boolean;
      terminators?: string;
    }
  | { ok: false; reason: string };

/** One decoder for journal row schema metadata; v1 rows are accepted as-is. */
export function decodeJournalRowMeta(row: JournalRow): DecodedJournalRowMeta {
  const version = Number(row?.schema ?? 1);
  if (version < 2) return { ok: true, version: 1 };
  if (version !== JOURNAL_SCHEMA_VERSION) return { ok: false, reason: `unsupported journal schema version ${String(row?.schema)}` };
  const beforeKind = row.beforeKind;
  const afterKind = row.afterKind;
  if (beforeKind !== 'file' && beforeKind !== 'symlink' && beforeKind !== 'absent') {
    return { ok: false, reason: 'schema v2 row has invalid beforeKind' };
  }
  if (afterKind !== 'file' && afterKind !== 'symlink' && afterKind !== 'absent') {
    return { ok: false, reason: 'schema v2 row has invalid afterKind' };
  }
  if (row.contentEncoding !== 'utf8') return { ok: false, reason: 'schema v2 row has unsupported contentEncoding' };
  if (row.eol !== '\n' && row.eol !== '\r\n' && row.eol !== '\r') {
    return { ok: false, reason: 'schema v2 row has invalid eol metadata' };
  }
  if (typeof row.bom !== 'boolean') return { ok: false, reason: 'schema v2 row is missing bom metadata' };
  if (row.terminatorCodes !== undefined && (typeof row.terminatorCodes !== 'string' || !/^[0-3]*$/.test(row.terminatorCodes))) {
    return { ok: false, reason: 'schema v2 row has invalid terminator metadata' };
  }
  return {
    ok: true,
    version: 2,
    beforeKind,
    afterKind,
    eol: row.eol,
    bom: row.bom,
    ...(row.terminatorCodes !== undefined ? { terminators: row.terminatorCodes } : {}),
  };
}

export interface JournalRead {
  entries: JournalRow[];
  /** Lines that could not be parsed, with their origin. Never silently dropped. */
  errors: Array<{ file: string; line: number; reason: string }>;
  /** The active file's last line was cut off mid-write: a crash tail, not damage. */
  truncatedTail: boolean;
  /** Files that contributed entries, oldest first. */
  files: string[];
}

export interface JournalHead {
  version: 1;
  /** Rows in the active file. */
  active: number;
  /** Total rows across sealed segments + active. */
  entries: number;
  /** The chain head after the last append. */
  hash: string;
}

/** Rows per active file before it is sealed into `segments/`. */
const DEFAULT_SEGMENT_ROWS = 5000;

/** Read at use, so a test (or a very small repo) can pick the rotation point. */
function segmentRows(): number {
  const raw = Number(config.journalSegmentRows);
  return Number.isFinite(raw) && raw >= 1 ? Math.floor(raw) : DEFAULT_SEGMENT_ROWS;
}

const ACTIVE = 'journal.jsonl';
const SEGMENTS = 'segments';
const HEAD = 'head.json';
const IDEM = 'idem.jsonl';

function segmentsDir(root: string): string {
  return join(journalDir(root), SEGMENTS);
}

/** Sealed segment files, oldest first (they are named with a zero-padded index). */
function segmentFiles(root: string): string[] {
  const dir = segmentsDir(root);
  if (!existsSync(dir)) return [];
  try {
    return readdirSync(dir)
      .filter((f) => /^\d+\.jsonl$/.test(f))
      .sort((a, b) => Number(a.replace(/\.jsonl$/, '')) - Number(b.replace(/\.jsonl$/, '')))
      .map((f) => join(dir, f));
  } catch {
    return [];
  }
}

/** Write bytes and fsync them: a rename over un-fsynced data can land empty. */
function writeDurable(file: string, data: string | Buffer): void {
  const fd = openSync(file, 'w');
  try {
    writeFileSync(fd, data);
    fsyncSync(fd);
  } finally {
    closeSync(fd);
  }
}

/** Append a line and fsync the file it went into. */
function appendDurable(file: string, line: string): void {
  const fd = openSync(file, 'a');
  try {
    writeFileSync(fd, line);
    fsyncSync(fd);
  } finally {
    closeSync(fd);
  }
}

/** Read one JSONL file, reporting every bad line instead of collapsing to []. */
function readLines(
  file: string,
  out: JournalRow[],
  errors: JournalRead['errors'],
  opts: { tailMayBeTruncated: boolean },
): boolean {
  let raw: string;
  try {
    raw = readFileSync(file, 'utf8');
  } catch (err) {
    errors.push({ file, line: 0, reason: `cannot read (${(err as NodeJS.ErrnoException).code || 'error'})` });
    return false;
  }
  if (raw === '') return false;
  const lines = raw.split('\n');
  // A trailing newline produces one empty last element; that is not a row.
  const last = lines.length - 1;
  let truncated = false;
  for (let i = 0; i < lines.length; i += 1) {
    const text = lines[i];
    if (!text) {
      if (raw.endsWith('\n') && i === last) continue;
      if (i === last && !raw.endsWith('\n') && opts.tailMayBeTruncated) {
        truncated = true;
        continue;
      }
      errors.push({ file, line: i + 1, reason: 'blank line' });
      continue;
    }
    try {
      const parsed = JSON.parse(text);
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        errors.push({ file, line: i + 1, reason: 'not a journal object' });
        continue;
      }
      out.push(parsed as JournalRow);
    } catch (err) {
      // A last line with no terminating newline is what a crash mid-append looks
      // like. Tolerate it, but say so — silently ignoring a torn write is how a
      // journal stops being evidence.
      if (i === last && !raw.endsWith('\n') && opts.tailMayBeTruncated) {
        truncated = true;
        continue;
      }
      errors.push({ file, line: i + 1, reason: (err as Error).message });
    }
  }
  return truncated;
}

/**
 * Read the whole journal: sealed segments oldest first, then the active file.
 * Bad lines are collected in `errors` and the rest are returned.
 *
 * Parsed results are cached by file signature; callers get fresh top-level
 * containers so one caller cannot mutate another's snapshot.
 */
interface JournalReadCacheEntry {
  sig: string;
  read: JournalRead;
}
const journalReadCache = new Map<string, JournalReadCacheEntry>();
const JOURNAL_READ_CACHE_LIMIT = 16;
interface JournalFileCacheEntry {
  stamp: string;
  entries: JournalRow[];
  errors: JournalRead['errors'];
  truncated: boolean;
}
const journalFileCache = new Map<string, JournalFileCacheEntry>();
const JOURNAL_FILE_CACHE_LIMIT = 64;

function readJournalFileCached(file: string, isActive: boolean): JournalFileCacheEntry {
  const stamp = fileStamp(file);
  const cached = journalFileCache.get(file);
  if (cached && cached.stamp === stamp) {
    journalFileCache.delete(file);
    journalFileCache.set(file, cached);
    return cached;
  }
  const entries: JournalRow[] = [];
  const errors: JournalRead['errors'] = [];
  const truncated = readLines(file, entries, errors, { tailMayBeTruncated: isActive });
  const built: JournalFileCacheEntry = { stamp, entries, errors, truncated };
  journalFileCache.delete(file);
  journalFileCache.set(file, built);
  while (journalFileCache.size > JOURNAL_FILE_CACHE_LIMIT) {
    const oldest = journalFileCache.keys().next().value as string | undefined;
    if (oldest === undefined) break;
    journalFileCache.delete(oldest);
  }
  return built;
}

const cloneRow = (row: JournalRow): JournalRow => JSON.parse(JSON.stringify(row)) as JournalRow;
const cloneRead = (read: JournalRead): JournalRead => ({
  entries: read.entries.map(cloneRow),
  errors: read.errors.map((e) => ({ ...e })),
  truncatedTail: read.truncatedTail,
  files: [...read.files],
});

export function readJournal(root: string): JournalRead {
  const dir = journalDir(root);
  const candidates = [...segmentFiles(root), join(dir, ACTIVE)];
  const sig = candidates.map((file) => `${file}:${fileStamp(file)}`).join('|');
  const cacheKey = `${resolve(root)}|${dir}`;
  const cached = journalReadCache.get(cacheKey);
  if (cached && cached.sig === sig) return cloneRead(cached.read);
  const entries: JournalRow[] = [];
  const errors: JournalRead['errors'] = [];
  const files: string[] = [];
  let truncatedTail = false;
  for (const file of candidates) {
    if (!existsSync(file)) continue;
    files.push(file);
    const isActive = file.endsWith(ACTIVE) && !file.includes(SEGMENTS);
    const part = readJournalFileCached(file, isActive);
    for (const row of part.entries) entries.push(row);
    for (const err of part.errors) errors.push(err);
    if (part.truncated) truncatedTail = true;
  }
  const read: JournalRead = {
    entries: entries.map(cloneRow),
    errors: errors.map((e) => ({ ...e })),
    truncatedTail,
    files: [...files],
  };
  if (!journalReadCache.has(cacheKey) && journalReadCache.size >= JOURNAL_READ_CACHE_LIMIT) {
    const oldest = journalReadCache.keys().next().value as string | undefined;
    if (oldest != null) journalReadCache.delete(oldest);
  }
  journalReadCache.set(cacheKey, { sig, read });
  return { entries: entries.map(cloneRow), errors: errors.map((e) => ({ ...e })), truncatedTail, files: [...files] };
}

/** Backwards-compatible accessor: the rows, as before. */
export function journalEntries(root: string): JournalRow[] {
  return readJournal(root).entries;
}

/**
 * Visit journal rows newest-first without parsing sealed history that is not
 * needed. `visit` may return false to stop early. Unreadable files or malformed
 * lines are skipped here just as callers like preImages historically ignored
 * journal read errors; chain verification still belongs to readJournal/audit.
 */
export function scanJournalRowsReverse(root: string, visit: (row: JournalRow) => boolean | void): void {
  const files = [join(journalDir(root), ACTIVE), ...segmentFiles(root).reverse()];
  for (const file of files) {
    if (!existsSync(file)) continue;
    let raw: string;
    try {
      raw = readFileSync(file, 'utf8');
    } catch {
      continue;
    }
    const lines = raw.split('\n');
    for (let i = lines.length - 1; i >= 0; i -= 1) {
      const text = lines[i];
      if (!text) continue;
      let parsed: unknown;
      try {
        parsed = JSON.parse(text);
      } catch {
        continue;
      }
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) continue;
      if (visit(parsed as JournalRow) === false) return;
    }
  }
}

const headCache = new Map<string, { sig: string; head: JournalHead | null }>();
const HEAD_CACHE_LIMIT = 64;

export function readHead(root: string): JournalHead | null {
  const dir = journalDir(root);
  const file = join(dir, HEAD);
  const key = `${resolve(root)}|${dir}`;
  const sig = fileStamp(file);
  const cached = headCache.get(key);
  if (cached && cached.sig === sig) {
    return cached.head ? { ...cached.head } : null;
  }
  let head: JournalHead | null = null;
  try {
    const raw = JSON.parse(readFileSync(file, 'utf8'));
    if (raw && typeof raw === 'object') {
      head = {
        version: 1,
        active: Number(raw.active) || 0,
        entries: Number(raw.entries) || 0,
        hash: String(raw.hash ?? ''),
      };
    }
  } catch {
    head = null;
  }
  if (headCache.size >= HEAD_CACHE_LIMIT && !headCache.has(key)) {
    const oldest = headCache.keys().next().value;
    if (oldest !== undefined) headCache.delete(oldest);
  }
  headCache.set(key, { sig, head });
  return head ? { ...head } : null;
}

function writeHead(root: string, head: JournalHead): void {
  const dir = journalDir(root);
  const file = join(dir, HEAD);
  const tmp = `${file}.tmp`;
  writeDurable(tmp, `${JSON.stringify(head)}\n`);
  renameSync(tmp, file);
  const key = `${resolve(root)}|${dir}`;
  if (headCache.size >= HEAD_CACHE_LIMIT && !headCache.has(key)) {
    const oldest = headCache.keys().next().value;
    if (oldest !== undefined) headCache.delete(oldest);
  }
  headCache.set(key, { sig: fileStamp(file), head: { ...head } });
  // The rename itself must be durable too, or a crash can lose the pointer while
  // keeping the pointer's temp file.
  try {
    const dirFd = openSync(dir, 'r');
    try { fsyncSync(dirFd); } finally { closeSync(dirFd); }
  } catch { /* directory fsync is best-effort on some platforms */ }
}

/** Seal the active file into `segments/` and start a new one. */
function rotate(root: string): void {
  const dir = segmentsDir(root);
  mkdirSync(dir, { recursive: true });
  const existing = segmentFiles(root).length;
  renameSync(join(journalDir(root), ACTIVE), join(dir, `${String(existing + 1).padStart(4, '0')}.jsonl`));
}

let journalTmpSeq = 0;

function lastByte(file: string): number | null {
  try {
    const st = statSync(file);
    if (st.size <= 0) return null;
    const fd = openSync(file, 'r');
    try {
      const buf = Buffer.alloc(1);
      const n = readSync(fd, buf, 0, 1, st.size - 1);
      return n === 1 ? buf[0]! : null;
    } finally {
      closeSync(fd);
    }
  } catch {
    return null;
  }
}

/** Drop a crash-torn final line; it was never acknowledged. */
function dropTornTail(file: string): boolean {
  const end = lastByte(file);
  if (end === null || end === 0x0a) return false;
  // Only fall back to a full read when the active file lacks its trailing newline.
  let raw: string;
  try {
    raw = readFileSync(file, 'utf8');
  } catch {
    return false;
  }
  if (!raw || raw.endsWith('\n')) return false;
  const idx = raw.lastIndexOf('\n');
  const last = idx >= 0 ? raw.slice(idx + 1) : raw;
  try {
    JSON.parse(last);
    return false; // complete row, only the newline is missing
  } catch {
    /* torn */
  }
  const kept = idx >= 0 ? raw.slice(0, idx + 1) : '';
  const tmp = `${file}.${process.pid}.${(++journalTmpSeq).toString(36)}.tmp`;
  writeDurable(tmp, kept);
  renameSync(tmp, file);
  try { record('journal.torn_tail_dropped'); } catch { /* metrics must not block recovery */ }
  return true;
}

/** A complete final row without its newline must not be concatenated onto. */
function ensureTrailingNewline(file: string): void {
  const end = lastByte(file);
  if (end !== null && end !== 0x0a) appendDurable(file, '\n');
}

/** Rebuild the chain head from the files themselves. Null if any row is unverifiable. */
function recoverHeadFromFiles(root: string): JournalHead | null {
  const dir = journalDir(root);
  const activeFile = join(dir, ACTIVE);
  const files = [...segmentFiles(root), activeFile];
  let prev = '';
  let entries = 0;
  let active = 0;
  for (const file of files) {
    if (!existsSync(file)) continue;
    let raw: string;
    try {
      raw = readFileSync(file, 'utf8');
    } catch {
      return null;
    }
    if (raw === '') {
      if (file === activeFile) active = 0;
      continue;
    }
    const lines = raw.split('\n');
    const last = lines.length - 1;
    let rows = 0;
    for (let i = 0; i < lines.length; i += 1) {
      const text = lines[i]!;
      if (!text) {
        if (i === last && raw.endsWith('\n')) continue;
        return null;
      }
      let row: Record<string, unknown>;
      try {
        row = JSON.parse(text) as Record<string, unknown>;
      } catch {
        // A crash-torn final line was never acknowledged; it is not part of the chain.
        if (i === last && !raw.endsWith('\n')) break;
        return null;
      }
      if (!row || typeof row !== 'object' || Array.isArray(row)) return null;
      const { hash, ...body } = row;
      const expect = createHash('sha256').update(prev + JSON.stringify(body)).digest('hex');
      if (hash !== expect) return null;
      prev = String(hash);
      rows += 1;
    }
    entries += rows;
    if (file === activeFile) active = rows;
  }
  return { version: 1, active, entries, hash: prev };
}

function reconcileHead(root: string, expected?: string): JournalHead | null {
  const recovered = recoverHeadFromFiles(root);
  if (!recovered) return null;
  if (expected && recovered.hash !== expected) return null;
  return recovered;
}

/**
 * Append one row to the hash chain.
 *
 * @param prevHash the chain head before this row
 * @returns the new chain head
 */
export function appendJournal(root: string, entry: Record<string, unknown>, prevHash = ''): string {
  const dir = journalDir(root);
  mkdirSync(dir, { recursive: true });
  const activeFile = join(dir, ACTIVE);
  // A crash can leave a torn final line. It was never acknowledged, so drop it;
  // a complete final row without its newline gets the newline instead of being
  // concatenated onto by the next append.
  dropTornTail(activeFile);
  ensureTrailingNewline(activeFile);
  let head: JournalHead = readHead(root) ?? { version: 1, active: 0, entries: 0, hash: '' };
  let actualPrev = head.hash || '';
  // Never start a fresh chain on top of rows that already exist.
  if (!actualPrev && journalExists(root)) {
    const recovered = recoverHeadFromFiles(root);
    if (!recovered) {
      throw new Error('journal append invariant failed: head is missing and the journal cannot be verified');
    }
    head = recovered;
    actualPrev = recovered.hash;
    try { record('journal.head_recovered'); } catch { /* metrics must not block recovery */ }
  }
  if (!actualPrev && head.entries > 0) {
    throw new Error('journal append invariant failed: head has entries but no chain hash');
  }
  if (actualPrev && head.entries === 0) {
    throw new Error('journal append invariant failed: head has a chain hash but no entries');
  }
  if (head.entries > 0 && !journalExists(root)) {
    throw new Error('journal append invariant failed: head records rows but no journal files exist');
  }
  if (prevHash && actualPrev && prevHash !== actualPrev) {
    const recovered = reconcileHead(root, prevHash);
    if (!recovered) {
      throw new Error(`journal append invariant failed: prevHash ${prevHash.slice(0, 12)} does not match recorded head ${actualPrev.slice(0, 12)}`);
    }
    head = recovered;
    actualPrev = recovered.hash;
    try { record('journal.head_reconciled'); } catch { /* metrics must not block recovery */ }
  }
  if (prevHash && !actualPrev && head.entries > 0) {
    throw new Error('journal append invariant failed: head has entries but no chain hash');
  }
  if (head.hash) {
    if (existsSync(activeFile)) {
      let tailHash = '';
      try {
        const st = statSync(activeFile);
        if (st.size > 0) {
          const fd = openSync(activeFile, 'r');
          try {
            const len = Math.min(512, st.size);
            const buf = Buffer.alloc(len);
            readSync(fd, buf, 0, len, st.size - len);
            const text = buf.toString('utf8');
            const m = /"hash":"([0-9a-f]{64})"\}\s*$/.exec(text);
            tailHash = m?.[1] ?? '';
          } finally {
            closeSync(fd);
          }
        }
      } catch (err) {
        throw new Error(`journal append invariant failed: cannot verify active tail (${(err as Error).message})`);
      }
      if (tailHash !== head.hash) {
        const recovered = reconcileHead(root, tailHash);
        if (!recovered) {
          throw new Error(`journal append invariant failed: active tail hash ${tailHash.slice(0, 12) || '(missing)'} does not match recorded head ${head.hash.slice(0, 12)}`);
        }
        const callerWasStale = !prevHash || prevHash === head.hash;
        if (!callerWasStale && prevHash !== recovered.hash) {
          throw new Error('journal append invariant failed: caller prevHash does not match recovered chain');
        }
        head = recovered;
        actualPrev = recovered.hash;
        if (callerWasStale) prevHash = recovered.hash;
        try { record('journal.head_reconciled_after_append'); } catch { /* best effort */ }
      }
    } else if (head.active > 0) {
      const recovered = reconcileHead(root, head.hash);
      if (!recovered) {
        throw new Error(`journal append invariant failed: active segment missing for head active=${head.active}`);
      }
      head = { ...recovered, active: 0 };
      writeHead(root, head);
      try { record('journal.head_reconciled_after_rotate'); } catch { /* best effort */ }
    }
  }
  const previousHead = head.hash;
  const effectivePrev = prevHash || actualPrev;
  const body = { ...entry, prev: effectivePrev };
  const hash = createHash('sha256').update(effectivePrev + JSON.stringify(body)).digest('hex');
  appendDurable(activeFile, `${JSON.stringify({ ...body, hash })}\n`);
  const next: JournalHead = {
    version: 1,
    active: head.active + 1,
    entries: head.entries + 1,
    hash,
  };
  writeHead(root, next);
  updatePathIndex(root, { ...entry, hash }, hash, previousHead);
  if (next.active >= segmentRows()) {
    rotate(root);
    writeHead(root, { ...next, active: 0 });
  }
  try { writeJournalEcc(root); } catch { /* parity metadata is best-effort on append; audit --repair reports absence */ }
  return hash;
}

/** Where the chain stands, from the head file (O(1)). */
export function chainHead(root: string): string {
  return readHead(root)?.hash ?? '';
}

export interface AuditResult {
  ok: boolean;
  entries: number;
  at?: number;
  expected?: string;
  found?: string | null;
  head?: string;
  /** Read errors: the journal exists but parts of it could not be parsed. */
  errors?: Array<{ file: string; line: number; reason: string }>;
  /** The active file's last line was a torn write. */
  truncatedTail?: boolean;
  /** The head file disagreed with the rows themselves. */
  headMismatch?: { recorded: string; actual: string } | null;
}

/** Walk the journal and check every link in the hash chain. */
export function auditJournal(root: string, preloaded?: JournalRead): AuditResult {
  const read = preloaded ?? readJournal(root);
  if (read.errors.length) {
    // A journal we cannot fully read is not a journal that verifies. Reporting
    // `ok: true` for the rows that happened to parse is the failure mode this
    // function exists to prevent.
    return {
      ok: false,
      entries: read.entries.length,
      errors: read.errors,
      at: read.errors[0].line ? read.errors[0].line - 1 : undefined,
      truncatedTail: read.truncatedTail,
    };
  }
  let prev = '';
  for (let i = 0; i < read.entries.length; i += 1) {
    const { hash, ...body } = read.entries[i] as Record<string, unknown> & { hash?: string };
    const expect = createHash('sha256').update(prev + JSON.stringify(body)).digest('hex');
    if (hash !== expect) {
      return {
        ok: false,
        entries: read.entries.length,
        at: i,
        expected: expect,
        found: hash || null,
        truncatedTail: read.truncatedTail,
      };
    }
    if (typeof body.opsBlob === 'string') {
      const blob = readJournalOpsBlob(root, body.opsBlob);
      if (!blob.ok) {
        return {
          ok: false,
          entries: read.entries.length,
          at: i,
          errors: [{ file: join(journalDir(root), OPS_DIR, body.opsBlob), line: 0, reason: blob.reason }],
          truncatedTail: read.truncatedTail,
        };
      }
    }
    prev = hash;
  }
  const recorded = readHead(root);
  const headMismatch = recorded && recorded.hash && recorded.hash !== prev
    ? { recorded: recorded.hash, actual: prev }
    : null;
  return {
    ok: !headMismatch,
    entries: read.entries.length,
    head: prev,
    ...(headMismatch ? { headMismatch } : {}),
    ...(read.truncatedTail ? { truncatedTail: true } : {}),
  };
}

/** Stat signature of one file, or `absent` when it does not exist. */
function fileStamp(file: string): string {
  try {
    const s = statSync(file);
    return `${s.dev}:${s.ino}:${s.size}:${s.mtimeMs}:${s.ctimeMs}`;
  } catch {
    return 'absent';
  }
}

/**
 * Cheap change detector for everything a journal scan depends on: the active
 * file, sealed segments, and the transaction-state sidecar. Used by callers
 * that cache derived scans (preImages); content is still re-read whenever any
 * of these files changes.
 */
export function journalSignature(root: string): string {
  const dir = journalDir(root);
  const files = [
    ...segmentFiles(root),
    join(dir, ACTIVE),
    join(dir, 'txns.jsonl'),
  ];
  return files.map((file) => `${file}:${fileStamp(file)}`).join('|');
}

/**
 * The transaction that already applied this ops hash, from the small side index.
 *
 * Reading `idem.jsonl` costs a fraction of re-reading every journal row (whose
 * payloads carry whole patches) and is what keeps a retried patch cheap. Its
 * parsed map is cached by file signature, so repeated lookups do not re-read or
 * re-parse the growing index.
 */
interface IdemCacheEntry {
  dev: number;
  ino: number;
  size: number;
  mtimeMs: number;
  map: Map<string, { txn: string; seq: number }>;
  seq: number;
}
const idemCache = new Map<string, IdemCacheEntry>();
const IDEM_CACHE_LIMIT = 16;

function parseIdemText(
  text: string,
  map: Map<string, { txn: string; seq: number }>,
  startSeq: number,
): number {
  let seq = startSeq;
  for (const line of text.split('\n')) {
    if (!line) continue;
    const current = seq;
    seq += 1;
    try {
      const row = JSON.parse(line);
      if (row && typeof row.idem === 'string') {
        map.set(row.idem, { txn: String(row.txn ?? ''), seq: current });
      }
    } catch {
      // A damaged index line only costs a miss; replay falls back to the journal.
    }
  }
  return seq;
}

export function lookupIdem(root: string, idem: string): { txn: string; seq: number } | null {
  if (!idem) return null;
  const file = join(journalDir(root), IDEM);
  let st: ReturnType<typeof statSync>;
  try {
    st = statSync(file);
  } catch {
    return null;
  }
  let cached = idemCache.get(root);
  if (cached && (cached.dev !== st.dev || cached.ino !== st.ino || cached.size > st.size || cached.mtimeMs === st.mtimeMs && cached.size !== st.size)) {
    idemCache.delete(root);
    cached = undefined;
  }
  if (!cached) {
    let raw: string;
    try {
      raw = readFileSync(file, 'utf8');
    } catch {
      return null;
    }
    const map = new Map<string, { txn: string; seq: number }>();
    const seq = parseIdemText(raw, map, 0);
    cached = { dev: st.dev, ino: st.ino, size: st.size, mtimeMs: st.mtimeMs, map, seq };
    if (!idemCache.has(root) && idemCache.size >= IDEM_CACHE_LIMIT) {
      const oldest = idemCache.keys().next().value as string | undefined;
      if (oldest != null) idemCache.delete(oldest);
    }
    idemCache.set(root, cached);
    return cached.map.get(idem) ?? null;
  }
  if (st.size > cached.size) {
    // Append-only growth: read only the new tail and update the map.
    try {
      const fd = openSync(file, 'r');
      try {
        const len = st.size - cached.size;
        const buf = Buffer.alloc(len);
        const n = readSync(fd, buf, 0, len, cached.size);
        const tail = buf.toString('utf8', 0, n);
        cached.seq = parseIdemText(tail, cached.map, cached.seq);
      } finally {
        closeSync(fd);
      }
      cached.size = st.size;
      cached.mtimeMs = st.mtimeMs;
    } catch {
      idemCache.delete(root);
      return lookupIdem(root, idem);
    }
  }
  return cached.map.get(idem) ?? null;
}

/** Record an idem -> txn mapping in the side index. */
export function recordIdem(root: string, idem: string, txn: string): void {
  if (!idem) return;
  const dir = journalDir(root);
  mkdirSync(dir, { recursive: true });
  const file = join(dir, IDEM);
  appendDurable(file, `${JSON.stringify({ idem, txn, at: new Date().toISOString() })}\n`);
  const cached = idemCache.get(root);
  if (cached) {
    try {
      const st = statSync(file);
      if (cached.dev === st.dev && cached.ino === st.ino && st.size > cached.size) {
        cached.map.set(idem, { txn, seq: cached.seq });
        cached.seq += 1;
        cached.size = st.size;
        cached.mtimeMs = st.mtimeMs;
        return;
      }
    } catch { /* fall through to invalidation */ }
  }
  idemCache.delete(root);
}

/** Total rows recorded, without parsing them (the head file, else a read). */
export function journalRowCount(root: string): number {
  const head = readHead(root);
  if (head) return head.entries;
  return readJournal(root).entries.length;
}

/** Whether the journal directory exists at all. */
export function journalExists(root: string): boolean {
  return existsSync(join(journalDir(root), ACTIVE)) || segmentFiles(root).length > 0;
}

/** Size of the active journal file in bytes, for diagnostics. */
export function activeJournalBytes(root: string): number {
  try {
    return statSync(join(journalDir(root), ACTIVE)).size;
  } catch {
    return 0;
  }
}
