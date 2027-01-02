// Journal stripe parity metadata and repair.
//
// Rows are grouped into stripes of K=8 lines; M=2 RS parity shards are stored
// in `.thaum/journal-ecc.json` together with each row's SHA-256. Any up to two
// damaged/missing rows per stripe can then be recovered exactly; more than two
// fails closed and reports which stripes could not be repaired.

import { createHash } from 'node:crypto';
import {
  existsSync, readFileSync, readdirSync, renameSync, writeFileSync, mkdirSync,
  openSync, fsyncSync, closeSync, unlinkSync,
} from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { config } from './config.js';
import { encodeStripe, decodeStripeErasures } from './rs.js';

const K = 8;
const M = 2;
const ECC = 'journal-ecc.json';
const ACTIVE = 'journal.jsonl';
const SEGMENTS = 'segments';
let tmpSeq = 0;

function writeDurableFile(file: string, text: string): void {
  const tmp = `${file}.${process.pid}.${(++tmpSeq).toString(36)}.tmp`;
  try {
    const fd = openSync(tmp, 'w');
    try {
      writeFileSync(fd, text);
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
    renameSync(tmp, file);
    try {
      const dirFd = openSync(dirname(file), 'r');
      try { fsyncSync(dirFd); } finally { closeSync(dirFd); }
    } catch { /* directory fsync is best effort on some platforms */ }
  } catch (err) {
    try { unlinkSync(tmp); } catch { /* temp already gone */ }
    throw err;
  }
}

export interface EccStripe {
  lengths: number[];
  shardLen: number;
  lineHashes: string[];
  parity: string[];
  endsWithNewline: boolean;
}

export interface EccFile {
  stripes: EccStripe[];
}

export interface JournalEcc {
  version: 1;
  k: number;
  m: number;
  files: Record<string, EccFile>;
}

export interface RepairResult {
  ok: boolean;
  repaired: number;
  files: string[];
  errors: string[];
  before: { ok: boolean; entries: number; errors: number };
  after: { ok: boolean; entries: number; errors: number };
}

function dirOf(root: string): string {
  return config.journalDir ? resolve(root, config.journalDir) : join(root, '.thaum');
}

function eccPath(root: string): string {
  return join(dirOf(root), ECC);
}

function sha256Line(line: string): string {
  return createHash('sha256').update(line).digest('hex');
}

function listJournalFiles(root: string): string[] {
  const dir = dirOf(root);
  const files: string[] = [];
  const seg = join(dir, SEGMENTS);
  if (existsSync(seg)) {
    try {
      const names = readdirSync(seg)
        .filter((x) => /^\d+\.jsonl$/.test(x))
        .sort((a, b) => Number(a.replace(/\.jsonl$/, '')) - Number(b.replace(/\.jsonl$/, '')));
      for (const f of names) files.push(`${SEGMENTS}/${f}`);
    } catch { /* unreadable segments reported by audit */ }
  }
  if (existsSync(join(dir, ACTIVE))) files.push(ACTIVE);
  return files;
}

function rawLines(text: string): { lines: string[]; endsWithNewline: boolean } {
  const endsWithNewline = text.endsWith('\n');
  const lines = text.split('\n');
  if (endsWithNewline) lines.pop();
  return { lines, endsWithNewline };
}

function encodeFile(text: string): EccFile {
  const { lines, endsWithNewline } = rawLines(text);
  const stripes: EccStripe[] = [];
  for (let start = 0; start < lines.length; start += K) {
    const chunk = lines.slice(start, start + K);
    const bytes = chunk.map((l) => Buffer.from(l, 'utf8'));
    const shardLen = Math.max(1, ...bytes.map((b) => b.length));
    const padded = bytes.map((b) => {
      const out = new Uint8Array(shardLen);
      out.set(b);
      return out;
    });
    while (padded.length < K) padded.push(new Uint8Array(shardLen));
    const { parity } = encodeStripe(padded, M);
    stripes.push({
      lengths: chunk.map((l) => Buffer.byteLength(l, 'utf8')),
      shardLen,
      lineHashes: chunk.map(sha256Line),
      parity: parity.map((p) => Buffer.from(p).toString('hex')),
      endsWithNewline,
    });
  }
  return { stripes };
}

export function writeJournalEcc(root: string): void {
  const dir = dirOf(root);
  if (!existsSync(dir)) return;
  const existing = readJournalEcc(root);
  const current = listJournalFiles(root);
  const currentSet = new Set(current);
  const merged: Record<string, EccFile> = {};
  // Keep metadata only for files that still exist. A rotated-away active file
  // must not make repair report a missing journal.
  for (const [rel, meta] of Object.entries(existing?.files || {})) {
    if (currentSet.has(rel)) merged[rel] = meta;
  }
  // Sealed segments are immutable: reuse their metadata. Only the active file
  // (and a segment sealed since the last write) needs re-encoding.
  for (const rel of current) {
    if (rel !== ACTIVE && merged[rel]) continue;
    try {
      const text = readFileSync(join(dir, rel), 'utf8');
      merged[rel] = encodeFile(text);
    } catch {
      /* keep old metadata if the file is unreadable; audit reports the file */
    }
  }
  const out: JournalEcc = { version: 1, k: K, m: M, files: merged };
  mkdirSync(dir, { recursive: true });
  writeDurableFile(eccPath(root), `${JSON.stringify(out)}\n`);
}

export function readJournalEcc(root: string): JournalEcc | null {
  try {
    const raw = JSON.parse(readFileSync(eccPath(root), 'utf8'));
    if (!raw || raw.version !== 1 || typeof raw.files !== 'object') return null;
    return raw as JournalEcc;
  } catch {
    return null;
  }
}

function verifyChainRows(
  lines: readonly string[],
  startPrev = '',
): { ok: boolean; prev: string } {
  let prev = startPrev;
  for (const line of lines) {
    let row: Record<string, unknown>;
    try { row = JSON.parse(line) as Record<string, unknown>; } catch { return { ok: false, prev }; }
    if (!row || typeof row !== 'object' || Array.isArray(row)) return { ok: false, prev };
    const { hash, ...body } = row;
    const expect = createHash('sha256').update(prev + JSON.stringify(body)).digest('hex');
    if (hash !== expect) return { ok: false, prev };
    prev = String(hash);
  }
  return { ok: true, prev };
}

function repairFile(text: string, meta: EccFile): { repaired: boolean; text: string; errors: string[]; recovered: number } {
  const { lines, endsWithNewline } = rawLines(text);
  const errors: string[] = [];
  let recovered = 0;
  let changed = false;
  const outLines = [...lines];
  for (let s = 0; s < meta.stripes.length; s += 1) {
    const stripe = meta.stripes[s]!;
    const start = s * K;
    const count = stripe.lineHashes.length;
    const bad: number[] = [];
    for (let i = 0; i < count; i += 1) {
      const line = outLines[start + i];
      if (line === undefined || sha256Line(line) !== stripe.lineHashes[i]) bad.push(i);
    }
    if (!bad.length) continue;
    if (bad.length > M) {
      errors.push(`stripe ${s}: ${bad.length} damaged row${bad.length === 1 ? '' : 's'} > ${M} parity shards`);
      continue;
    }
    if (stripe.parity.length < bad.length) {
      errors.push(`stripe ${s}: ${stripe.parity.length} parity shard${stripe.parity.length === 1 ? '' : 's'} cannot cover ${bad.length} damaged row${bad.length === 1 ? '' : 's'}`);
      continue;
    }
    const expectedHexLen = stripe.shardLen * 2;
    const malformed = stripe.parity.some((hex) => typeof hex !== 'string'
      || hex.length !== expectedHexLen || !/^[0-9a-fA-F]*$/.test(hex));
    if (malformed) {
      errors.push(`stripe ${s}: malformed parity encoding`);
      continue;
    }
    const shards: Array<Uint8Array | null> = [];
    for (let i = 0; i < count; i += 1) {
      const line = outLines[start + i];
      if (line === undefined || sha256Line(line) !== stripe.lineHashes[i]) { shards.push(null); continue; }
      const buf = Buffer.from(line, 'utf8');
      const padded = new Uint8Array(stripe.shardLen);
      padded.set(buf);
      shards.push(padded);
    }
    const parity = stripe.parity.map((hex) => new Uint8Array(Buffer.from(hex, 'hex')));
    let solved: Uint8Array[] | null;
    try {
      solved = decodeStripeErasures(shards, parity, bad);
    } catch (err) {
      errors.push(`stripe ${s}: RS erasure decode failed (${(err as Error).message})`);
      continue;
    }
    if (!solved) { errors.push(`stripe ${s}: RS erasure decode failed`); continue; }
    for (const i of bad) {
      const buf = Buffer.from(solved[i]!.slice(0, stripe.lengths[i] ?? 0));
      const line = buf.toString('utf8');
      if (sha256Line(line) !== stripe.lineHashes[i]) {
        errors.push(`stripe ${s} row ${i}: recovered bytes do not match stored hash`);
        continue;
      }
      outLines[start + i] = line;
      recovered += 1;
      changed = true;
    }
  }
  if (errors.length || !changed) return { repaired: false, text, errors, recovered };
  const next = outLines.join('\n') + ((endsWithNewline || meta.stripes.some((s) => s.endsWithNewline)) ? '\n' : '');
  return { repaired: true, text: next, errors: [], recovered };
}

/**
 * Repair damaged journal rows using the sidecar parity. Fails closed: a stripe
 * with more than M bad rows or a parity mismatch leaves that file untouched
 * and reports the error; never deletes or rewrites good rows.
 */
export function repairJournalWithEcc(root: string): RepairResult {
  const dir = dirOf(root);
  const before = readJournalAudit(root);
  const ecc = readJournalEcc(root);
  const errors: string[] = [];
  const repairedFiles: string[] = [];
  let repaired = 0;
  if (!ecc) {
    return {
      ok: false, repaired: 0, files: [], errors: ['no journal ECC metadata; cannot repair'],
      before, after: before,
    };
  }
  for (const [rel, meta] of Object.entries(ecc.files)) {
    const file = join(dir, rel);
    if (!existsSync(file)) { errors.push(`${rel}: journal file is missing`); continue; }
    let text: string;
    try { text = readFileSync(file, 'utf8'); } catch (err) { errors.push(`${rel}: unreadable (${(err as Error).message})`); continue; }
    const result = repairFile(text, meta);
    errors.push(...result.errors.map((e) => `${rel}: ${e}`));
    if (result.repaired) {
      const tmp = `${file}.repair.tmp`;
      writeFileSync(tmp, result.text);
      renameSync(tmp, file);
      repairedFiles.push(rel);
      repaired += result.recovered;
    }
  }
  if (!errors.length && repairedFiles.length) {
    // Reconcile the head file from repaired rows when it disagrees.
    try { reconcileHead(root); } catch { /* head is checked by audit after repair */ }
    writeJournalEcc(root);
  }
  const after = readJournalAudit(root);
  return {
    ok: after.ok && errors.length === 0,
    repaired,
    files: repairedFiles,
    errors,
    before,
    after,
  };
}

function readJournalAudit(root: string): { ok: boolean; entries: number; errors: number } {
  let entries = 0;
  let errors = 0;
  let prev = '';
  for (const rel of listJournalFiles(root)) {
    try {
      const { lines } = rawLines(readFileSync(join(dirOf(root), rel), 'utf8'));
      entries += lines.length;
      const result = verifyChainRows(lines, prev);
      if (!result.ok) errors += 1;
      prev = result.prev;
    } catch {
      errors += 1;
      break; // the chain cannot be continued past an unreadable file
    }
  }
  return { ok: errors === 0, entries, errors };
}

function reconcileHead(root: string): void {
  const dir = dirOf(root);
  const rows: Array<Record<string, any>> = [];
  for (const rel of listJournalFiles(root)) {
    try {
      const { lines } = rawLines(readFileSync(join(dir, rel), 'utf8'));
      for (const line of lines) {
        try {
          const row = JSON.parse(line);
          if (row && typeof row === 'object') rows.push(row);
        } catch { /* audit will report */ }
      }
    } catch { /* audit will report */ }
  }
  const activeFile = join(dir, ACTIVE);
  let active = 0;
  if (existsSync(activeFile)) {
    try { active = rawLines(readFileSync(activeFile, 'utf8')).lines.length; } catch { active = 0; }
  }
  const hash = rows.length ? String(rows[rows.length - 1]!.hash ?? '') : '';
  writeDurableFile(join(dir, 'head.json'), `${JSON.stringify({ version: 1, active, entries: rows.length, hash })}\n`);
}
