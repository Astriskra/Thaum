// Read-only views over the hash-chained transaction journal.
//
// Changelog entries are templated from journal rows only (timestamp, actor,
// request, txn, paths); diffstat is counted from the recorded operations and
// hunk changes. Nothing is inferred from the working tree.

import { createHash } from 'node:crypto';
import { readJournal, type JournalRow } from './journal.js';

function sha256(data: string): string {
  return createHash('sha256').update(data).digest('hex');
}

export interface ChangelogEntry {
  txn: string;
  at: string;
  actor: string;
  request: string;
  paths: string[];
  actions: string[];
  rows: number;
  summary: string;
}

export interface JournalChangelogResult {
  ok: boolean;
  entries: ChangelogEntry[];
  text: string;
  errors: string[];
}

export interface DiffstatFile {
  path: string;
  transactions: number;
  ops: number;
  updates: number;
  creates: number;
  deletes: number;
  moves: number;
  additions: number;
  deletions: number;
}

export interface JournalDiffstatResult {
  ok: boolean;
  files: DiffstatFile[];
  totals: { transactions: number; ops: number; additions: number; deletions: number };
  text: string;
  errors: string[];
}

function rowActions(row: JournalRow): string[] {
  const out: string[] = [];
  const add = (v: unknown) => {
    const s = String(v ?? '').trim();
    if (s && !out.includes(s)) out.push(s);
  };
  add(row.op);
  const ops = Array.isArray(row.ops) ? row.ops : [];
  for (const op of ops) add(op?.kind);
  return out;
}

function rowPaths(row: JournalRow): string[] {
  const out: string[] = [];
  const add = (v: unknown) => {
    const s = String(v ?? '').normalize('NFC').replace(/\\/g, '/').replace(/^\.\//, '').trim();
    if (s && !out.includes(s)) out.push(s);
  };
  add(row.path);
  add(row.from);
  add(row.to);
  const ops = Array.isArray(row.ops) ? row.ops : [];
  for (const op of ops) {
    add(op?.path);
    add(op?.from);
    add(op?.to);
  }
  return out;
}

function readRows(root: string): { ok: boolean; rows: JournalRow[]; errors: string[] } {
  try {
    const read = readJournal(root);
    const errors = read.errors.map((e) => `${e.file}:${e.line}: ${e.reason}`);
    return { ok: errors.length === 0, rows: read.entries, errors };
  } catch (err) {
    return { ok: false, rows: [], errors: [`journal unreadable: ${(err as Error).message}`] };
  }
}

/** Changelog built exclusively from journaled facts. */
export function journalChangelog(root: string): JournalChangelogResult {
  const read = readRows(root);
  const groups = new Map<string, JournalRow[]>();
  for (const row of read.rows) {
    const txn = String(row.txn ?? 'uncommitted');
    const list = groups.get(txn) || [];
    list.push(row);
    groups.set(txn, list);
  }
  const entries: ChangelogEntry[] = [];
  for (const [txn, rows] of groups) {
    const first = rows[0]!;
    const paths: string[] = [];
    const actions: string[] = [];
    for (const row of rows) {
      for (const p of rowPaths(row)) if (!paths.includes(p)) paths.push(p);
      for (const a of rowActions(row)) if (!actions.includes(a)) actions.push(a);
    }
    const at = String(first.at ?? '');
    const actor = String(first.actor ?? '').trim() || 'unknown';
    const request = String(first.request ?? '').trim();
    const summary = `- ${at || '(no time)'} [${txn}] ${actor}${request ? ` ${request}` : ''}: `
      + `${paths.length ? paths.join(', ') : '(no path)'}${actions.length ? ` (${actions.join('/')})` : ''}`;
    entries.push({ txn, at, actor, request, paths, actions, rows: rows.length, summary });
  }
  return {
    ok: read.ok,
    entries,
    text: entries.length ? entries.map((e) => e.summary).join('\n') : '(journal has no transactions)',
    errors: read.errors,
  };
}

function opStats(op: Record<string, any>): { additions: number; deletions: number; kind: string; paths: string[] } {
  const kind = String(op?.kind ?? '');
  const paths: string[] = [];
  const addPath = (v: unknown) => {
    const s = String(v ?? '').normalize('NFC').replace(/\\/g, '/').replace(/^\.\//, '');
    if (s && !paths.includes(s)) paths.push(s);
  };
  if (kind === 'move') { addPath(op.from); addPath(op.to); } else addPath(op.path);
  let additions = 0;
  let deletions = 0;
  if (kind === 'add' || kind === 'write') {
    const content = String(op?.content ?? '');
    additions = content ? content.split('\n').length : 0;
  } else if (kind === 'delete') {
    const content = String(op?.content ?? '');
    deletions = content ? content.split('\n').length : 0;
  } else if (kind === 'update' && Array.isArray(op?.hunks)) {
    for (const hunk of op.hunks) {
      for (const c of Array.isArray(hunk?.changes) ? hunk.changes : []) {
        if (c?.type === 'add') additions += 1;
        else if (c?.type === 'del') deletions += 1;
      }
    }
  }
  return { additions, deletions, kind, paths };
}

/** Per-file change counts derived from the recorded operations. */
export function journalDiffstat(root: string): JournalDiffstatResult {
  const read = readRows(root);
  const files = new Map<string, DiffstatFile>();
  const txns = new Set<string>();
  let totalOps = 0;
  let totalAdd = 0;
  let totalDel = 0;
  const fileFor = (path: string): DiffstatFile => {
    let entry = files.get(path);
    if (!entry) {
      entry = {
        path, transactions: 0, ops: 0, updates: 0, creates: 0,
        deletes: 0, moves: 0, additions: 0, deletions: 0,
      };
      files.set(path, entry);
    }
    return entry;
  };
  for (const row of read.rows) {
    const txn = String(row.txn ?? 'uncommitted');
    if (txns.has(txn)) continue;
    txns.add(txn);
    const group = read.rows.filter((r) => String(r.txn ?? 'uncommitted') === txn);
    const first = group[0]!;
    const ops = Array.isArray(first.ops) && first.ops.length
      ? first.ops.map((op: any) => op as Record<string, any>)
      : group.map((r) => ({ kind: r.op, path: r.path }));
    const seenTxnPaths = new Set<string>();
    for (const op of ops) {
      totalOps += 1;
      const stats = opStats(op);
      totalAdd += stats.additions;
      totalDel += stats.deletions;
      for (const path of stats.paths) {
        const entry = fileFor(path);
        if (!seenTxnPaths.has(`${path}\u0000${stats.kind}`)) {
          entry.transactions += 1;
          seenTxnPaths.add(`${path}\u0000${stats.kind}`);
        }
        entry.ops += 1;
        if (stats.kind === 'update') entry.updates += 1;
        else if (stats.kind === 'add' || stats.kind === 'write') entry.creates += 1;
        else if (stats.kind === 'delete') entry.deletes += 1;
        else if (stats.kind === 'move') entry.moves += 1;
        entry.additions += stats.additions;
        entry.deletions += stats.deletions;
      }
    }
  }
  const list = [...files.values()].sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  const text = list.length
    ? list.map((f) => `${f.path}: +${f.additions} -${f.deletions} (${f.ops} op${f.ops === 1 ? '' : 's'}, ${f.transactions} txn${f.transactions === 1 ? '' : 's'})`).join('\n')
    : '(journal has no recorded operations)';
  return {
    ok: read.ok,
    files: list,
    totals: { transactions: txns.size, ops: totalOps, additions: totalAdd, deletions: totalDel },
    text,
    errors: read.errors,
  };
}

/** Transactions that touched one path, newest first, directly from journal rows. */
export function journalPathHistory(root: string, path: string): {
  ok: boolean;
  path: string;
  entries: Array<{ txn: string; at: string; actor: string; request: string; op: string; before: string; after: string; hash: string }>;
  errors: string[];
} {
  const target = String(path ?? '').normalize('NFC').replace(/\\/g, '/').replace(/^\.\//, '');
  const read = readRows(root);
  const entries = read.rows
    .filter((row) => rowPaths(row).includes(target))
    .map((row) => ({
      txn: String(row.txn ?? ''),
      at: String(row.at ?? ''),
      actor: String(row.actor ?? ''),
      request: String(row.request ?? ''),
      op: String(row.op ?? ''),
      before: String(row.before ?? row.inputHash ?? 'absent'),
      after: String(row.after ?? row.outputHash ?? 'absent'),
      hash: sha256(JSON.stringify(row)),
    }))
    .reverse();
  return { ok: read.ok, path: target, entries, errors: read.errors };
}
