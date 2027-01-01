// Pure line-interval patch algebra.
//
// Every answer here is derived from parsed operations and exact in-memory text
// application; nothing is inferred. A generated diff is a normal unified diff
// that can be parsed and anchored again, and post-image hashes are computed
// before any write so a caller can verify the prediction after applying.
//
// Bounds: line-diff DP is capped; larger inputs fall back to a valid
// delete-all/add-all hunk rather than spending unbounded time or memory.

import { createHash } from 'node:crypto';
import { parseAny } from './diff-parser.js';
import { normalizeText } from './normalize.js';
import { applyOpsToText } from './anchors.js';
import type { Op, Opts } from './types.js';

export interface PatchAlgebraOptions {
  /** Whitespace-insensitive patch identity (trim + collapse internal spaces). */
  ignoreWhitespace?: boolean;
  /** File path for generated unified diff headers. */
  path?: string;
  /** Forwarded to in-memory hunk application. */
  apply?: Opts;
}

export type PatchIdResult =
  | { ok: true; id: string; ops: number; paths: string[]; format: string }
  | { ok: false; reason: string };

export type PatchTextResult =
  | {
    ok: true;
    text: string;
    diff: string;
    sha256: string;
    additions: number;
    deletions: number;
    path: string;
  }
  | { ok: false; reason: string };

export type PatchInterdiffResult =
  | {
    ok: true;
    same: boolean;
    diff: string;
    additions: number;
    deletions: number;
    path: string;
    before: { sha256: string; bytes: number };
    after: { sha256: string; bytes: number };
  }
  | { ok: false; reason: string };

export interface PostImageFile {
  path: string;
  before: { exists: boolean; sha256: string | null; bytes: number };
  after: { exists: boolean; sha256: string | null; bytes: number };
  actions: string[];
  /** Present only when includeText is requested. */
  text?: string;
}

export type PostImagesResult =
  | { ok: true; files: PostImageFile[]; treeHash: string; ops: number }
  | { ok: false; reason: string; path?: string };

function sha256(data: string | Buffer): string {
  return createHash('sha256').update(data).digest('hex');
}

function normWs(text: string): string {
  return text.replace(/\s+/g, ' ').trim();
}

function canonicalHunk(hunk: Record<string, any>, ignoreWs: boolean): unknown {
  const changes = Array.isArray(hunk.changes) ? hunk.changes : [];
  return changes.map((c: any) => ({
    type: String(c?.type ?? ''),
    text: ignoreWs ? normWs(String(c?.text ?? '')) : String(c?.text ?? ''),
  }));
}

function canonicalOp(op: Op, ignoreWs: boolean): unknown {
  switch (op.kind) {
    case 'update':
      return {
        kind: 'update',
        path: (op.path || '').normalize('NFC').replace(/\\/g, '/'),
        moveTo: op.moveTo ? op.moveTo.normalize('NFC').replace(/\\/g, '/') : null,
        replaceAll: op.replaceAll === true || null,
        hunks: (op.hunks || []).map((h: any) => canonicalHunk(h, ignoreWs)),
      };
    case 'add':
      return {
        kind: 'add',
        path: op.path.normalize('NFC').replace(/\\/g, '/'),
        content: ignoreWs ? normWs(op.content) : op.content,
      };
    case 'write':
      return {
        kind: 'write',
        path: op.path.normalize('NFC').replace(/\\/g, '/'),
        content: ignoreWs ? normWs(op.content) : op.content,
      };
    case 'delete':
      return { kind: 'delete', path: op.path.normalize('NFC').replace(/\\/g, '/') };
    case 'move':
      return {
        kind: 'move',
        from: op.from.normalize('NFC').replace(/\\/g, '/'),
        to: op.to.normalize('NFC').replace(/\\/g, '/'),
      };
    default:
      return op;
  }
}

/** Stable content identity of a patch, independent of hunk line numbers/headers. */
export function patchId(diff: string, opts: PatchAlgebraOptions = {}): PatchIdResult {
  const raw = String(diff ?? '');
  if (!raw.trim()) return { ok: false, reason: 'empty diff' };
  const norm = normalizeText(raw);
  const parsed = parseAny(norm.text);
  if (!parsed.ops.length) {
    return { ok: false, reason: parsed.warnings.find(Boolean) || 'no operations parsed' };
  }
  const ignoreWs = opts.ignoreWhitespace === true;
  const ops = parsed.ops;
  const canonical = JSON.stringify(ops.map((op) => canonicalOp(op, ignoreWs)));
  const paths = [...new Set(ops.flatMap((op) => {
    if (op.kind === 'move') return [op.from, op.to];
    return [op.path ?? ''].filter(Boolean);
  }))];
  return {
    ok: true,
    id: sha256(canonical),
    ops: ops.length,
    paths,
    format: parsed.format,
  };
}

interface DiffChange { type: 'ctx' | 'del' | 'add'; text: string }

function lcsChanges(oldLines: string[], newLines: string[]): DiffChange[] {
  // Bound the quadratic table; very large inputs use a valid whole-block diff.
  if (oldLines.length * newLines.length > 4_000_000) {
    return [
      ...oldLines.map((text): DiffChange => ({ type: 'del', text })),
      ...newLines.map((text): DiffChange => ({ type: 'add', text })),
    ];
  }
  const n = oldLines.length;
  const m = newLines.length;
  const width = m + 1;
  const table = new Uint16Array((n + 1) * width);
  for (let i = n - 1; i >= 0; i -= 1) {
    for (let j = m - 1; j >= 0; j -= 1) {
      const idx = i * width + j;
      if (oldLines[i] === newLines[j]) table[idx] = (table[(i + 1) * width + (j + 1)] ?? 0) + 1;
      else table[idx] = Math.max(table[(i + 1) * width + j] ?? 0, table[i * width + (j + 1)] ?? 0);
    }
  }
  const out: DiffChange[] = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (oldLines[i] === newLines[j]) {
      out.push({ type: 'ctx', text: oldLines[i]! });
      i += 1;
      j += 1;
    } else if ((table[(i + 1) * width + j] ?? 0) >= (table[i * width + (j + 1)] ?? 0)) {
      out.push({ type: 'del', text: oldLines[i]! });
      i += 1;
    } else {
      out.push({ type: 'add', text: newLines[j]! });
      j += 1;
    }
  }
  while (i < n) { out.push({ type: 'del', text: oldLines[i]! }); i += 1; }
  while (j < m) { out.push({ type: 'add', text: newLines[j]! }); j += 1; }
  return out;
}

function splitLines(text: string): string[] {
  const s = String(text ?? '');
  if (s === '') return [];
  return s.split('\n');
}

function countChanges(changes: DiffChange[]): { additions: number; deletions: number } {
  let additions = 0;
  let deletions = 0;
  for (const c of changes) {
    if (c.type === 'add') additions += 1;
    else if (c.type === 'del') deletions += 1;
  }
  return { additions, deletions };
}

/** Deterministic unified diff for one file, derived from exact line comparison. */
export function unifiedDiff(oldText: string, newText: string, path = 'file'): {
  diff: string;
  additions: number;
  deletions: number;
} {
  const oldLines = splitLines(oldText);
  const newLines = splitLines(newText);
  const changes = lcsChanges(oldLines, newLines);
  const counts = countChanges(changes);
  if (!counts.additions && !counts.deletions) return { diff: '', additions: 0, deletions: 0 };
  const first = changes.findIndex((c) => c.type !== 'ctx');
  let last = changes.length - 1;
  while (last > first && changes[last]!.type === 'ctx') last -= 1;
  const from = Math.max(0, first - 3);
  const to = Math.min(changes.length, last + 4);
  const region = changes.slice(from, to);
  let oldBefore = 0;
  let newBefore = 0;
  for (let k = 0; k < from; k += 1) {
    const c = changes[k]!;
    if (c.type !== 'add') oldBefore += 1;
    if (c.type !== 'del') newBefore += 1;
  }
  let oldCount = 0;
  let newCount = 0;
  for (const c of region) {
    if (c.type !== 'add') oldCount += 1;
    if (c.type !== 'del') newCount += 1;
  }
  const oldStart = oldCount === 0 ? oldBefore : oldBefore + 1;
  const newStart = newCount === 0 ? newBefore : newBefore + 1;
  const safePath = String(path || 'file').replace(/\\/g, '/');
  const lines = [`--- a/${safePath}`, `+++ b/${safePath}`, `@@ -${oldStart},${oldCount} +${newStart},${newCount} @@`];
  for (const c of region) {
    const prefix = c.type === 'ctx' ? ' ' : c.type === 'del' ? '-' : '+';
    lines.push(`${prefix}${c.text}`);
  }
  return { diff: lines.join('\n'), additions: counts.additions, deletions: counts.deletions };
}

type AppliedDiff =
  | { ok: true; text: string; ops: Op[]; format: string }
  | { ok: false; reason: string };

function applyDiff(baseText: string, diff: string, opts: PatchAlgebraOptions): AppliedDiff {
  const raw = String(diff ?? '');
  if (!raw.trim()) return { ok: false, reason: 'empty diff' };
  const parsed = parseAny(normalizeText(raw).text);
  if (!parsed.ops.length) return { ok: false, reason: parsed.warnings.find(Boolean) || 'no operations parsed' };
  if (parsed.ops.some((op) => op.kind !== 'update')) {
    return { ok: false, reason: 'composition supports update diffs on a single text only' };
  }
  const names = [...new Set(parsed.ops.map((op) => op.path).filter((p): p is string => !!p))];
  if (names.length > 1) return { ok: false, reason: 'multiple target paths in one text diff' };
  let text = String(baseText ?? '');
  for (const op of parsed.ops) {
    const res = applyOpsToText(text, [op], opts.apply || {});
    if (!res.ok) return { ok: false, reason: res.reason };
    text = res.text;
  }
  return { ok: true, text, ops: parsed.ops, format: parsed.format };
}

function diffPath(ops: readonly Op[], opts: PatchAlgebraOptions): string {
  if (opts.path) return String(opts.path).replace(/\\/g, '/').replace(/^\.\//, '');
  for (const op of ops) {
    if (op.kind === 'update' && op.path) return op.path.replace(/\\/g, '/').replace(/^\.\//, '');
  }
  return 'file';
}

/** Apply two diffs in sequence and return the combined exact text and a unified diff. */
export function composeDiffs(
  baseText: string,
  firstDiff: string,
  secondDiff: string,
  opts: PatchAlgebraOptions = {},
): PatchTextResult {
  const first = applyDiff(baseText, firstDiff, opts);
  if (!first.ok) return { ok: false, reason: `first patch: ${first.reason}` };
  const second = applyDiff(first.text, secondDiff, opts);
  if (!second.ok) return { ok: false, reason: `second patch: ${second.reason}` };
  const path = diffPath([...first.ops, ...second.ops], opts);
  const generated = unifiedDiff(String(baseText ?? ''), second.text, path);
  return {
    ok: true,
    text: second.text,
    diff: generated.diff,
    sha256: sha256(second.text),
    additions: generated.additions,
    deletions: generated.deletions,
    path,
  };
}

/** Diff between the results of two patches applied to the same base text. */
export function interdiff(
  baseText: string,
  diffA: string,
  diffB: string,
  opts: PatchAlgebraOptions = {},
): PatchInterdiffResult {
  const a = applyDiff(baseText, diffA, opts);
  if (!a.ok) return { ok: false, reason: `first patch: ${a.reason}` };
  const b = applyDiff(baseText, diffB, opts);
  if (!b.ok) return { ok: false, reason: `second patch: ${b.reason}` };
  const path = diffPath([...a.ops, ...b.ops], opts);
  const generated = unifiedDiff(a.text, b.text, path);
  return {
    ok: true,
    same: a.text === b.text,
    diff: generated.diff,
    additions: generated.additions,
    deletions: generated.deletions,
    path,
    before: { sha256: sha256(a.text), bytes: Buffer.byteLength(a.text) },
    after: { sha256: sha256(b.text), bytes: Buffer.byteLength(b.text) },
  };
}

type FileMap = Record<string, string | null | undefined> | Map<string, string | null | undefined>;

function canonicalPath(value: string): string {
  return value.normalize('NFC').replace(/\\/g, '/').replace(/^\.\//, '');
}

function snapshot(files: FileMap): Map<string, string | null> {
  const out = new Map<string, string | null>();
  if (files instanceof Map) {
    for (const [k, v] of files) out.set(canonicalPath(k), v == null ? null : String(v));
  } else {
    for (const [k, v] of Object.entries(files || {})) out.set(canonicalPath(k), v == null ? null : String(v));
  }
  return out;
}

/**
 * Predict the exact post-image bytes/hashes for a sequence of operations
 * without touching disk. Missing pre-images fail closed; only explicit `add`
 * (or `write` on an absent path) creates a file.
 */
export function predictPostImages(
  ops: readonly Op[] | null | undefined,
  files: FileMap,
  opts: PatchAlgebraOptions & { includeText?: boolean } = {},
): PostImagesResult {
  const original = snapshot(files);
  const current = new Map<string, string | null>(original);
  const touched: string[] = [];
  const actions = new Map<string, string[]>();
  const note = (path: string, action: string) => {
    if (!touched.includes(path)) touched.push(path);
    const list = actions.get(path) || [];
    list.push(action);
    actions.set(path, list);
  };
  const list = [...(ops || [])];
  for (const op of list) {
    if (op.kind === 'update') {
      const path = canonicalPath(op.path ?? '');
      if (!path) return { ok: false, reason: 'update has no path' };
      const before = current.get(path);
      if (before == null) return { ok: false, reason: `update target is absent: ${path}`, path };
      const res = applyOpsToText(before, [op], opts.apply || {});
      if (!res.ok) return { ok: false, reason: res.reason, path };
      current.set(path, res.text);
      note(path, 'update');
      continue;
    }
    if (op.kind === 'add' || op.kind === 'write') {
      const path = canonicalPath(op.path);
      if (!path) return { ok: false, reason: `${op.kind} has no path` };
      if (op.kind === 'add' && current.has(path) && current.get(path) != null) {
        return { ok: false, reason: `add target already exists: ${path}`, path };
      }
      current.set(path, String(op.content ?? ''));
      note(path, op.kind);
      continue;
    }
    if (op.kind === 'delete') {
      const path = canonicalPath(op.path);
      if (!path) return { ok: false, reason: 'delete has no path' };
      if (!current.has(path) || current.get(path) == null) {
        return { ok: false, reason: `delete target is absent: ${path}`, path };
      }
      current.delete(path);
      note(path, 'delete');
      continue;
    }
    if (op.kind === 'move') {
      const from = canonicalPath(op.from);
      const to = canonicalPath(op.to);
      if (!from || !to) return { ok: false, reason: 'move has no source or destination' };
      const content = current.get(from);
      if (content == null) return { ok: false, reason: `move source is absent: ${from}`, path: from };
      if (current.has(to) && current.get(to) != null) {
        return { ok: false, reason: `move destination already exists: ${to}`, path: to };
      }
      current.delete(from);
      current.set(to, content);
      note(from, 'move-from');
      note(to, 'move-to');
      continue;
    }
    return { ok: false, reason: 'unsupported operation' };
  }
  const resultFiles: PostImageFile[] = touched.map((path) => {
    const before = original.get(path);
    const after = current.get(path);
    const beforeExists = before != null;
    const afterExists = after != null;
    return {
      path,
      before: {
        exists: beforeExists,
        sha256: beforeExists ? sha256(before) : null,
        bytes: beforeExists ? Buffer.byteLength(before) : 0,
      },
      after: {
        exists: afterExists,
        sha256: afterExists ? sha256(after) : null,
        bytes: afterExists ? Buffer.byteLength(after) : 0,
      },
      actions: actions.get(path) || [],
      ...(opts.includeText && afterExists ? { text: after } : {}),
    };
  });
  const treeHash = sha256(JSON.stringify([...current.entries()]
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([path, content]) => [path, content == null ? null : sha256(content)])));
  return { ok: true, files: resultFiles, treeHash, ops: list.length };
}
