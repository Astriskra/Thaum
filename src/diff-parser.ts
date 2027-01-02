// Multi-format diff parser -> a small, harness-neutral operation list.
//
// Supported shapes:
//   * git / unified diff (with or without hunk headers, with /dev/null, renames)
//   * "*** Begin Patch" (OpenAI apply_patch / opencode patch tool)
//   * Aider-style <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks
//   * A bare path header + fenced whole-file payload
//
// Whole-line omission markers (`...`, `…`, `// ... existing code ...`,
// `// existing code`, `# rest of file`, `<!-- ... -->`) are placeholders, never
// file content: they are stripped and split a hunk into independently anchored
// segments. An ellipsis-separated insertion with no real context line is
// refused with a warning. Literal `+...`/`-// existing code` lines are code.
//
// Internal ops:
//   {kind:'add',    path, content}
//   {kind:'write',  path, content}   // full overwrite
//   {kind:'update', path, hunks:[{changes:[{type:'ctx'|'del'|'add',text}], header, startOld, startNew}]}
//   {kind:'delete', path}
//   {kind:'move',   from, to}

import { normalizeText } from './normalize.js';
import type {
  AddOp, Change, ChangeType, Hunk, NormalizeResult, NormalizeStats, Op, Opts, Run, UpdateOp,
} from './types.js';

const PATH_HINT = /^(?:file|path|filename|target|write|create|update|edit)\s*[:=]\s*(.+)$/i;

/** Explicit phase of the multi-format parser. Every format uses these phases. */
export type DiffParserPhase =
  | 'outside'
  | 'file'
  | 'hunk'
  | 'add-file'
  | 'delete-file'
  | 'update-file'
  | 'search-old'
  | 'search-new'
  | 'done';

export interface DiffParserState {
  phase: DiffParserPhase;
  line: number;
}

export const DIFF_PHASE_TRANSITIONS: Readonly<Record<DiffParserPhase, readonly DiffParserPhase[]>> = {
  outside: ['outside', 'file', 'hunk', 'add-file', 'delete-file', 'update-file', 'search-old', 'done'],
  file: ['file', 'hunk', 'outside', 'update-file', 'done'],
  hunk: ['hunk', 'file', 'outside', 'update-file', 'done'],
  'add-file': ['add-file', 'outside', 'done'],
  'delete-file': ['delete-file', 'outside', 'done'],
  'update-file': ['update-file', 'hunk', 'search-old', 'outside', 'done'],
  'search-old': ['search-old', 'search-new', 'done', 'outside'],
  'search-new': ['search-new', 'search-old', 'outside', 'done'],
  done: ['done'],
};

/** Apply one explicit transition; illegal direct jumps are rejected. */
export function transitionDiffPhase(state: DiffParserState, next: DiffParserPhase, line = state.line): DiffParserState {
  if (!DIFF_PHASE_TRANSITIONS[state.phase].includes(next)) {
    throw new Error(`illegal diff parser phase transition ${state.phase} -> ${next} at line ${line}`);
  }
  return { phase: next, line };
}

const EXPLICIT_OMISSION_PHRASES = new Set([
  'existing code', 'existing lines', 'existing context',
  'rest of code', 'rest of the code', 'rest of file', 'rest of the file',
  'rest of function', 'rest of the function', 'rest of class', 'rest of the class',
  'rest of method', 'rest of the method', 'rest of implementation', 'rest of the implementation',
  'other code', 'other lines', 'remaining code', 'remaining lines',
  'unchanged code', 'unchanged lines', 'unchanged content', 'unmodified code',
  'omitted code', 'omitted lines', 'code omitted', 'lines omitted',
  'more code', 'more lines', 'surrounding code', 'surrounding lines',
]);

// Single ambiguous words are markers only when the comment itself contains an
// ellipsis (`// ... context ...`), never for an ordinary `// context` comment.
const ELLIPSIS_ONLY_PHRASES = new Set([
  'unchanged', 'omitted', 'more', 'context', 'same as before',
  'etc', 'etc.', 'and so on', 'rest',
]);

function stripCommentMarker(text: string): string | null {
  const s = text.trim();
  if (!s) return null;
  if (/^\/\//.test(s)) return s.replace(/^\/\/+/, '');
  if (/^\/\*/.test(s)) {
    return s.replace(/^\/\*+/, '').replace(/\*+\/$/, '').replace(/^\*+\s?/, '');
  }
  if (/^<!--/.test(s)) return s.replace(/^<!--/, '').replace(/-->$/, '');
  if (/^#/.test(s)) return s.replace(/^#+/, '');
  if (/^--/.test(s)) return s.replace(/^--+/, '');
  if (/^;/.test(s)) return s.replace(/^;+/, '');
  if (/^\*/.test(s)) return s.replace(/^\*+\s?/, '');
  return null;
}

function normalizePlaceholderBody(body: string): string {
  return body.toLowerCase()
    .replace(/\.{3,}|…+/g, ' ')
    .replace(/[()[\]{}:;,*_~<>=\-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function isPlaceholderPhrase(normalized: string, hasEllipsis: boolean): boolean {
  if (!normalized) return false;
  if (EXPLICIT_OMISSION_PHRASES.has(normalized)) return true;
  if (hasEllipsis && ELLIPSIS_ONLY_PHRASES.has(normalized)) return true;
  const words = normalized.split(' ');
  if (words.length > 6) return false;
  return /^(?:(?:existing|rest|other|remaining|unchanged|omitted|surrounding|more)\b.*\b(?:code|lines?|file|function|class|method|block|context|body|implementation|content)s?|(?:code|lines?|file|function|class|method|block|context|body|implementation|content)s?\s+(?:omitted|unchanged|existing|remaining))$/.test(normalized);
}

/**
 * True only for a whole-line omission placeholder: bare ellipsis (`...`, `…`)
 * or a comment whose body is ellipsis/placeholder wording (`// ... existing
 * code ...`, `// existing code`, `# rest of file`, `<!-- ... -->`). A real
 * added/removed line (`+...`, `-// comment`) is never a marker, and ordinary
 * comments (`// TODO`) are never markers.
 */
export function isOmissionMarker(line: unknown): boolean {
  const raw = String(line ?? '').trim();
  if (!raw) return false;
  if (/^(?:\.{3,}|…+)$/.test(raw)) return true;
  // Tolerate a leading ellipsis before a placeholder comment/body.
  let candidate = raw;
  let hadLeadingEllipsis = false;
  const lead = /^(?:\.{3,}|…+)\s*/.exec(raw);
  if (lead) {
    hadLeadingEllipsis = true;
    candidate = raw.slice(lead[0].length).trim();
    if (!candidate) return true;
  }
  const commentBody = stripCommentMarker(candidate);
  if (commentBody !== null) {
    const hasEllipsis = /\.{3,}|…+/.test(commentBody);
    const normalized = normalizePlaceholderBody(commentBody);
    if (!normalized) return hasEllipsis;
    return isPlaceholderPhrase(normalized, hasEllipsis);
  }
  if (hadLeadingEllipsis) return isPlaceholderPhrase(normalizePlaceholderBody(candidate), true);
  return false;
}

function warnOmissionMarker(warnings: string[], line: string): void {
  const shown = line.trim().slice(0, 80);
  warnings.push(`ignored ellipsis/omission marker "${shown}": placeholder lines are never written or anchored as file content`);
}

export function extractPathHint(line: unknown): string | null {
  const s = String(line || '').trim();
  let m = PATH_HINT.exec(s);
  if (m) return unquote(m[1].trim());
  m = /^(?:cat\s*>\s*|tee\s+)(.+?)\s*<<['"]?\w+['"]?$/.exec(s);
  if (m) return unquote(m[1].trim());
  // A bare line that looks exactly like a relative file path.
  m = /^[`"']?((?:[\w.@-]+\/)*[\w.@-]+\.[A-Za-z0-9]{1,10})[`"']?$/.exec(s);
  if (m) return m[1];
  return null;
}

function unquote(s: unknown): string {
  return String(s ?? '').replace(/^["'`]|["'`]$/g, '');
}

function rootPrefix(opts: Opts = {}): string | null {
  if (!opts.root) return null;
  const r = unquote(String(opts.root).replace(/\\/g, '/')).replace(/\/+$/, '').normalize('NFC');
  return r || null;
}

/**
 * @param {string} p raw path from a diff or NL command
 * @param {{root?: string, stripAbsolute?: boolean}} [opts] absolute-path policy
 */
export function cleanPath(p: unknown, opts: Opts = {}): string | null {
  if (!p) return null;
  let s = unquote(String(p).trim()).replace(/\\/g, '/').replace(/^\.\//, '').normalize('NFC');
  if (!s || s.includes('\0') || s.includes('\n') || s.includes('\r')) return null;
  const absolute = s.startsWith('/') || s.startsWith('~') || /^[a-z]:/i.test(s);
  if (absolute) {
    const root = rootPrefix(opts);
    if (root && (s === root || s.startsWith(`${root}/`))) {
      s = s.slice(root.length).replace(/^\/+/, '');
    } else if (opts.stripAbsolute) {
      s = s.replace(/^[a-z]:/i, '').replace(/^\/+/, '');
    } else {
      return null;
    }
  }
  if (s.startsWith('~')) return null;
  const parts = s.split('/').filter(Boolean);
  if (!parts.length || parts.some((x) => x === '..' || x === '.')) return null;
  return parts.join('/');
}

function pathFromHeader(line: string): string | null {
  let rest = line.slice(4).split('\t')[0].trim();
  if (!rest || rest === '/dev/null') return rest || null;
  rest = unquote(rest).replace(/^[ab]\//, '').replace(/^\.\//, '');
  return rest || null;
}

interface HunkTextCache {
  changes: readonly Change[];
  len: number;
  old?: string;
  new?: string;
}

const HUNK_TEXT_CACHE = new WeakMap<object, HunkTextCache>();

function hunkCacheFor(hunk: Hunk): HunkTextCache {
  const changes = hunk.changes || [];
  let hit = HUNK_TEXT_CACHE.get(hunk as object);
  // The parser grows `changes` while building a hunk; a length change (or a
  // replaced array) invalidates the cached text, so a hunk that is still being
  // assembled never returns a stale projection.
  if (!hit || hit.changes !== changes || hit.len !== changes.length) {
    hit = { changes, len: changes.length };
    HUNK_TEXT_CACHE.set(hunk as object, hit);
  }
  return hit;
}

export function hunkOld(hunk: Hunk): string {
  const cache = hunkCacheFor(hunk);
  if (cache.old === undefined) {
    let out = '';
    let first = true;
    for (const c of hunk.changes || []) {
      if (c.type === 'add') continue;
      out += first ? c.text : `\n${c.text}`;
      first = false;
    }
    cache.old = out;
  }
  return cache.old;
}

export function hunkNew(hunk: Hunk): string {
  const cache = hunkCacheFor(hunk);
  if (cache.new === undefined) {
    let out = '';
    let first = true;
    for (const c of hunk.changes || []) {
      if (c.type === 'del') continue;
      out += first ? c.text : `\n${c.text}`;
      first = false;
    }
    cache.new = out;
  }
  return cache.new;
}

/** What one internal parser returns; `parseAny` adds the ambient fields. */
interface ParseOut {
  ops: Op[];
  format: string;
  [k: string]: unknown;
}

/** The full parse result handed to the rest of the engine. */
export interface ParseResult extends ParseOut {
  warnings: string[];
  normalized: string;
  decisions?: Array<Record<string, unknown>>;
  stats?: NormalizeStats;
}

/** Normalize + detect + parse. Accepts raw text or a normalizeText() result. */
export function parseAny(input: unknown, opts: Opts = {}): ParseResult {
  const norm = typeof input === 'string' || input == null
    ? normalizeText(input ?? '', opts)
    : (input as NormalizeResult);
  const lines = norm.lines;
  const warnings = Array.isArray(norm.warnings) ? [...norm.warnings] : [];
  const decisions: Array<Record<string, unknown>> = [];
  let res: ParseOut;
  try {
    if (/^\*\*\* Begin Patch/m.test(norm.text)) {
      res = parseBeginPatch(lines, warnings);
    } else if (lines.some((l) => /^<<<<<<<\s*(?:SEARCH|OLD|ORIGINAL)/i.test(l))) {
      res = parseSearchReplace(lines, warnings, opts);
    } else if (isUnified(lines)) {
      res = parseUnified(lines, warnings, opts);
    } else if (isWholeFile(lines, norm)) {
      res = parseWholeFile(lines, warnings, norm, opts);
    } else {
      res = { ops: [], format: 'unknown' };
    }
  } catch (err) {
    warnings.push(`could not parse this input as a diff: ${(err as Error).message}`);
    res = { ops: [], format: 'unknown' };
  }

  const ops = sanitizeOps(res.ops, warnings, { ...opts, decisions });
  if (res.format !== 'unknown' && !ops.length
    && !warnings.some((w) => /ellipsis-separated insertion|omission marker|no path|unsafe|skipped|no file path|unterminated/i.test(w))) {
    warnings.push('recognized a diff shape but could not extract any file operation');
  }
  const merged = mergeHunks(ops);
  return {
    ...res,
    ops: merged,
    warnings: [...new Set(warnings)],
    normalized: norm.text,
    decisions: opts.explain ? decisions : undefined,
    stats: norm.stats,
  };
}

/** Merge hunks that are exactly adjacent (fewer edit calls, less drift). */
export function mergeHunks(ops: readonly Op[]): Op[] {
  const out: Op[] = [];
  for (const op of ops || []) {
    if (op.kind !== 'update' || !Array.isArray(op.hunks) || op.hunks.length < 2) {
      out.push(op);
      continue;
    }
    const merged: Hunk[] = [];
    let prev: Hunk | null = null;
    let prevOld = 0;
    for (const h of op.hunks) {
      const adjacent = prev !== null
        && prev.startOld != null
        && h.startOld != null
        && h.startOld === prev.startOld + prevOld;
      if (adjacent && prev !== null) {
        for (const change of h.changes) prev.changes.push(change);
        for (const change of h.changes) if (change.type !== 'add') prevOld += 1;
        continue;
      }
      const clone: Hunk = { ...h, changes: [...h.changes] };
      merged.push(clone);
      prev = clone;
      prevOld = 0;
      for (const change of clone.changes) if (change.type !== 'add') prevOld += 1;
    }
    out.push({ ...op, hunks: merged });
  }
  return out;
}

function plausibleHeaderPath(p: string | null): boolean {
  if (!p) return false;
  if (p === '/dev/null') return true;
  if (p.startsWith('---') || p.startsWith('+++')) return false;
  return !p.includes('\0') && !p.includes('\n') && !p.includes('\r');
}

function startsHeaderPair(lines: readonly string[], at: number): boolean {
  const oldLine = lines[at];
  const newLine = lines[at + 1];
  if (typeof oldLine !== 'string' || !/^--- /.test(oldLine)) return false;
  if (typeof newLine !== 'string' || !/^\+\+\+ /.test(newLine)) return false;
  return plausibleHeaderPath(pathFromHeader(oldLine)) && plausibleHeaderPath(pathFromHeader(newLine));
}

function pathlessBodyPurityOk(lines: readonly string[]): boolean {
  const nonBlank = lines.filter((l) => l.trim().length > 0);
  if (!nonBlank.length) return false;
  const body = nonBlank.filter((l) => /^[+\- ]/.test(l) && !/^(?:---|\+\+\+)/.test(l));
  const hasAdd = body.some((l) => /^\+/.test(l));
  return hasAdd && body.length * 10 >= nonBlank.length * 9;
}

function isUnified(lines: readonly string[]): boolean {
  const strong = lines.some((l) => /^(?:diff --git |--- |\+\+\+ |@@ |Index: |new file mode|deleted file mode|rename from )/.test(l));
  if (strong) return true;
  const body = lines.filter((l) => /^[+\-]/.test(l) && !/^(?:---|\+\+\+)/.test(l));
  const adds = body.filter((l) => /^\+/.test(l)).length;
  const dels = body.filter((l) => /^\-/.test(l)).length;
  // A hunk *body* pasted on its own — `-old` / `+new` with no @@ header, no file
  // header and no line numbers. It becomes a pathless update located by content.
  if (adds >= 1 && dels >= 1) return true;
  // A deletion-only body is accepted too, but only when the payload is nothing
  // but body lines: prose that happens to start with " - " stays prose.
  if (dels >= 2 && lines.every((l) => !l.trim() || /^[+\- ]/.test(l))) return true;
  // A pathless body that marks omitted regions with ellipsis placeholders is a
  // patch body even when it only adds lines; placeholders are not prose.
  const marked = lines.some((l) => isOmissionMarker(l));
  if (marked && body.length >= 1
    && lines.every((l) => !l.trim() || /^[+\- ]/.test(l) || isOmissionMarker(l))) return true;
  // A prose message with bullets and a trailing colon is not a patch: require
  // an explicit path hint or a nearly all-body payload that actually adds a line.
  if (lines.some((l) => PATH_HINT.test(l))) return body.length >= 2;
  return body.length >= 2 && lines.some((l) => /:\s*$/.test(l)) && pathlessBodyPurityOk(lines);
}

function isWholeFile(lines: readonly string[], norm: NormalizeResult): boolean {
  if (!norm.hadFences && !lines.slice(0, 3).some((l) => PATH_HINT.test(l))) return false;
  return lines.length >= 2 && lines.slice(0, 5).some((l) => extractPathHint(l));
}

export function sanitizeOps(ops: readonly Op[], warnings: string[], opts: Opts = {}): Op[] {
  const out: Op[] = [];
  const decisions = Array.isArray(opts.decisions) ? opts.decisions as Array<Record<string, unknown>> : null;
  for (const op of ops || []) {
    const rawPath = op.kind === 'move' ? op.from : op.path;
    // A pathless hunk is resolved by content later, so it is not "unsafe".
    const pathless = !rawPath && op.unresolved === true && op.kind === 'update' && (op.hunks || []).length > 0;
    const path = pathless ? null : cleanPath(rawPath, opts);
    const to = op.kind === 'move' ? cleanPath(op.to, opts) : null;
    if (!path && !pathless) {
      warnings.push(`rejected unsafe or missing path: ${rawPath || '(empty)'}`);
      decisions?.push({ step: 'path', path: rawPath, ok: false, reason: 'unsafe or missing' });
      continue;
    }
    if (!pathless && path !== String(rawPath ?? '').replace(/\\/g, '/')) {
      decisions?.push({ step: 'path', from: rawPath, to: path, reason: 'rewritten' });
    }
    const copy = { ...op, path, ...(to ? { to } : {}) } as Op;
    if (op.kind === 'update') {
      const kept: Hunk[] = [];
      for (const h of op.hunks || []) {
        if (hunkOld(h) !== hunkNew(h)) { kept.push(h); continue; }
        const adds = h.changes.filter((c) => c.type === 'add').map((c) => c.text);
        const dels = h.changes.filter((c) => c.type === 'del').map((c) => c.text);
        const wsOnly = adds.length > 0 && dels.length > 0 && adds.join('\n') === dels.join('\n');
        warnings.push(wsOnly
          ? `skipped a whitespace-only hunk in ${path}: removed and added lines are identical once trailing spaces are ignored `
            + '(SYMBOLIC_KEEP_TRAILING_WS=1 keeps them byte-exact)'
          : `skipped empty no-op hunk in ${path}`);
        decisions?.push({ step: 'hunk', path, ok: false, reason: wsOnly ? 'whitespace-only' : 'empty' });
      }
      (copy as UpdateOp).hunks = kept;
      if (!(copy as UpdateOp).hunks.length) continue;
    }
    out.push(copy);
  }

  // Case-colliding paths silently overwrite each other on case-insensitive filesystems.
  const byLower = new Map();
  for (const op of out) {
    const p = op.kind === 'move' ? op.to : op.path;
    if (!p) continue;
    const key = p.toLowerCase();
    if (!byLower.has(key)) byLower.set(key, new Set());
    byLower.get(key).add(p);
  }
  for (const set of byLower.values()) {
    if (set.size > 1) {
      warnings.push(`case-colliding paths in one patch: ${[...set].join(' vs ')} `
        + '(they address the same file on macOS/Windows)');
    }
  }
  return out;
}

/* ------------------------------- unified diff ------------------------------ */

/** One file section while a unified diff is being read. */
interface FileSection {
  path: string | null;
  hunks: Hunk[];
  isNew: boolean;
  isDeleted: boolean;
  renameFrom: string | null;
  renameTo: string | null;
  noNL: boolean;
  /** A body pasted with no header at all: keep its `+`/`-` run order. */
  bare: boolean;
  runs: Run[];
  newMode?: string;
  oldMode?: string;
}

/** One file section while an `*** Begin Patch` body is being read. */
type PatchSection =
  | { kind: 'add'; path: string; lines: string[]; noNL: boolean }
  | { kind: 'delete'; path: string }
  | { kind: 'update'; path: string; hunks: Hunk[]; moveTo: string | null };

function isRealEllipsisContext(lines: readonly string[], i: number, line: string): boolean {
  if (!/^\s+(?:\.{3,}|…+)\s*$/.test(line)) return false;
  const prev = lines[i - 1] ?? '';
  // A bare indented ellipsis after Python's ':' or after a diff context line
  // (YAML document terminator) is real content, not an omission placeholder.
  if (/:\s*$/.test(prev)) return true;
  return line.startsWith(' ') && prev.startsWith(' ') && prev.trim().length > 0 && !isOmissionMarker(prev.trimStart());
}

function parseUnified(lines: readonly string[], warnings: string[], opts: Opts): ParseOut {
  const ops: Op[] = [];
  let cur: FileSection | null = null;
  let hunk: Hunk | null = null;
  let pendingPath: string | null = opts.defaultPath || null;
  let sawHeader = false;
  let sysState: DiffParserState = { phase: 'outside', line: 0 };
  const toPhase = (phase: DiffParserPhase, at: number): void => {
    sysState = transitionDiffPhase({ ...sysState, line: at + 1 }, phase, at + 1);
  };

  const ensureCur = (): FileSection => {
    if (!cur) {
      cur = {
        path: pendingPath || null, hunks: [], isNew: false, isDeleted: false, renameFrom: null, renameTo: null, noNL: false,
        // A body pasted without any header keeps its `+`/`-` run order: the same
        // paste can mean one contiguous edit or several, and only the file can
        // say which (see bareReadings in src/resolve.js).
        bare: false, runs: [],
      };
    }
    return cur;
  };
  /** The section being read, without creating one (the closures below assign it). */
  const current = (): FileSection | null => cur;
  const ensureHunk = (): Hunk => {
    ensureCur();
    if (!hunk) hunk = { changes: [], header: null, startOld: null, startNew: null };
    return hunk;
  };
  let usedOld = 0;
  let usedNew = 0;
  let markedFile = false;
  const hasAnchor = (h: Hunk): boolean => (h.changes || []).some((c) => c.type === 'ctx' || c.type === 'del');
  const hasEdit = (h: Hunk): boolean => (h.changes || []).some((c) => c.type === 'add' || c.type === 'del');
  const flushHunk = (): void => {
    if (hunk && hunk.changes.length) {
      if (markedFile && !hasEdit(hunk)) {
        // Context-only slice between placeholders: nothing to edit.
      } else if (markedFile && !hunk.atEof && !hasAnchor(hunk)) {
        warnings.push('skipped an ellipsis-separated insertion with no real context line (insertion point is ambiguous); add an existing line above or below the insertion so it can be anchored');
      } else {
        ensureCur().hunks.push(hunk);
      }
    }
    hunk = null;
    usedOld = usedNew = 0;
  };
  /** True once the body has accounted for every line the header promised. */
  const hunkComplete = (h: Hunk): boolean => {
    const wantOld = h.oldCount ?? NaN;
    const wantNew = h.newCount ?? NaN;
    return Number.isFinite(wantOld) && Number.isFinite(wantNew)
      && usedOld >= wantOld && usedNew >= wantNew;
  };
  const SECTION_AFTER_HEADER = /^(?:@@ |diff --git |new file mode |deleted file mode |old mode |new mode |similarity index |dissimilarity index |index |Binary files |GIT binary patch|rename (?:from|to) |--- )/;
  const isUnifiedHeaderBoundary = (at: number, oldSide: boolean): boolean => {
    if (oldSide) {
      const next = lines[at + 1];
      if (!next || !/^\+\+\+ /.test(next)) return false;
      const after = lines[at + 2];
      return !after || SECTION_AFTER_HEADER.test(after);
    }
    const prev = lines[at - 1];
    if (prev && /^--- /.test(prev)) {
      const after = lines[at + 1];
      return !after || SECTION_AFTER_HEADER.test(after);
    }
    return false;
  };
  const flushFile = (): void => {
    flushHunk();
    if (!cur) {
      toPhase('outside', sysState.line);
      return;
    }
    if (!cur.path) {
      // A hunk with no `--- a/x` / `+++ b/x` header is common: people copy one
      // @@ block out of a review or an email. It is not unusable — the removed
      // and context lines are a search probe. Keep it as an unresolved update and
      // let the resolver bind it to a file (or ask which one).
      if (cur.hunks.length) {
        const bare = cur.bare === true && cur.hunks.length === 1 && (cur.runs || []).some((r) => r.type !== 'blank');
        ops.push({
          kind: 'update',
          path: null,
          hunks: cur.hunks,
          unresolved: true,
          ...(bare ? { bare: true, runs: cur.runs } : {}),
        });
        warnings.push('hunk has no file path; it will be located by its content (add a `File: path` header to pin it)');
      } else {
        warnings.push('diff file section has no path; skipped');
      }
      cur = null;
      markedFile = false;
      return;
    }
    if (cur.isDeleted) {
      ops.push({ kind: 'delete', path: cur.path });
    } else if (cur.isNew) {
      const adds = cur.hunks.flatMap((h) => h.changes.filter((c) => c.type === 'add' || c.type === 'ctx').map((c) => c.text));
      const add: AddOp = { kind: 'add', path: cur.path, content: adds.join('\n') + (cur.noNL ? '' : '\n') };
      if (cur.newMode) add.mode = cur.newMode;
      ops.push(add);
    } else {
      if (cur.renameTo) ops.push({ kind: 'move', from: cur.renameFrom || cur.path, to: cur.renameTo });
      if (cur.hunks.length) {
        const update: UpdateOp = { kind: 'update', path: cur.renameTo || cur.path, hunks: cur.hunks };
        if (cur.oldMode || cur.newMode) update.modeChange = { old: cur.oldMode, new: cur.newMode };
        ops.push(update);
      }
    }
    cur = null;
    markedFile = false;
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];

    // Whole-line ellipsis/placeholder markers are segment boundaries, not
    // context lines. Do not steal a block-indented bare `...` that follows a
    // Python-style line ending in ':' (that is real content).
    if (!/^[+\-]/.test(line) && isOmissionMarker(line)
      && !isRealEllipsisContext(lines, i, line)) {
      warnOmissionMarker(warnings, line);
      markedFile = true;
      if (hunk) {
        if (hunk.changes.length) {
          if (!hasEdit(hunk)) {
            // Context-only slice before a placeholder: no operation.
          } else if (hunk.atEof || hasAnchor(hunk)) ensureCur().hunks.push(hunk);
          else warnings.push('skipped an ellipsis-separated insertion with no real context line (insertion point is ambiguous); add an existing line above or below the insertion so it can be anchored');
        }
        hunk = { changes: [], header: null, startOld: null, startNew: null };
      }
      continue;
    }

    if (/^diff --git /.test(line)) {
      flushFile();
      toPhase('outside', i);
      pendingPath = null;
      const toks = line.match(/(?:"[^"]+"|\S+)/g) || [];
      const b = (toks[toks.length - 1] || '').replace(/^["']|["']$/g, '').replace(/^b\//, '').replace(/^\.\//, '');
      toPhase('file', i);
      ensureCur().path = b || null;
      sawHeader = true;
      continue;
    }
    if (/^rename (?:from|to)\s+/.test(line)) {
      const isTo = /^rename to\s+/.test(line);
      const p = line.replace(/^rename (?:from|to)\s+/, '').trim();
      if (isTo) ensureCur().renameTo = p;
      else {
        ensureCur().renameFrom = p;
        if (!ensureCur().path) ensureCur().path = p;
      }
      continue;
    }
    if (/^(?:new file mode|deleted file mode|old mode|new mode|similarity index|dissimilarity index|index |Binary files |GIT binary patch)/.test(line)) {
      if (/^new file mode/.test(line)) {
        ensureCur().isNew = true;
        ensureCur().newMode = line.replace(/^new file mode\s*/, '').trim();
      }
      if (/^deleted file mode/.test(line)) ensureCur().isDeleted = true;
      if (/^old mode /.test(line)) ensureCur().oldMode = line.slice(9).trim();
      if (/^new mode /.test(line)) ensureCur().newMode = line.slice(9).trim();
      if (/^Binary files/.test(line)) warnings.push('binary diffs are not supported');
      sawHeader = true;
      continue;
    }
    // A removed "-- comment" or added "++ count" looks like a file header.
    // While a hunk is active, accept ---/+++ only after the counted body is
    // complete and the pair actually starts a new section; otherwise the body
    // parser owns the line and the deletion/addition is preserved. An empty
    // hunk left by an ellipsis marker is not active.
    const hasActiveHunk = !!hunk && (hunk.changes.length > 0 || hunk.header !== null);
    const oldHeaderBoundary = hasActiveHunk && hunkComplete(hunk!)
      && (isUnifiedHeaderBoundary(i, true) || startsHeaderPair(lines, i));
    if (/^--- /.test(line) && (!hasActiveHunk || oldHeaderBoundary)) {
      const p = pathFromHeader(line);
      const c = current();
      if (c && (c.hunks.length || (hunk ? hunk.changes.length : 0) > 0) && c.path && p && c.path !== p) flushFile();
      if (p === '/dev/null') ensureCur().isNew = true;
      else if (p) ensureCur().path = ensureCur().path || p;
      sawHeader = true;
      continue;
    }
    const pairedAfterOldHeader = !!hunk && hunkComplete(hunk) && i > 0 && startsHeaderPair(lines, i - 1);
    const newHeaderBoundary = (hasActiveHunk && hunkComplete(hunk!)
      && isUnifiedHeaderBoundary(i, false)) || pairedAfterOldHeader;
    if (/^\+\+\+ /.test(line) && (!hasActiveHunk || newHeaderBoundary)) {
      const p = pathFromHeader(line);
      if (p === '/dev/null') ensureCur().isDeleted = true;
      else if (p) ensureCur().path = p;
      sawHeader = true;
      continue;
    }
    if (/^@@ /.test(line)) {
      flushHunk();
      toPhase('file', i);
      toPhase('hunk', i);
      markedFile = false;
      const m = /^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@/.exec(line);
      hunk = {
        changes: [],
        header: line,
        startOld: m ? Number(m[1]) : null,
        startNew: m ? Number(m[3]) : null,
        // The header's counts bound the body; a bare `@@ -N` means one line.
        oldCount: m ? (m[2] === undefined ? 1 : Number(m[2])) : null,
        newCount: m ? (m[4] === undefined ? 1 : Number(m[4])) : null,
      };
      ensureCur();
      continue;
    }
    if (/^\\ No newline/.test(line)) {
      const c = current();
      if (c) c.noNL = true;
      continue;
    }
    if (/^Index: /.test(line)) {
      flushFile();
      pendingPath = line.slice(7).trim();
      sawHeader = true;
      continue;
    }
    if (!hunk && PATH_HINT.test(line)) {
      const p = extractPathHint(line);
      if (p) pendingPath = p;
      continue;
    }

    if (hunk) {
      if (/^(?:diff --git |\*\*\* |<<<<<<<|>>>>>>>|=======)/.test(line)) { flushHunk(); i--; continue; }
      const c = line[0];
      // Past the header's counts the hunk is over: a blank line, prose or a
      // stray fence there is not context. Absorbing it appended text the file
      // never had to the oldString, so a correct hunk came back "could not find
      // oldString". Add/del lines are still kept — hand-written counts lie.
      if (c !== '+' && c !== '-' && hunkComplete(hunk)) { flushHunk(); continue; }
      const push = (type: ChangeType, text: string) => {
        hunk!.changes.push({ type, text });
        if (type !== 'add') usedOld++;
        if (type !== 'del') usedNew++;
        const c = current();
        if (c?.bare) c.runs.push({ type, text });
      };
      if (line === '') {
        // In a bare body an empty line is almost always the gap between prose and
        // the paste, or between two edits — never a context line the file has.
        // It separates the runs, but the section stays one op so the resolver can
        // still read it two ways.
        const blank = current();
        if (blank?.bare) { blank.runs.push({ type: 'blank' }); continue; }
        push('ctx', '');
        continue;
      }
      if (c === '+') { push('add', line.slice(1)); continue; }
      if (c === '-') { push('del', line.slice(1)); continue; }
      if (c === ' ') { push('ctx', line.slice(1)); continue; }
      // Tolerant: a context line that lost its leading space. Never in a bare
      // body, where a line like this is prose and ends the paste.
      if (current()?.bare) { flushHunk(); continue; }
      push('ctx', line);
      continue;
    }

    // A pasted hunk *body*: `+`/`-` lines, plus context lines that kept their
    // leading space, with no `@@` and no file header. A block that starts the
    // payload opens its own pathless section; stray bullets after a finished
    // section are still ignored.
    if (/^[+\- ]/.test(line) && typeof line === 'string' && line.trim()
      && (current() || pendingPath || sawHeader || !ops.length)) {
      const bare = !sawHeader && !pendingPath;
      const section = ensureCur();
      if (bare) section.bare = true;
      const h = ensureHunk();
      const type = (line[0] === '+' ? 'add' : line[0] === '-' ? 'del' : 'ctx') as ChangeType;
      const text = line.slice(1);
      h.changes.push({ type, text });
      if (section.bare) section.runs.push({ type, text });
      continue;
    }
  }
  flushFile();
  toPhase('done', lines.length);
  return { ops, format: 'unified' };
}

/* ----------------------------- *** Begin Patch ----------------------------- */

function parseBeginPatch(lines: readonly string[], warnings: string[]): ParseOut {
  const ops: Op[] = [];
  let cur: PatchSection | null = null;
  let hunk: Hunk | null = null;
  let markedUpdate = false;
  let sysState: DiffParserState = { phase: 'outside', line: 0 };
  const toPhase = (phase: DiffParserPhase, at: number): void => {
    sysState = transitionDiffPhase({ ...sysState, line: at + 1 }, phase, at + 1);
  };
  const hasAnchor = (h: Hunk): boolean => (h.changes || []).some((c) => c.type === 'ctx' || c.type === 'del');
  const hasEdit = (h: Hunk): boolean => (h.changes || []).some((c) => c.type === 'add' || c.type === 'del');

  const flushHunk = (): void => {
    if (hunk && hunk.changes.length && cur && cur.kind === 'update') {
      if (markedUpdate && !hasEdit(hunk)) {
        // Context-only slice between placeholders: no operation.
      } else if (markedUpdate && !hunk.atEof && !hasAnchor(hunk)) {
        warnings.push('skipped an ellipsis-separated insertion with no real context line (insertion point is ambiguous); add an existing line above or below the insertion so it can be anchored');
      } else {
        cur.hunks.push(hunk);
      }
    }
    hunk = null;
  };
  const flush = (): void => {
    flushHunk();
    if (!cur) { if (sysState.phase !== 'outside' && sysState.phase !== 'done') toPhase('outside', Math.max(0, sysState.line - 1)); return; }
    if (cur.kind === 'add') {
      ops.push({ kind: 'add', path: cur.path, content: cur.lines.join('\n') + (cur.noNL ? '' : '\n') });
    } else if (cur.kind === 'delete') {
      ops.push({ kind: 'delete', path: cur.path });
    } else if (cur.kind === 'update') {
      if (cur.moveTo) ops.push({ kind: 'move', from: cur.path, to: cur.moveTo });
      if (cur.hunks.length) ops.push({ kind: 'update', path: cur.moveTo || cur.path, hunks: cur.hunks });
    }
    cur = null;
    markedUpdate = false;
    if (sysState.phase !== 'outside' && sysState.phase !== 'done') toPhase('outside', Math.max(0, sysState.line - 1));
  };

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i]!;
    if (/^\*\*\* (?:Begin|End) Patch/.test(line)) { flush(); continue; }
    let m: RegExpExecArray | null;
    if ((m = /^\*\*\* Add File:\s*(.+)$/.exec(line))) {
      flush();
      toPhase('add-file', i);
      cur = { kind: 'add', path: m[1].trim(), lines: [], noNL: false };
      continue;
    }
    if ((m = /^\*\*\* Delete File:\s*(.+)$/.exec(line))) {
      flush();
      toPhase('delete-file', i);
      cur = { kind: 'delete', path: m[1].trim() };
      continue;
    }
    if ((m = /^\*\*\* Update File:\s*(.+)$/.exec(line))) {
      flush();
      toPhase('update-file', i);
      cur = { kind: 'update', path: m[1].trim(), hunks: [], moveTo: null };
      hunk = { changes: [], header: null, startOld: null, startNew: null };
      markedUpdate = false;
      continue;
    }
    if ((m = /^\*\*\* Move to:\s*(.+)$/.exec(line))) {
      if (cur?.kind === 'update') {
        toPhase('update-file', i);
        cur.moveTo = m[1].trim();
      }
      continue;
    }
    if (!cur) continue;

    if (/^@@/.test(line)) {
      if (cur.kind === 'update') {
        if (sysState.phase !== 'update-file' && sysState.phase !== 'hunk') toPhase('update-file', i);
        flushHunk();
        toPhase('hunk', i);
        hunk = { changes: [], header: line, startOld: null, startNew: null };
        markedUpdate = false;
      }
      continue;
    }
    if (/^\*\*\* End of File/.test(line)) {
      if (cur.kind === 'add') cur.noNL = true;
      if (cur.kind === 'update') {
        if (!hunk) hunk = { changes: [], header: null, startOld: null, startNew: null };
        hunk.atEof = true;
      }
      continue;
    }
    if (cur.kind === 'add') {
      if (line.startsWith('+')) cur.lines.push(line.slice(1));
      else if (line.trim() === '') cur.lines.push('');
      continue;
    }
    if (cur.kind === 'delete') continue;
    if (!line.startsWith('+') && !line.startsWith('-') && isOmissionMarker(line)
      && !isRealEllipsisContext(lines, i, line)) {
      warnOmissionMarker(warnings, line);
      markedUpdate = true;
      if (hunk && hunk.changes.length) {
        if (!hasEdit(hunk)) {
          // Context-only slice before a placeholder: no operation.
        } else if (hunk.atEof || hasAnchor(hunk)) cur.hunks.push(hunk);
        else warnings.push('skipped an ellipsis-separated insertion with no real context line (insertion point is ambiguous); add an existing line above or below the insertion so it can be anchored');
      }
      hunk = { changes: [], header: null, startOld: null, startNew: null };
      continue;
    }

    if (!hunk) hunk = { changes: [], header: null, startOld: null, startNew: null };
    if (line.startsWith('+')) hunk.changes.push({ type: 'add', text: line.slice(1) });
    else if (line.startsWith('-')) hunk.changes.push({ type: 'del', text: line.slice(1) });
    else if (line.startsWith(' ')) hunk.changes.push({ type: 'ctx', text: line.slice(1) });
    else if (line === '') hunk.changes.push({ type: 'ctx', text: '' });
    else if (line.startsWith('\\')) { /* no-newline marker */ }
    else warnings.push(`ignored unrecognized line inside patch: ${line.slice(0, 60)}`);
  }
  flush();
  toPhase('done', lines.length);
  return { ops, format: 'begin-patch' };
}

/* --------------------------- SEARCH / REPLACE ------------------------------ */

function parseSearchReplace(lines: readonly string[], warnings: string[], opts: Opts): ParseOut {
  const ops: Op[] = [];
  let pendingPath: string | null = opts.defaultPath || null;
  let i = 0;
  let sysState: DiffParserState = { phase: 'outside', line: 0 };
  const toPhase = (phase: DiffParserPhase, at: number): void => {
    sysState = transitionDiffPhase({ ...sysState, line: at + 1 }, phase, at + 1);
  };

  while (i < lines.length) {
    const line = lines[i];
    if (!/^<<<<<<</.test(line)) {
      const p = extractPathHint(line);
      if (p) pendingPath = p;
      i++;
      continue;
    }
    if (sysState.phase === 'search-new' || sysState.phase === 'search-old') toPhase('outside', i);
    toPhase('search-old', i);
    const inline = /^<<<<<<<\s*(?:SEARCH|OLD|ORIGINAL)\s+(.+)$/i.exec(line);
    const path = inline ? unquote(inline[1].trim()) : pendingPath;
    const oldSegments: string[][] = [[]];
    const newSegments: string[][] = [[]];
    let oldMarked = false;
    let newMarked = false;
    i++;
    const isSearchMarker = (text: string): boolean => {
      // Python/YAML `...` can be real content in a SEARCH block; comment-shaped
      // placeholders (`// ... existing code ...`) remain omission markers.
      const trimmed = text.trim();
      if (/^(?:\.{3,}|…+)$/.test(trimmed)) return false;
      return isOmissionMarker(text);
    };
    while (i < lines.length && !/^=======/.test(lines[i])) {
      const oldLine = lines[i]!;
      if (isSearchMarker(oldLine)) {
        warnOmissionMarker(warnings, oldLine);
        oldMarked = true;
        oldSegments.push([]);
      } else {
        oldSegments[oldSegments.length - 1]!.push(oldLine);
      }
      i++;
    }
    if (i >= lines.length) { warnings.push('unterminated SEARCH block'); toPhase('done', i); break; }
    toPhase('search-new', i);
    i++; // =======
    while (i < lines.length && !/^>>>>>>>/.test(lines[i])) {
      const newLine = lines[i]!;
      if (isSearchMarker(newLine)) {
        warnOmissionMarker(warnings, newLine);
        newMarked = true;
        newSegments.push([]);
      } else {
        newSegments[newSegments.length - 1]!.push(newLine);
      }
      i++;
    }
    i++; // >>>>>>>
    const oldLines = oldSegments.flat();
    const newLines = newSegments.flat();
    let hunks: Hunk[];
    if (!oldMarked && !newMarked) {
      const changes: Change[] = [
        ...oldLines.map((text) => ({ type: 'del', text } as Change)),
        ...newLines.map((text) => ({ type: 'add', text } as Change)),
      ];
      hunks = [{ changes, header: null, startOld: null, startNew: null }];
    } else {
      if (oldSegments.length !== newSegments.length) {
        warnings.push('omission markers differ between SEARCH and REPLACE; segments were paired by position');
      }
      hunks = [];
      const count = Math.max(oldSegments.length, newSegments.length);
      for (let s = 0; s < count; s += 1) {
        const oldSeg = oldSegments[s] ?? [];
        const newSeg = newSegments[s] ?? [];
        if (!oldSeg.length && !newSeg.length) continue;
        if (oldSeg.length === newSeg.length && oldSeg.every((lineText, i) => lineText === newSeg[i])) continue;
        if (!oldSeg.length && newSeg.length) {
          warnings.push('skipped an ellipsis-separated insertion with no real context line (insertion point is ambiguous); add an existing line above or below the insertion so it can be anchored');
          continue;
        }
        const changes: Change[] = [
          ...oldSeg.map((text) => ({ type: 'del', text } as Change)),
          ...newSeg.map((text) => ({ type: 'add', text } as Change)),
        ];
        hunks.push({ changes, header: null, startOld: null, startNew: null });
      }
    }
    if (hunks.length) {
      ops.push({
        kind: 'update',
        path: path || opts.defaultPath || null,
        hunks,
        ...(path || opts.defaultPath ? {} : { unresolved: true }),
      });
    }
  }
  toPhase('done', lines.length);
  return { ops, format: 'search-replace' };
}

/* ------------------------------ whole file -------------------------------- */

function parseWholeFile(lines: readonly string[], warnings: string[], norm: NormalizeResult, opts: Opts): ParseOut {
  let path: string | null = null;
  let start = 0;
  for (let i = 0; i < Math.min(lines.length, 6); i++) {
    const p = extractPathHint(lines[i]);
    if (p) { path = p; start = i + 1; break; }
  }
  if (!path) return { ops: [], format: 'whole-file' };

  let contentLines = lines.slice(start);
  const heredoc = /<<['"]?(\w+)['"]?/.exec(lines[start - 1] || '');
  if (heredoc) {
    const end = contentLines.findIndex((l) => l.trim() === heredoc[1]);
    if (end >= 0) contentLines = contentLines.slice(0, end);
  }
  const content = contentLines.join('\n').replace(/\n+$/, '') + '\n';
  if (!content.trim()) warnings.push('whole-file payload is empty');
  return { ops: [{ kind: 'write', path, content }], format: 'whole-file' };
}
