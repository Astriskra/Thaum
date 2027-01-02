// Apply parsed ops to the real filesystem. Shared by the CLI and the MCP
// server so both honour the same path containment, re-anchoring and journaling
// rules. This is the only module that writes files.
//
// Guarantees:
//   * validation is done entirely in memory first; a bad op writes nothing;
//   * `add` never clobbers, `write` always overwrites, `move` never lands on
//     an existing target unless `force`;
//   * an ambiguous anchor is re-anchored (grown context), not blindly applied;
//   * the dominant EOL and any BOM are preserved, binary files are refused;
//   * containment is checked through symlinks, not just lexically;
//   * writes are temp-file + rename, with a backup and a journal entry under
//     `.thaum/` so `recover` can undo a crashed run.

import {
  readFileSync, writeFileSync, existsSync, mkdirSync, rmSync, renameSync,
  chmodSync, realpathSync, unlinkSync, linkSync, lstatSync, openSync, fsyncSync, closeSync, readSync,
  readlinkSync, symlinkSync, statSync, appendFileSync,
} from 'node:fs';
import { resolve, dirname, relative, isAbsolute, basename, join, sep } from 'node:path';
import { uptime as osUptime } from 'node:os';
import { createHash } from 'node:crypto';
import { applyOpsToText } from './anchors.js';
import { matchLines } from './merge3.js';
import { plural } from './plural.js';
import { resolveContainedPath } from './automata.js';
import { simulateUpdate } from './update-oracle.js';
import { validateOpShape } from './calculus.js';
import { detectProfile } from './lang-profile.js';
import {
  classifyFileRole, isExcludedFileRole, isExplicitlyAllowedTarget, excludedTargetNotice,
} from './file-role.js';
import { reviewOps } from './review.js';
import { lshBands, lshBandSimilarity } from './similarity.js';
import {
  journalDir, journalEntries, auditJournal, readJournal, appendJournal, lookupIdem, recordIdem, journalSignature,
  scanJournalRowsReverse, JOURNAL_SCHEMA_VERSION, journalPathIndexMap, OPS_INLINE_LIMIT,
  writeJournalOpsBlob, readJournalOpsBlob, decodeJournalRowMeta,
  type JournalBeforeKind, type JournalAfterKind,
} from './journal.js';

const sha1 = (buf: unknown): string => createHash('sha1').update(buf as any).digest('hex');
const sha256 = (buf: unknown): string => createHash('sha256').update(buf as string | Buffer).digest('hex');
// One decoder for every read: TextDecoder with these options is stateless.
const UTF8_DECODER = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
let txnSeq = 0;

export type FileHashState =
  | { status: 'present'; hash: string }
  | { status: 'absent' }
  | { status: 'unreadable'; code: string; message: string };

/**
 * Discriminated image of one filesystem path, used for the before/after sides
 * of a staged plan. Keeping absent, regular file and symlink as separate
 * variants prevents impossible field combinations (e.g. deleted + symlink).
 */
export type FileImage =
  | { kind: 'absent'; abs: string }
  | {
      kind: 'file'; abs: string; bytes: Buffer | null; text: string | null;
      mode: number | null; bom: boolean; eol: string; binary: boolean; invalidUtf8: boolean;
    }
  | {
      kind: 'symlink'; abs: string; target: string; bytes: Buffer | null;
      mode: number | null; dangling: boolean;
    };

/** Explicit apply transaction lifecycle; transitions are checked in one table. */
export type TxnPhase =
  | 'idle' | 'locked' | 'checked' | 'prepared' | 'begun' | 'staging' | 'staged'
  | 'journaled' | 'committing' | 'verifying' | 'committed'
  | 'rolling-back' | 'aborted' | 'failed';

export const TXN_PHASE_TRANSITIONS: Readonly<Record<TxnPhase, readonly TxnPhase[]>> = {
  idle: ['locked', 'aborted', 'failed'],
  locked: ['checked', 'prepared', 'aborted', 'failed'],
  checked: ['prepared', 'aborted', 'failed'],
  prepared: ['begun', 'aborted', 'failed'],
  begun: ['staging', 'aborted', 'failed'],
  staging: ['staged', 'aborted', 'failed'],
  staged: ['journaled', 'aborted', 'failed'],
  journaled: ['committing', 'aborted', 'failed'],
  committing: ['verifying', 'rolling-back', 'failed'],
  verifying: ['committed', 'rolling-back', 'failed'],
  committed: [],
  'rolling-back': ['aborted', 'failed'],
  aborted: [],
  failed: [],
};

export function legalTxnTransition(from: TxnPhase, to: TxnPhase): boolean {
  return TXN_PHASE_TRANSITIONS[from].includes(to);
}

export class TxnPhaseMachine {
  phase: TxnPhase = 'idle';
  readonly trail: TxnPhase[] = ['idle'];
  transition(to: TxnPhase): void {
    if (!legalTxnTransition(this.phase, to)) {
      throw new Error(`illegal transaction phase transition ${this.phase} -> ${to}`);
    }
    this.phase = to;
    this.trail.push(to);
  }
}

/** Snapshot the canonical pre-image of a FileState. */
function beforeImageOf(st: FileState): FileImage {
  return st.before;
}

/** Snapshot the intended post-image (null nextBuf means delete/absent). */
function afterImageOf(st: FileState, nextBuf: Buffer | null, symlinkTarget?: string): FileImage {
  if (symlinkTarget !== undefined) {
    return {
      kind: 'symlink',
      abs: st.abs,
      target: symlinkTarget,
      bytes: null,
      mode: st.mode,
      dangling: false,
    };
  }
  if (nextBuf == null) return { kind: 'absent', abs: st.abs };
  return {
    kind: 'file',
    abs: st.abs,
    bytes: nextBuf,
    text: st.text,
    mode: st.mode,
    bom: st.bom,
    eol: st.eol,
    binary: false,
    invalidUtf8: false,
  };
}

/**
 * Read a file's hash without conflating absence with permission/IO errors.
 * `ENOENT`/`ENOTDIR` means absent; EACCES/EISDIR/other errors are unreadable.
 */
export function fileHashState(abs: string): FileHashState {
  try {
    return { status: 'present', hash: sha1(readFileSync(abs)) };
  } catch (err) {
    const e = err as NodeJS.ErrnoException;
    if (e.code === 'ENOENT' || e.code === 'ENOTDIR') return { status: 'absent' };
    return { status: 'unreadable', code: e.code || 'ERROR', message: e.message };
  }
}

/** sha1 of a file's bytes, or null when it does not exist. Throws on unreadable. */
export function fileHash(abs: string): string | null {
  const state = fileHashState(abs);
  if (state.status === 'present') return state.hash;
  if (state.status === 'absent') return null;
  const err = new Error(`cannot read ${abs}: ${state.code || state.message}`) as NodeJS.ErrnoException;
  err.code = state.code;
  throw err;
}

/** The hash a plan recorded for a file it read, or null when it did not exist. */
export function preImageHash(original: Buffer | null): string | null {
  return original ? sha1(original) : null;
}

function isMissingPathError(err: unknown): boolean {
  const code = (err as NodeJS.ErrnoException | null)?.code;
  return code === 'ENOENT' || code === 'ENOTDIR';
}

/** Remove a file/symlink; absent is a no-op, but directories and real errors throw. */
function removePathStrict(abs: string): boolean {
  let ls;
  try { ls = lstatSync(abs); } catch (err) { if (isMissingPathError(err)) return false; throw err; }
  if (ls.isDirectory()) throw new Error('path is a directory; refusing to remove it as a file');
  rmSync(abs, { force: true });
  return true;
}

function wasDeletedByJournal(root: string, relPath: string): boolean {
  try {
    const index = journalPathIndexMap(root);
    if (index) {
      const entry = index.get(relPath);
      if (!entry) return false;
      return entry.after == null && entry.op === 'delete';
    }
    const entries = readJournal(root).entries;
    for (let i = entries.length - 1; i >= 0; i -= 1) {
      const row = entries[i] as Record<string, unknown> | undefined;
      if (!row || row.path !== relPath) continue;
      return row.after == null && row.op === 'delete';
    }
  } catch { /* unreadable journal is handled by the normal validation path */ }
  return false;
}

/** Resolve the recorded ops for a transaction from inline rows or a verified blob. */
function recordedOpsFor(
  root: string,
  groupRows: ReadonlyArray<Record<string, any>>,
): { ops?: Op[]; error?: string } {
  const inline = groupRows.find((r) => Array.isArray(r.ops));
  if (inline) return { ops: inline.ops as Op[] };
  const blobRow = groupRows.find((r) => typeof r.opsBlob === 'string');
  if (!blobRow) return {};
  const blob = readJournalOpsBlob(root, blobRow.opsBlob);
  if (!blob.ok) return { error: blob.reason };
  return { ops: blob.ops as Op[] };
}

/**
 * Put already-committed files back to the pre-image they were planned against,
 * newest first. Returns the paths that could not be restored.
 *
 * This is the rollback half of a commit. The journal has already recorded the
 * transaction by the time this runs, so restoring here is idempotent with
 * `recover`: whichever of the two finishes the job, the bytes end up the same.
 */
export function restorePreImages(
  rows: ReadonlyArray<{
    abs: string;
    rel: string;
    original: Buffer | null;
    mode?: number | null;
    beforeSymlink?: string | null;
    beforeKind?: JournalBeforeKind;
  }>,
): string[] {
  const failed: string[] = [];
  for (const row of rows) {
    try {
      const kind = row.beforeKind;
      if (kind === 'file') {
        if (!row.original) throw new Error('file pre-image missing bytes');
        try {
          if (lstatSync(row.abs).isSymbolicLink()) rmSync(row.abs, { force: true });
        } catch (err) { if (!isMissingPathError(err)) throw err; }
        writeAtomic(row.abs, row.original, row.mode ?? null);
      } else if (kind === 'absent') {
        removePathStrict(row.abs);
      } else if (kind === 'symlink' && typeof row.beforeSymlink === 'string' && row.beforeSymlink.length > 0) {
        removePathStrict(row.abs);
        mkdirSync(dirname(row.abs) || '.', { recursive: true });
        symlinkSync(row.beforeSymlink, row.abs);
        if (row.original) {
          const targetAbs = isAbsolute(row.beforeSymlink)
            ? row.beforeSymlink
            : resolve(dirname(row.abs), row.beforeSymlink);
          writeAtomic(targetAbs, row.original, row.mode ?? null);
        }
      } else if (typeof row.beforeSymlink === 'string' && row.beforeSymlink.length > 0) {
        removePathStrict(row.abs);
        mkdirSync(dirname(row.abs) || '.', { recursive: true });
        symlinkSync(row.beforeSymlink, row.abs);
        if (row.original) {
          const targetAbs = isAbsolute(row.beforeSymlink)
            ? row.beforeSymlink
            : resolve(dirname(row.abs), row.beforeSymlink);
          writeAtomic(targetAbs, row.original, row.mode ?? null);
        }
      } else if (row.original) {
        try {
          if (lstatSync(row.abs).isSymbolicLink()) rmSync(row.abs, { force: true });
        } catch (err) { if (!isMissingPathError(err)) throw err; }
        writeAtomic(row.abs, row.original, row.mode ?? null);
      } else {
        removePathStrict(row.abs);
      }
    } catch {
      failed.push(row.rel);
    }
  }
  return failed;
}

/** A plan that is no longer safe to land: the bytes moved since it was made. */
export interface ApplyConflict {
  path: string;
  /** The pre-image hash the plan was made against, or `absent`. */
  expected: string;
  /** The hash found now, or null when the file is gone/unreadable. */
  actual: string | null;
  reason: 'changed-since-plan' | 'changed-since-read' | 'unreadable';
  /** Filesystem error code/detail when reason is `unreadable`. */
  unreadable?: string;
}

declare const landedBrand: unique symbol;
/** Number of mutating changes that actually landed; distinct from planned. */
export type Landed = number & { readonly [landedBrand]: true };
export const NO_LANDED: Landed = 0 as Landed;

/** Construct a landed count only when a plan actually committed changes. */
export function landedCount(value: number): Landed {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error(`landed count must be a non-negative safe integer, got ${value}`);
  }
  return value as Landed;
}

/** Stable machine-readable failure codes for structured apply/recovery reports. */
export type ApplyFailureCode =
  | 'ambiguous' | 'stale' | 'binary' | 'invalid-utf8' | 'dangling-symlink'
  | 'already-exists' | 'not-found' | 'no-hunks' | 'nul-content'
  | 'outside-root' | 'invalid-path' | 'duplicate-target' | 'move-self'
  | 'context-free' | 'eof-append' | 'unreadable' | 'special-file'
  | 'invalid-op' | 'invalid-mode'
  | 'conflict' | 'stale-plan' | 'lock' | 'journal' | 'legacy-journal'
  | 'backup-mismatch' | 'commit-failed' | 'review' | 'unknown';

export interface ApplyFailure {
  path: string;
  code: ApplyFailureCode;
  detail: string;
}

function failurePathFromMessage(detail: string): string {
  const patterns: RegExp[] = [
    /oldString matches \d+ regions in (.+?)(?:;|$)/,
    /oldString not found in (.+)$/,
    /^(.+?) is a binary file/,
    /^(.+?) is not valid UTF-8/,
    /^(.+?) is a dangling symlink/,
    /^(.+?) already exists/,
    /^move target (.+?) already exists/,
    /^cannot (?:update|delete) (.+?): file does not exist/,
    /^cannot move (.+?): file does not exist/,
    /^update (.+?)(?::| has no hunks)/,
    /^(.+?): content contains NUL/,
    /^refusing path outside root: (.+)$/,
    /^refusing move target outside root: (.+)$/,
    /^duplicate real target (.+?) \(/,
    /^cannot move (.+?) onto itself/,
    /context-free insertion to (.+?) without/,
    /end-of-file append to (.+)$/,
    /^cannot read (.+?):/,
    /^(?:add|write|update|delete|move)\s+([^:]+):/,
    /for ([^:]+):$/,
    /for (.+?):/,
  ];
  for (const re of patterns) {
    const m = re.exec(detail);
    if (m && m[1]) return canonicalRelPath(m[1]);
  }
  return '';
}

export function classifyApplyFailure(detail: string, pathHint = ''): ApplyFailure {
  const d = String(detail ?? '');
  const code: ApplyFailureCode =
    /oldString matches \d+ regions/i.test(d) ? 'ambiguous'
      : /invalid file mode/i.test(d) ? 'invalid-mode'
      : /has no content|has no concrete path|has no path|not an operation|is not resolved|operation .* has no path/i.test(d) ? 'invalid-op'
      : /oldString not found|old text is not present/i.test(d) ? 'stale'
        : /\bbinary file\b/i.test(d) ? 'binary'
          : /not valid UTF-8/i.test(d) ? 'invalid-utf8'
            : /dangling symlink/i.test(d) ? 'dangling-symlink'
              : /already exists/i.test(d) ? 'already-exists'
                : /has no hunks/i.test(d) ? 'no-hunks'
                  : /content contains NUL/i.test(d) ? 'nul-content'
                    : /outside root|escapes root/i.test(d) ? 'outside-root'
                      : /invalid (?:move )?path contains NUL/i.test(d) ? 'invalid-path'
                        : /duplicate real target/i.test(d) ? 'duplicate-target'
                          : /onto itself/i.test(d) ? 'move-self'
                            : /context-free insertion/i.test(d) ? 'context-free'
                              : /end-of-file append/i.test(d) ? 'eof-append'
                                : /special file|FIFO\/socket\/device/i.test(d) ? 'special-file'
                                  : /cannot read|unreadable/i.test(d) ? 'unreadable'
                                    : /legacy v1 symlink row/i.test(d) ? 'legacy-journal'
                                      : /backup .* does not match its content address|backup is missing|backup is unreadable|malformed v2 journal row/i.test(d) ? 'backup-mismatch'
                                        : /CONFLICT |changed since that transaction|drifted/i.test(d) ? 'conflict'
                                          : /another apply is running|apply lock/i.test(d) ? 'lock'
                                            : /journal .* could not be read/i.test(d) ? 'journal'
                                              : /could not restore .* half-applied|rolled back .* file/i.test(d) ? 'commit-failed'
                                                : /file does not exist|does not exist/i.test(d) ? 'not-found'
                                                  : /review/i.test(d) ? 'review'
                                                    : 'unknown';
  const path = pathHint || failurePathFromMessage(d);
  return { path: canonicalRelPath(path), code, detail: d };
}

function structuredFailures(errors: readonly string[]): ApplyFailure[] {
  return errors.map((detail) => classifyApplyFailure(detail)).filter((f) => f.detail.length > 0);
}

/** What `applyOpsToDisk` reports, whether it wrote or refused. */
export interface ApplyResult {
  /** Number of mutating changes that actually landed; NO_LANDED on dry-run/refusal. */
  applied: Landed;
  /** Number of mutating changes planned in memory (even when refused/dry-run). */
  planned?: number;
  dryRun: boolean;
  results: Array<Record<string, unknown>>;
  errors: string[];
  /** Machine-readable structured form of `errors`; `errors` remains the rendered text. */
  failures?: ApplyFailure[];
  /** True when every landed post-image was read back and matched after commit. */
  verified?: boolean;
  verification?: { checked: number; mismatches: number };
  blocked?: boolean;
  journal?: string;
  idempotent?: boolean;
  conflicts?: ApplyConflict[];
  excluded?: Array<{ path: string; role: string; reason: string }>;
  /** Non-blocking LSH hint pointing at a similar earlier transaction. */
  nearDuplicateHints?: Array<{ idem: string; txn?: string; similarity: number; bandMatches: number; source: 'lsh-hint' }>;
}

/**
 * Normalize a caller's pre-image expectations: a `Map` or a plain object of
 * repo-relative path -> sha1 hex. `absent`/`missing`/`none` means "this file
 * must not exist", which is how a create-only plan states its precondition.
 */
function expectationMap(value: unknown): Map<string, string> {
  const out = new Map<string, string>();
  if (!value) return out;
  const entries: Array<[string, unknown]> = value instanceof Map
    ? [...(value as Map<string, unknown>)]
    : Object.entries(value as Record<string, unknown>);
  for (const [rawPath, rawWant] of entries) {
    if (typeof rawPath !== 'string' || !rawPath || rawPath.includes('\0')) continue;
    const want = String(rawWant ?? '').trim().toLowerCase();
    if (!want) continue;
    const path = canonicalRelPath(rawPath);
    out.set(path, want === 'absent' || want === 'missing' || want === 'none' ? 'absent' : want);
  }
  return out;
}

/**
 * Resolve a repo-relative path and refuse anything that escapes the root,
 * including through a symlinked ancestor.
 */
function isEscapeRel(rel: string): boolean {
  return rel === '..' || rel.startsWith(`..${sep}`) || rel.startsWith('../') || isAbsolute(rel);
}

/** Canonical repo-relative key for expectation/hash joins (NFC, slash, no ./). */
function canonicalRelPath(value: unknown): string {
  return String(value ?? '').normalize('NFC').replace(/\\/g, '/').replace(/^\.\//, '');
}

export function containedPath(root: string, p: string): string | null {
  const raw = String(p ?? '');
  if (!raw || raw.includes('\0')) return null;
  const base = resolve(root);
  const lexical = resolveContainedPath(raw, root, { rejectMeta: false });
  if (lexical.verdict !== 'inside' || !lexical.abs) return null;
  const abs = lexical.abs;
  if (resolve(abs) === base) return null;

  let probe = abs;
  const tail = [];
  while (!existsSync(probe)) {
    const parent = dirname(probe);
    if (parent === probe) break;
    tail.unshift(basename(probe));
    probe = parent;
  }
  let realProbe;
  let realBase;
  try {
    realProbe = realpathSync(probe);
    realBase = realpathSync(base);
  } catch {
    return null;
  }
  const realAbs = tail.length ? resolve(realProbe, ...tail) : realProbe;
  const realRel = relative(realBase, realAbs);
  if (!realRel || isEscapeRel(realRel)) return null;
  return abs;
}

/** One file read back from disk, before and after an edit. */
export interface ReadText {
  binary: boolean;
  buf: Buffer;
  text?: string;
  bom?: boolean;
  eol?: string;
  /** One terminator per line, in order; '' for a final line without newline. */
  terminators?: EolTerminator[];
  mixedEol?: boolean;
  invalidUtf8?: boolean;
}

export type EolTerminator = '' | '\n' | '\r\n' | '\r';

export interface TextLayout {
  /** LF-normalized text (one newline per original line terminator). */
  normalized: string;
  terminators: EolTerminator[];
}

function isEolTerminator(value: unknown): value is EolTerminator {
  return value === '' || value === '\n' || value === '\r\n' || value === '\r';
}

/** Scan raw text into normalized LF text plus its exact per-line terminator vector. */
export function textLayoutOf(raw: string): TextLayout {
  const lines: string[] = [];
  const terminators: EolTerminator[] = [];
  let start = 0;
  let i = 0;
  while (i < raw.length) {
    const c = raw.charCodeAt(i);
    if (c === 13 || c === 10) {
      lines.push(raw.slice(start, i));
      if (c === 13 && raw.charCodeAt(i + 1) === 10) { terminators.push('\r\n'); i += 2; }
      else if (c === 13) { terminators.push('\r'); i += 1; }
      else { terminators.push('\n'); i += 1; }
      start = i;
      continue;
    }
    i += 1;
  }
  if (start < raw.length) {
    lines.push(raw.slice(start));
    terminators.push('');
  }
  const normalized = lines.length
    ? `${lines.join('\n')}${terminators[terminators.length - 1] !== '' ? '\n' : ''}`
    : '';
  return { normalized, terminators };
}

function splitNormalizedLines(normalized: string): { lines: string[]; trailingNewline: boolean } {
  if (!normalized) return { lines: [], trailingNewline: false };
  const trailingNewline = normalized.endsWith('\n');
  const lines = normalized.split('\n');
  if (trailingNewline) lines.pop();
  return { lines, trailingNewline };
}

function uniformTerminatorsFor(normalized: string, eol: string): EolTerminator[] {
  const { lines, trailingNewline } = splitNormalizedLines(normalized);
  const sep: EolTerminator = isEolTerminator(eol) && eol !== '' ? eol : '\n';
  return lines.map((_line, idx) => (idx < lines.length - 1 || trailingNewline ? sep : ''));
}

export function hasMixedTerminators(terminators: readonly EolTerminator[] | undefined): boolean {
  if (!terminators) return false;
  const seen = new Set<EolTerminator>();
  for (const t of terminators) if (t !== '') seen.add(t);
  return seen.size > 1;
}

/** Encode normalized LF text using an exact per-line terminator vector. */
export function encodeWithTerminators(
  text: unknown,
  terminators: readonly EolTerminator[] | undefined,
  opts: { bom?: boolean; eol?: string } = {},
): string {
  const normalized = String(text ?? '');
  const bom = opts.bom === true ? '\uFEFF' : '';
  if (!normalized) return bom;
  const { lines, trailingNewline } = splitNormalizedLines(normalized);
  const sep: EolTerminator = isEolTerminator(opts.eol) && opts.eol !== '' ? opts.eol : '\n';
  const vector = terminators && terminators.length === lines.length
    ? terminators
    : uniformTerminatorsFor(normalized, sep);
  let out = bom;
  for (let i = 0; i < lines.length; i += 1) {
    out += lines[i]!;
    let term = vector[i] ?? (i < lines.length - 1 || trailingNewline ? sep : '');
    if (i < lines.length - 1 && term === '') term = sep;
    if (i === lines.length - 1 && !trailingNewline) term = '';
    out += term;
  }
  return out;
}

/** Compact journal encoding of a terminator vector: one digit per line. */
export function encodeTerminatorVector(terminators: readonly EolTerminator[]): string {
  return terminators.map((t) => (t === '' ? '0' : t === '\n' ? '1' : t === '\r\n' ? '2' : '3')).join('');
}

export function decodeTerminatorVector(code: unknown): EolTerminator[] | undefined {
  if (typeof code !== 'string' || !/^[0-3]*$/.test(code)) return undefined;
  const out: EolTerminator[] = [];
  for (const ch of code) out.push(ch === '0' ? '' : ch === '1' ? '\n' : ch === '2' ? '\r\n' : '\r');
  return out;
}

/**
 * Map a pre-edit terminator vector through a text update.
 *
 * Surviving lines keep their exact original terminators. Replaced lines inherit
 * the terminator of the displaced line (one-for-one) so editing line content
 * never rewrites its ending; inserted lines use the file's dominant EOL. The
 * final boundary always matches whether the edited text ends in a newline.
 */
export function deriveTerminators(
  beforeText: string,
  beforeTerminators: readonly EolTerminator[] | undefined,
  afterText: string,
  dominantEol: string,
): EolTerminator[] {
  const before = splitNormalizedLines(beforeText);
  const after = splitNormalizedLines(afterText);
  const sep: EolTerminator = isEolTerminator(dominantEol) && dominantEol !== '' ? dominantEol : '\n';
  const aTerms: readonly EolTerminator[] = beforeTerminators && beforeTerminators.length === before.lines.length
    ? beforeTerminators
    : uniformTerminatorsFor(beforeText, sep);
  const out: EolTerminator[] = new Array(after.lines.length);
  const matches = matchLines(before.lines, after.lines);
  const pairs = [...matches.entries()].sort((x, y) => x[0] - y[0]);
  const fillGap = (aLo: number, aHi: number, bLo: number, bHi: number): void => {
    const oldCount = aHi - aLo;
    for (let j = bLo; j < bHi; j += 1) {
      const k = j - bLo;
      out[j] = k < oldCount ? aTerms[aLo + k]! : sep;
    }
  };
  let aiPrev = 0;
  let biPrev = 0;
  for (const [ai, bi] of pairs) {
    fillGap(aiPrev, ai, biPrev, bi);
    out[bi] = aTerms[ai]!;
    aiPrev = ai + 1;
    biPrev = bi + 1;
  }
  fillGap(aiPrev, before.lines.length, biPrev, after.lines.length);
  for (let j = 0; j < after.lines.length; j += 1) {
    const last = j === after.lines.length - 1;
    if (!last) {
      if (out[j] === '') out[j] = sep;
    } else {
      if (after.trailingNewline) {
        if (out[j] === '') out[j] = sep;
      } else {
        out[j] = '';
      }
    }
  }
  return out;
}

function unusedEolTie(_text: string): boolean { return false; }
void unusedEolTie;

export type EolKind = 'lf' | 'crlf' | 'cr';
export interface EolProfile {
  kind: EolKind;
  separator: '\n' | '\r\n' | '\r';
}

export function detectEolProfile(text: string): EolProfile {
  let crlf = 0;
  let lf = 0;
  let cr = 0;
  for (let i = 0; i < text.length; i += 1) {
    const c = text.charCodeAt(i);
    if (c === 10) {
      if (i > 0 && text.charCodeAt(i - 1) === 13) crlf += 1;
      else lf += 1;
    } else if (c === 13 && text.charCodeAt(i + 1) !== 10) {
      cr += 1;
    }
  }
  if (cr > 0 && cr >= lf && cr > crlf) return { kind: 'cr', separator: '\r' };
  if (crlf > 0 && crlf >= lf) return { kind: 'crlf', separator: '\r\n' };
  return { kind: 'lf', separator: '\n' };
}

export function eolProfileOf(eol: string): EolProfile {
  if (eol === '\r') return { kind: 'cr', separator: '\r' };
  if (eol === '\r\n') return { kind: 'crlf', separator: '\r\n' };
  return { kind: 'lf', separator: '\n' };
}

function detectEol(text: string): string {
  return detectEolProfile(text).separator;
}

/** One read path: decode, classify EOL, and normalize through the profile chain. */
export function normalizeTextForProfile(text: string, profile: EolProfile): string {
  if (profile.kind === 'lf') return text;
  if (profile.kind === 'crlf') return text.replace(/\r?\n/g, '\n');
  return text.replace(/\r\n?/g, '\n');
}

export function denormalizeTextForProfile(text: string, profile: EolProfile): string {
  return profile.kind === 'lf' ? text : text.replace(/\n/g, profile.separator);
}

function readTextFile(abs: string): ReadText {
  const buf = readFileSync(abs);
  if (buf.includes(0)) return { binary: true, buf };
  let decoded: string;
  try {
    decoded = UTF8_DECODER.decode(buf);
  } catch {
    return { binary: true, buf, invalidUtf8: true };
  }
  const bom = decoded.charCodeAt(0) === 0xfeff;
  const text = bom ? decoded.slice(1) : decoded;
  const profile = detectEolProfile(text);
  const layout = textLayoutOf(text);
  return {
    binary: false,
    buf,
    text: layout.normalized,
    bom,
    eol: profile.separator,
    terminators: layout.terminators,
    mixedEol: hasMixedTerminators(layout.terminators),
  };
}

function encodeText(text: unknown, { bom = false, eol = '\n' }: { bom?: boolean; eol?: string } = {}): string {
  const profile = eolProfileOf(eol);
  return `${bom ? '\uFEFF' : ''}${denormalizeTextForProfile(String(text), profile)}`;
}

/** Canonical LF text for write/add content; every consumer uses this boundary. */
function canonicalContent(raw: unknown): string {
  return String(raw ?? '').replace(/\r\n?/g, '\n');
}

/**
 * Replace a file's bytes atomically.
 *
 * Three things the naive write-temp-then-rename gets wrong, all fixed here:
 *
 *   * a symlinked target is *replaced by* the rename, so the link's target is
 *     never updated and the link is lost — resolve it first and write the
 *     target, which `containedPath` already validated through `realpath`;
 *   * the new file is created with the process umask, so 0755 or 0600 silently
 *     became 0644 on every edit — carry the original mode across;
 *   * a rename can be durable while the data behind it is not — fsync the temp
 *     before the rename and the directory after it.
 */
let tmpSeq = 0;

function writeAtomic(abs: string, content: string | Buffer, mode?: number | null): void {
  mkdirSync(dirname(abs) || '.', { recursive: true });
  let target = abs;
  let originalMode = mode ?? null;
  try {
    const st = lstatSync(abs);
    if (st.isSymbolicLink()) target = realpathSync(abs);
    if (originalMode == null) originalMode = statModeOf(target);
  } catch { /* target does not exist yet: nothing to preserve */ }

  const tmp = `${target}.thaum-${process.pid}-${Date.now()}-${(++tmpSeq).toString(36)}.tmp`;
  try {
    const fd = openSync(tmp, 'w', originalMode == null ? 0o666 : originalMode);
    try {
      writeFileSync(fd, content);
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
    if (originalMode != null) {
      try { chmodSync(tmp, originalMode); } catch { /* best effort: ownership */ }
    }
    renameSync(tmp, target);
    try {
      const dirFd = openSync(dirname(target) || '.', 'r');
      try { fsyncSync(dirFd); } finally { closeSync(dirFd); }
    } catch { /* directory fsync is best effort on some platforms */ }
  } catch (err) {
    try { rmSync(tmp, { force: true }); } catch { /* already gone */ }
    throw err;
  }
}

/**
 * Read a file mode from anything a caller might hand us: a number (either a
 * plain permission mask or a full `fs.Stats.mode` like 33188), an octal string
 * ("0755", "755", "100644"), or an `op.modeChange` payload.
 *
 * The old implementation sliced the last four *decimal* digits and re-parsed
 * them as octal, so a stat mode 33188 became "3188" and parsed as 0o310 — a
 * permission change nobody asked for.
 */
export function modeNumber(mode: unknown): number | null {
  if (mode == null || mode === '') return null;
  if (typeof mode === 'number' && Number.isFinite(mode)) {
    return mode & 0o7777;
  }
  const text = String(mode).trim().replace(/^0o/i, '');
  if (!/^[0-7]+$/.test(text)) return null;
  // A full stat mode in octal ("100644") carries the file-type bits in its
  // leading digit; the permission mask is what we want.
  const n = parseInt(text.length > 4 ? text.slice(-4) : text, 8);
  return Number.isFinite(n) ? n : null;
}

/**
 * Where a write to `abs` must actually land.
 *
 * `rename` replaces a symlink with a regular file, so writing to a linked path
 * used to silently destroy the link and leave its target untouched.
 * `containedPath` has already validated the *resolved* target, so following the
 * link here stays inside the root.
 */
function resolveWriteTarget(abs: string): string {
  try {
    if (lstatSync(abs).isSymbolicLink()) return realpathSync(abs);
  } catch {
    // Does not exist: there is no link to follow.
  }
  return abs;
}

/** Permission bits of an existing path, or null when it cannot be stat'ed. */
function statModeOf(abs: string): number | null {
  try {
    return lstatSync(abs).mode & 0o7777;
  } catch {
    return null;
  }
}

/* --------------------------------- journal -------------------------------- */

export { journalDir, journalEntries, auditJournal };
export { repairJournalWithEcc } from './journal-ecc.js';

function backupBuffer(root: string, buf: Buffer): string {
  const dir = join(journalDir(root), 'backups');
  mkdirSync(dir, { recursive: true });
  const h = sha1(buf);
  const file = join(dir, h);
  if (!existsSync(file)) {
    const tmp = `${file}.${process.pid}.${Date.now().toString(36)}.${(++tmpSeq).toString(36)}.tmp`;
    try {
      const fd = openSync(tmp, 'w', 0o600);
      try {
        writeFileSync(fd, buf);
        fsyncSync(fd);
      } finally {
        closeSync(fd);
      }
      try { renameSync(tmp, file); } catch (err) {
        if (!existsSync(file)) throw err;
      }
    } finally {
      try { unlinkSync(tmp); } catch { /* temp already gone */ }
    }
    try {
      const dfd = openSync(dir, 'r');
      try { fsyncSync(dfd); } finally { closeSync(dfd); }
    } catch { /* directory fsync is best effort on some platforms */ }
  }
  return h;
}

/**
 * Latest pre-image per path, read from the content-addressed backups.
 *
 * A backup is the file exactly as it was before our last write, which is the
 * bytes the harness read when the patch was written. That makes it the base of a
 * three-way merge: base = pre-image, current = the file now, desired = the patch.
 * @returns {Map<string, string>} repo-relative path -> file text
 */
function verifiedBackupPath(root: string, name: string): { file: string; ok: boolean } {
  const file = join(journalDir(root), 'backups', String(name ?? ''));
  try {
    if (!name || !existsSync(file)) return { file, ok: false };
    const buf = readFileSync(file);
    return { file, ok: sha1(buf) === String(name) };
  } catch {
    return { file, ok: false };
  }
}

export type TxnState = 'begun' | 'committed' | 'aborted';

const TXN_STATE_TRANSITIONS: Readonly<Record<TxnState, readonly TxnState[]>> = {
  begun: ['committed', 'aborted'],
  committed: [],
  aborted: [],
};

/** Legal sidecar lifecycle transitions; legacy journals without begun rows skip this check. */
export function legalTxnStateTransition(from: TxnState | undefined, to: TxnState): boolean {
  if (from === undefined) return to === 'begun';
  return TXN_STATE_TRANSITIONS[from].includes(to);
}

function txnStateFile(root: string): string {
  return join(journalDir(root), 'txns.jsonl');
}

function appendTxnState(root: string, txn: string, state: TxnState): void {
  const previous = readTxnStates(root).get(txn);
  if (!legalTxnStateTransition(previous, state)) {
    throw new Error(`illegal transaction state transition for ${txn}: ${previous ?? 'none'} -> ${state}`);
  }
  const dir = journalDir(root);
  mkdirSync(dir, { recursive: true });
  const fd = openSync(txnStateFile(root), 'a');
  try {
    writeFileSync(fd, `${JSON.stringify({ txn, state, at: new Date().toISOString() })}\n`);
    fsyncSync(fd);
  } finally {
    closeSync(fd);
  }
}

/**
 * Recovery decision implied by the durable sidecar state. A begun transaction
 * may be rolled back or rolled forward; committed is never touched; aborted is
 * skipped; legacy rows with no sidecar state are committed by default.
 */
export type TxnRecoveryDecision = 'already-committed' | 'aborted' | 'rollback-or-rollforward' | 'unknown';

export function txnRecoveryDecision(state: TxnState | undefined): TxnRecoveryDecision {
  if (state === 'committed' || state === undefined) return 'already-committed';
  if (state === 'aborted') return 'aborted';
  return 'rollback-or-rollforward';
}

/**
 * Explicit transaction protocol owner: one checked phase machine plus the
 * durable sidecar state. Callers transition the phase and record durable state
 * through this object so the in-memory and on-disk lifecycles cannot diverge.
 */
export class TxnProtocol {
  private readonly machine = new TxnPhaseMachine();
  private durableState: TxnState | undefined;

  constructor(readonly root: string, readonly txn: string) {
    this.durableState = readTxnStates(root).get(txn);
  }

  /** Read-only view of the checked phase machine; callers use transition(). */
  get phase(): Readonly<{ phase: TxnPhase; readonly trail: readonly TxnPhase[] }> {
    return { phase: this.machine.phase, trail: [...this.machine.trail] };
  }

  get currentPhase(): TxnPhase {
    return this.machine.phase;
  }

  transition(to: TxnPhase): void {
    this.machine.transition(to);
  }

  begin(): void {
    this.transition('begun');
    this.record('begun');
  }

  markCommitted(): void {
    this.record('committed');
  }

  abort(): void {
    this.transition('aborted');
    this.record('aborted');
  }

  record(state: TxnState): void {
    if (this.durableState === state) return;
    appendTxnState(this.root, this.txn, state);
    this.durableState = state;
  }

  recoveryDecision(): TxnRecoveryDecision {
    return txnRecoveryDecision(this.durableState);
  }
}

interface TxnStateCacheEntry {
  dev: number;
  ino: number;
  /** Byte offset of the first not-yet-consumed byte. */
  offset: number;
  states: Map<string, TxnState>;
}
const txnStateCache = new Map<string, TxnStateCacheEntry>();
const TXN_STATE_CACHE_LIMIT = 16;

function applyTxnStateLines(text: string, states: Map<string, TxnState>): void {
  for (const line of text.split('\n')) {
    if (!line) continue;
    try {
      const row = JSON.parse(line);
      if (row && typeof row.txn === 'string' && (row.state === 'begun' || row.state === 'committed' || row.state === 'aborted')) {
        states.set(row.txn, row.state);
      }
    } catch { /* a damaged sidecar line is ignored; legacy rows remain committed-by-default */ }
  }
}

/** Last recorded lifecycle state per transaction (legacy journals have none). */
export function readTxnStates(root: string): Map<string, TxnState> {
  const file = txnStateFile(root);
  let st: ReturnType<typeof statSync>;
  try {
    st = statSync(file);
  } catch {
    txnStateCache.delete(file);
    return new Map();
  }
  let cached = txnStateCache.get(file);
  if (!cached || cached.dev !== st.dev || cached.ino !== st.ino || st.size < cached.offset) {
    cached = { dev: st.dev, ino: st.ino, offset: 0, states: new Map() };
  }
  if (st.size > cached.offset) {
    try {
      const len = st.size - cached.offset;
      const buf = Buffer.alloc(len);
      const fd = openSync(file, 'r');
      try {
        readSync(fd, buf, 0, len, cached.offset);
      } finally {
        closeSync(fd);
      }
      const text = buf.toString('utf8');
      const lastNl = text.lastIndexOf('\n');
      if (lastNl >= 0) {
        const complete = text.slice(0, lastNl + 1);
        applyTxnStateLines(complete, cached.states);
        cached.offset += Buffer.byteLength(complete, 'utf8');
        cached.states = new Map(cached.states);
      }
    } catch {
      return new Map(cached.states);
    }
  }
  if (txnStateCache.size >= TXN_STATE_CACHE_LIMIT && !txnStateCache.has(file)) {
    const oldest = txnStateCache.keys().next().value as string | undefined;
    if (oldest !== undefined) txnStateCache.delete(oldest);
  }
  txnStateCache.delete(file);
  txnStateCache.set(file, cached);
  return new Map(cached.states);
}

interface PreImageCacheEntry {
  sig: string;
  limit: number;
  entries: Array<{ path: string; text: string; backupName: string; backupFile: string; backupStamp: string }>;
}
const preImagesCache = new Map<string, PreImageCacheEntry>();
const PREIMAGES_CACHE_LIMIT = 16;
const PREIMAGES_CACHE_MAX_CHARS = 16 * 1024 * 1024;

function fileStamp(file: string): string {
  try {
    const s = statSync(file);
    return `${s.dev}:${s.ino}:${s.size}:${s.mtimeMs}:${s.ctimeMs}`;
  } catch {
    return 'absent';
  }
}

export function preImages(root: string, opts: Opts = {}): Map<string, string> {
  const limit = Number.isFinite(opts.limit) && opts.limit > 0 ? Number(opts.limit) : 16;
  const cacheKey = `${resolve(root)}|${journalDir(root)}`;
  const sig = journalSignature(root);
  const cached = preImagesCache.get(cacheKey);
  if (cached && cached.sig === sig && cached.limit >= limit) {
    if (cached.entries.every((e) => fileStamp(e.backupFile) === e.backupStamp)) {
      // Entries are collected newest-first by the reverse scan; slice takes the
      // newest N in that recency order (not journal order), as a fresh Map.
      return new Map(cached.entries.slice(0, limit).map((e) => [e.path, e.text]));
    }
  }
  const out = new Map<string, string>();
  const entriesOut: PreImageCacheEntry['entries'] = [];
  const states = readTxnStates(root);
  const seen = new Set<string>();
  scanJournalRowsReverse(root, (e) => {
    const state = states.get(String(e.txn ?? ''));
    if (state != null && state !== 'committed') return;
    const path = String(e.path ?? '');
    if (!path || seen.has(path)) return;
    seen.add(path);
    // The newest row for a deleted path has no useful base (the file is absent).
    if (!e.backup || e.op === 'delete' || e.after == null) return;
    const backupName = String(e.backup);
    const backup = verifiedBackupPath(root, backupName);
    if (!backup.ok) return;
    try {
      const pre = readTextFile(backup.file);
      if (pre.binary) return;
      const text = pre.text ?? '';
      out.set(path, text);
      entriesOut.push({ path, text, backupName, backupFile: backup.file, backupStamp: fileStamp(backup.file) });
    } catch {
      // A pruned backup is not an error: the hunk simply stays stale.
    }
    if (out.size >= limit) return false;
  });
  const entryChars = entriesOut.reduce((sum, e) => sum + e.text.length, 0);
  const totalChars = () => [...preImagesCache.values()].reduce(
    (sum, e) => sum + e.entries.reduce((inner, row) => inner + row.text.length, 0), 0,
  );
  while (preImagesCache.size && (preImagesCache.size >= PREIMAGES_CACHE_LIMIT
    || totalChars() + entryChars > PREIMAGES_CACHE_MAX_CHARS)) {
    const oldest = preImagesCache.keys().next().value as string | undefined;
    if (oldest == null) break;
    preImagesCache.delete(oldest);
  }
  preImagesCache.set(cacheKey, { sig, limit, entries: entriesOut });
  return out;
}

/** One replayed journal row: what was recorded against what the ops re-derive. */
export interface ReplayRow {
  txn: string;
  path: string;
  op: string;
  /** The post-image hash the journal recorded, or `absent` for a delete. */
  expected: string;
  /** The hash the recorded transformation produces from the recorded pre-image. */
  replayed: string | null;
  ok: boolean;
  /** Why the row could not be verified, when it could not be. */
  note?: string;
}

/** The result of replaying the journal against its own backups. */
export interface ReplayReport {
  ok: boolean;
  reason?: string;
  /** The hash chain still validates. */
  chain: boolean;
  txns: number;
  /** Rows whose transformation was re-derived and compared. */
  checked: number;
  /** Rows that could not be verified (missing backup, binary, no ops recorded). */
  skipped: number;
  rows: ReplayRow[];
  /** Files whose current bytes disagree with the last recorded post-image. */
  drift: Array<{ path: string; expected: string; actual: string | null; modeExpected?: number | null; modeActual?: number | null; unreadable?: string }>;
  /** Lines of the journal that could not be read. Never silent. */
  errors: Array<{ file: string; line: number; reason: string }>;
}

/**
 * Deterministic replay: re-derive every journaled transaction from its recorded
 * pre-image and the recorded ops, then compare the result with the post-image
 * hash the journal claims. Nothing is written.
 *
 * This proves the journal is internally consistent — the transformation it says
 * it ran, run again, still produces what it says it produced. It also reports
 * drift: files whose current bytes disagree with the journal's last record for
 * them, which is what an edit made outside the journal looks like.
 */
export function replayJournal(root: string): ReplayReport {
  const read = readJournal(root);
  const txnStates = readTxnStates(root);
  const entries = read.entries.filter((e) => {
    const state = txnStates.get(String(e.txn ?? ''));
    return state == null || state === 'committed';
  });
  const chain = auditJournal(root, read).ok;
  const rows: ReplayRow[] = [];
  const drift: Array<{ path: string; expected: string; actual: string | null }> = [];

  const groups: Array<{ txn: string; rows: Array<Record<string, any>> }> = [];
  for (const e of entries) {
    const txn = String(e.txn ?? '');
    const last = groups[groups.length - 1];
    if (last && last.txn === txn) last.rows.push(e);
    else groups.push({ txn, rows: [e] });
  }

  let checked = 0;
  let skipped = 0;
  const lastByPath = new Map<string, Record<string, any>>();

  for (const group of groups) {
    const recordedResult = recordedOpsFor(root, group.rows);
    const recorded = recordedResult.ops;
    const recordedError = recordedResult.error;
    const moveFromTo = new Map<string, string>();
    const moveToFrom = new Map<string, string>();
    for (const o of recorded || []) {
      if (o.kind === 'move') { moveFromTo.set(o.from, o.to); moveToFrom.set(o.to, o.from); }
    }
    const applyPolicy = group.rows.find((r) => r.applyOpts)?.applyOpts || {};
    for (const row of group.rows) {
      const path = String(row.path ?? '');
      const op = String(row.op ?? '');
      const expected = String(row.outputHash ?? row.after ?? 'absent');
      lastByPath.set(path, row);

      const skip = (note: string): void => {
        skipped += 1;
        rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: true, note });
      };

      const meta = decodeJournalRowMeta(row);
      if (!meta.ok) {
        rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: false, note: meta.reason });
        continue;
      }
      if (op === 'move') { skip('a move is replayed by its source row'); continue; }
      if (op === 'symlink' || typeof row.symlink === 'string') {
        const target = String(row.symlink ?? '');
        const want = target ? sha1(Buffer.from(`symlink:${target}`, 'utf8')) : null;
        if (!want || (expected !== 'absent' && expected !== want)) {
          rows.push({
            txn: group.txn, path, op, expected, replayed: null, ok: false,
            note: 'symlink post-image hash does not match the journal',
          });
          continue;
        }
        if (Number(row.schema ?? 1) >= JOURNAL_SCHEMA_VERSION) {
          const bk = row.beforeKind;
          if (bk !== 'file' && bk !== 'symlink' && bk !== 'absent') {
            rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: false, note: 'schema v2 symlink row has invalid beforeKind' });
            continue;
          }
          if (row.contentEncoding !== 'utf8') {
            rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: false, note: 'schema v2 symlink row has unsupported contentEncoding' });
            continue;
          }
          const input = String(row.inputHash ?? row.before ?? (row.backup == null ? 'absent' : row.backup));
          if (bk === 'absent') {
            if (row.backup != null || input !== 'absent') {
              rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: false, note: 'schema v2 absent pre-image carries a backup' });
              continue;
            }
          } else if (bk === 'file') {
            const backupName = String(row.backup ?? '');
            if (!backupName || input !== backupName) {
              rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: false, note: 'schema v2 file pre-image is missing its backup hash' });
              continue;
            }
            if (!verifiedBackupPath(root, backupName).ok) {
              rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: false, note: 'backup content does not match its content address' });
              continue;
            }
          } else {
            if (typeof row.beforeSymlink !== 'string' || !row.beforeSymlink) {
              rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: false, note: 'schema v2 symlink pre-image is missing beforeSymlink' });
              continue;
            }
            if (row.backup && !verifiedBackupPath(root, String(row.backup)).ok) {
              rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: false, note: 'backup content does not match its content address' });
              continue;
            }
          }
        }
        checked += 1;
        rows.push({ txn: group.txn, path, op, expected, replayed: want, ok: true });
        continue;
      }
      if (recordedError) {
        rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: false, note: recordedError });
        continue;
      }
      if (!recorded) { skip('no transformation recorded (journal predates provenance)'); continue; }

      // The pre-image the transaction actually saw, straight from its backup.
      let text: string | null = null;
      let bom = false;
      let eol = '\n';
      const v2Row = Number(row.schema ?? 1) >= JOURNAL_SCHEMA_VERSION;
      if (v2Row) {
        if (row.contentEncoding !== 'utf8') {
          rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: false, note: 'schema v2 row has unsupported contentEncoding' });
          continue;
        }
        if (row.eol !== '\n' && row.eol !== '\r\n') {
          rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: false, note: 'schema v2 row has invalid eol metadata' });
          continue;
        }
        if (typeof row.bom !== 'boolean') {
          rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: false, note: 'schema v2 row is missing bom metadata' });
          continue;
        }
      }
      const moveSource = moveToFrom.get(path);
      if (moveSource && op !== 'delete') {
        const sourceRow = group.rows.find((r) => String(r.path ?? '') === moveSource && r.op !== 'move');
        const sourceBackup = String(sourceRow?.backup ?? '');
        if (!sourceBackup) { skip('move source backup is missing, so this row cannot be verified'); continue; }
        const verified = verifiedBackupPath(root, sourceBackup);
        if (!verified.ok) {
          rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: false, note: 'backup content does not match its content address' });
          continue;
        }
        let pre: ReadText;
        try { pre = readTextFile(verified.file); } catch {
          skip('move source backup is unreadable'); continue;
        }
        if (pre.binary) { skip('binary file; the journal records only its hash'); continue; }
        text = pre.text ?? '';
        bom = pre.bom === true;
        eol = pre.eol || '\n';
      } else if (op !== 'create' && op !== 'delete') {
        const name = String(row.backup ?? row.before ?? '');
        const verified = verifiedBackupPath(root, name);
        if (!name || !verified.ok) {
          if (!name) { skip('pre-image backup is missing, so this row cannot be verified'); continue; }
          rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: false, note: 'backup content does not match its content address' });
          continue;
        }
        let pre: ReadText;
        try {
          pre = readTextFile(verified.file);
        } catch {
          skip('pre-image backup is missing, so this row cannot be verified');
          continue;
        }
        if (pre.binary) { skip('binary file; the journal records only its hash'); continue; }
        text = pre.text ?? '';
        bom = pre.bom === true;
        eol = pre.eol || '\n';
      }
      let replayTerms: EolTerminator[] | undefined;
      if (v2Row) {
        // v2 records the post-image encoding explicitly, which matters when a
        // move carries bytes between files with different EOL/BOM settings.
        eol = String(row.eol);
        bom = row.bom === true;
        if (row.terminatorCodes !== undefined) {
          const decoded = decodeTerminatorVector(row.terminatorCodes);
          if (!decoded) {
            rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: false, note: 'schema v2 row has invalid terminator metadata' });
            continue;
          }
          replayTerms = decoded;
        }
      }

      // Move source rows are deletions. Other ops for the path are applied in
      // order; move ops themselves are structural and never replayed as text.
      if (moveFromTo.has(path) && op === 'delete') {
        text = null;
      } else {
        const pathOps = recorded.filter((o) => o.kind !== 'move' && o.path === path);
        let failure: string | undefined;
        for (const o of pathOps) {
          if (o.kind === 'write' || o.kind === 'add') {
            text = canonicalContent(o.content);
            continue;
          }
          if (o.kind === 'delete') { text = null; continue; }
          if (o.kind !== 'update') { failure = `cannot replay a ${o.kind} op`; break; }
          if (text == null) { failure = 'an update targets a file with no pre-image'; break; }
          const profile = detectProfile(path, text, applyPolicy);
          let applied = applyOpsToText(text, [o], { ...applyPolicy, ...(profile ? { profile } : {}) });
          // The writer may have needed fuzzy re-anchoring to land this edit; the
          // replay gets the same allowance before its result is called a mismatch.
          if (!applied.ok) applied = applyOpsToText(text, [o], { ...applyPolicy, ...(profile ? { profile } : {}), fuzzy: true });
          if (!applied.ok) { failure = `the recorded edit no longer applies: ${applied.reason}`; break; }
          text = applied.text;
        }
        if (failure) {
          rows.push({ txn: group.txn, path, op, expected, replayed: null, ok: false, note: failure });
          continue;
        }
      }

      const replayed = text == null ? null : sha1(Buffer.from(encodeWithTerminators(text, replayTerms, { bom, eol }), 'utf8'));
      let ok = expected === 'absent' ? replayed == null : replayed === expected;
      let note: string | undefined;
      if (ok && row.modeChanged && row.mode != null && process.platform !== 'win32') {
        const actualMode = statModeOf(resolveWriteTarget(join(root, path)));
        if (actualMode != null && actualMode !== modeNumber(row.mode)) {
          ok = false;
          note = `mode mismatch: journal recorded ${Number(row.mode).toString(8)}, file is ${actualMode.toString(8)}`;
        }
      }
      checked += 1;
      rows.push({ txn: group.txn, path, op, expected, replayed, ok, ...(note ? { note } : {}) });
    }
  }

  // Drift: what the worktree holds now versus the journal's last word on it.
  for (const [path, row] of lastByPath) {
    if (row.symlink != null || row.op === 'symlink') {
      const target = String(row.symlink ?? '');
      const expected = String(row.outputHash ?? row.after ?? (target ? sha1(Buffer.from(`symlink:${target}`, 'utf8')) : 'absent'));
      let actual: string | null = null;
      try {
        const abs = join(root, path);
        actual = lstatSync(abs).isSymbolicLink()
          ? sha1(Buffer.from(`symlink:${readlinkSync(abs)}`, 'utf8'))
          : null;
      } catch { actual = null; }
      if (actual !== expected) drift.push({ path, expected, actual });
      continue;
    }
    const expected = String(row.outputHash ?? row.after ?? 'absent');
    const state = fileHashState(join(root, path));
    const actual = state.status === 'present' ? state.hash : null;
    let modeDrift = false;
    let modeExpected: number | null = null;
    let modeActual: number | null = null;
    if (state.status !== 'unreadable' && row.modeChanged && row.mode != null && process.platform !== 'win32') {
      modeExpected = modeNumber(row.mode);
      modeActual = statModeOf(join(root, path));
      modeDrift = modeActual != null && modeExpected != null && modeActual !== modeExpected;
    }
    if (state.status === 'unreadable' || (expected === 'absent' ? actual != null : actual !== expected) || modeDrift) {
      drift.push({
        path, expected, actual,
        ...(state.status === 'unreadable' ? { unreadable: state.code } : {}),
        ...(modeDrift ? { modeExpected, modeActual } : {}),
      });
    }
  }

  const rowsOk = rows.every((r) => r.ok);
  const noChecked = groups.length > 0 && checked === 0;
  const ok = read.errors.length === 0 && chain && rowsOk && drift.length === 0 && !noChecked;
  let reason: string | undefined;
  if (read.errors.length) reason = `journal has ${plural(read.errors.length, 'unreadable line')}; first at line ${read.errors[0]!.line}: ${read.errors[0]!.reason}`;
  else if (!chain) reason = 'journal hash chain does not verify';
  else if (!rowsOk) reason = `${plural(rows.filter((r) => !r.ok).length, 'journal row')} failed replay`;
  else if (drift.length) reason = `${plural(drift.length, 'file')} drifted from the journal`;
  else if (noChecked) reason = 'journal has transactions but no row could be checked';
  return {
    ok,
    ...(reason ? { reason } : {}),
    chain,
    txns: groups.length,
    checked,
    skipped,
    rows,
    drift,
    errors: read.errors,
  };
}

function deriveRowPostImage(
  root: string,
  groupRows: Array<Record<string, any>>,
  row: Record<string, any>,
): { ok: boolean; kind?: 'file' | 'delete' | 'symlink'; buf?: Buffer; target?: string; error?: string } {
  const path = String(row.path ?? '');
  const op = String(row.op ?? '');
  if (op === 'symlink' || typeof row.symlink === 'string') {
    const target = String(row.symlink ?? '');
    if (!target) return { ok: false, error: 'symlink target is missing from the journal row' };
    if (row.after != null && sha1(Buffer.from(`symlink:${target}`, 'utf8')) !== String(row.after)) {
      return { ok: false, error: 'symlink post-image hash does not match the journal' };
    }
    return { ok: true, kind: 'symlink', target };
  }
  if (op === 'delete' || row.after == null) return { ok: true, kind: 'delete' };
  const recordedResult = recordedOpsFor(root, groupRows);
  if (recordedResult.error) return { ok: false, error: recordedResult.error };
  const recorded = recordedResult.ops;
  if (!recorded) return { ok: false, error: 'no transformation recorded (journal predates provenance)' };
  const applyPolicy = groupRows.find((r) => r.applyOpts)?.applyOpts || {};
  const moveToFrom = new Map<string, string>();
  const moveFromTo = new Map<string, string>();
  for (const o of recorded) {
    if (o.kind === 'move') { moveToFrom.set(o.to, o.from); moveFromTo.set(o.from, o.to); }
  }
  if (moveFromTo.has(path)) return { ok: true, kind: 'delete' };

  let text: string | null = null;
  let bom = false;
  let eol = '\n';
  const v2Row = Number(row.schema ?? 1) >= JOURNAL_SCHEMA_VERSION;
  const moveSource = moveToFrom.get(path);
  if (moveSource) {
    const sourceRow = groupRows.find((r) => String(r.path ?? '') === moveSource && r.op !== 'move');
    const name = String(sourceRow?.backup ?? '');
    if (!name) return { ok: false, error: 'move source backup is missing' };
    const verified = verifiedBackupPath(root, name);
    if (!verified.ok) return { ok: false, error: 'move source backup does not match its content address' };
    let pre: ReadText;
    try { pre = readTextFile(verified.file); } catch { return { ok: false, error: 'move source backup is unreadable' }; }
    if (pre.binary) return { ok: false, error: 'binary file; cannot derive post-image' };
    text = pre.text ?? '';
    bom = pre.bom === true;
    eol = pre.eol || '\n';
  } else if (op === 'create') {
    text = '';
  } else {
    const name = String(row.backup ?? row.before ?? '');
    if (!name) return { ok: false, error: 'pre-image backup is missing' };
    const verified = verifiedBackupPath(root, name);
    if (!verified.ok) return { ok: false, error: 'pre-image backup does not match its content address' };
    let pre: ReadText;
    try { pre = readTextFile(verified.file); } catch { return { ok: false, error: 'pre-image backup is unreadable' }; }
    if (pre.binary) return { ok: false, error: 'binary file; cannot derive post-image' };
    text = pre.text ?? '';
    bom = pre.bom === true;
    eol = pre.eol || '\n';
  }
  let replayTerms: EolTerminator[] | undefined;
  if (v2Row) {
    if (row.eol !== '\n' && row.eol !== '\r\n' && row.eol !== '\r') return { ok: false, error: 'schema v2 row has invalid eol metadata' };
    if (typeof row.bom !== 'boolean') return { ok: false, error: 'schema v2 row is missing bom metadata' };
    eol = row.eol;
    bom = row.bom;
    if (row.terminatorCodes !== undefined) {
      const decoded = decodeTerminatorVector(row.terminatorCodes);
      if (!decoded) return { ok: false, error: 'schema v2 row has invalid terminator metadata' };
      replayTerms = decoded;
    }
  }

  const pathOps = recorded.filter((o) => o.kind !== 'move' && o.path === path);
  for (const o of pathOps) {
    if (o.kind === 'write' || o.kind === 'add') {
      text = canonicalContent(o.content);
      continue;
    }
    if (o.kind === 'delete') { text = null; continue; }
    if (o.kind !== 'update') return { ok: false, error: `cannot derive post-image for a ${o.kind} op` };
    if (text == null) return { ok: false, error: 'an update targets a file with no pre-image' };
    const profile = detectProfile(path, text, applyPolicy);
    let applied = applyOpsToText(text, [o], { ...applyPolicy, ...(profile ? { profile } : {}) });
    if (!applied.ok) applied = applyOpsToText(text, [o], { ...applyPolicy, ...(profile ? { profile } : {}), fuzzy: true });
    if (!applied.ok) return { ok: false, error: `the recorded edit no longer applies: ${applied.reason}` };
    text = applied.text;
  }
  if (text == null) return { ok: true, kind: 'delete' };
  const buf = Buffer.from(encodeWithTerminators(text, replayTerms, { bom, eol }), 'utf8');
  if (row.after != null && sha1(buf) !== String(row.after)) {
    return { ok: false, error: `derived post-image hash does not match the journal record for ${path}` };
  }
  return { ok: true, kind: 'file', buf };
}

/**
 * Recover a journal transaction. By default this rolls the selected transaction
 * back to its pre-images (most recent transaction unless `opts.txn` selects one).
 * With `opts.rollForward` it instead brings the tree to the recorded post-state
 * by re-deriving each post-image from the backup + recorded ops. Drift (work
 * that changed after the transaction) is refused unless `force` is set.
 */
export type RecoveryDecision = 'restore' | 'remove' | 'forward' | 'already-applied' | 'refuse' | 'legacy-refuse';

export interface RecoveryClassification {
  decision: RecoveryDecision;
  reason: string;
}

/**
 * Pure recovery classifier: decides what recovery should do for one journal row
 * from its recorded metadata, current content hash and options. Kept side-effect
 * free so the table is testable without touching the worktree.
 */
export function classifyRecovery(
  row: Record<string, any>,
  currentHash: string | null,
  opts: { uncommitted?: boolean; rollForward?: boolean; force?: boolean; currentSymlink?: string | null } = {},
): RecoveryClassification {
  const rollForward = opts.rollForward === true;
  const force = opts.force === true;
  const uncommitted = opts.uncommitted === true;
  const schema = Number(row?.schema ?? 1);
  const op = String(row?.op ?? '');
  if (schema < JOURNAL_SCHEMA_VERSION && (op === 'symlink' || typeof row?.symlink === 'string')) {
    return { decision: 'legacy-refuse', reason: 'legacy v1 symlink row has no recorded pre-image kind' };
  }
  const post = row?.after == null ? null : String(row.after);
  const pre = row?.backup == null ? null : String(row.backup);
  const symlinkTarget = row?.symlink != null ? String(row.symlink) : null;
  if (symlinkTarget !== null) {
    if (opts.currentSymlink === symlinkTarget) return { decision: 'already-applied', reason: 'symlink already has the recorded target' };
    if (rollForward) {
      if (!force && !uncommitted && opts.currentSymlink != null && row?.beforeSymlink != null && opts.currentSymlink !== String(row.beforeSymlink)) {
        return { decision: 'refuse', reason: 'symlink target changed since the transaction; refusing to overwrite newer work' };
      }
      return { decision: 'forward', reason: 'roll forward to the recorded symlink target' };
    }
    if (!force && !uncommitted && opts.currentSymlink != null && opts.currentSymlink !== symlinkTarget) {
      return { decision: 'refuse', reason: 'symlink target changed since the transaction; refusing to overwrite newer work' };
    }
    return row?.beforeKind === 'absent'
      ? { decision: 'remove', reason: 'restore the absent pre-image by removing the symlink' }
      : { decision: 'restore', reason: 'restore the recorded pre-image' };
  }
  if (rollForward) {
    if (post !== null && currentHash === post) return { decision: 'already-applied', reason: 'file already holds the recorded post-image' };
    const preMatches = op === 'create' || (op === 'symlink' && pre == null)
      ? currentHash === null
      : pre != null && currentHash === pre;
    if (!preMatches && !force) return { decision: 'refuse', reason: 'file changed since the transaction; refusing to overwrite newer work' };
    return post === null
      ? { decision: 'remove', reason: 'roll forward to the recorded deletion' }
      : { decision: 'forward', reason: 'roll forward to the recorded post-image' };
  }
  if (post !== null && currentHash === post) {
    if (!force && !uncommitted) {
      return { decision: 'restore', reason: 'roll back the recorded post-image to its pre-image' };
    }
    return { decision: 'restore', reason: 'restore the recorded pre-image' };
  }
  const beforeKind = row?.beforeKind;
  if (beforeKind === 'absent' || (pre == null && post == null)) {
    return { decision: 'remove', reason: 'restore the absent pre-image' };
  }
  if (!force && !uncommitted && currentHash != null && pre != null && currentHash !== pre && currentHash !== post) {
    return { decision: 'refuse', reason: 'file changed since the transaction; refusing to overwrite newer work' };
  }
  return { decision: 'restore', reason: 'restore the recorded pre-image' };
}

export function recoverLast(root: string, opts: Opts = {}): {
  txn?: unknown;
  restored: number;
  results: Array<Record<string, unknown>>;
  errors: string[];
  failures?: ApplyFailure[];
  drift: Array<{ path: string; expected: string | null; actual: string | null; modeExpected?: number | null; modeActual?: number | null; unreadable?: string }>;
  forced: boolean;
  rollForward: boolean;
} {
  const force = opts.force === true;
  const rollForward = opts.rollForward === true;
  const requestedTxn = opts.txn == null || opts.txn === '' ? null : String(opts.txn);
  const read = readJournal(root);
  const entries = read.entries;
  const drift: Array<{ path: string; expected: string | null; actual: string | null; modeExpected?: number | null; modeActual?: number | null; unreadable?: string }> = [];
  if (read.errors.length && !force) {
    const detail = `the journal could not be read (${plural(read.errors.length, 'bad line')}, first at line ${read.errors[0].line}); refusing to recover rather than restore from a log with holes in it — run \`thaum audit\`, then re-run with force if you are sure`;
    return {
      restored: 0,
      results: [],
      errors: [detail],
      failures: [{ path: '', code: 'journal', detail }],
      drift,
      forced: false,
      rollForward,
    };
  }
  if (!entries.length) {
    return { restored: 0, results: [], errors: ['no journal entries to recover'], failures: [{ path: '', code: 'not-found', detail: 'no journal entries to recover' }], drift, forced: force, rollForward };
  }
  const txnStates = readTxnStates(root);
  let txn: unknown;
  if (requestedTxn) {
    const match = entries.find((e) => String(e.txn) === requestedTxn);
    if (!match) {
      const detail = `no journal entries for transaction ${requestedTxn}`;
      return { restored: 0, results: [], errors: [detail], failures: [{ path: '', code: 'not-found', detail }], drift, forced: force, rollForward };
    }
    txn = match.txn;
  } else {
    const recoverable = entries.filter((e) => txnStates.get(String(e.txn ?? '')) !== 'aborted');
    if (!recoverable.length) {
      return { restored: 0, results: [], errors: [], failures: [], drift, forced: force, rollForward };
    }
    txn = recoverable[recoverable.length - 1].txn;
  }
  const txnId = String(txn);
  try {
    return withLock(root, () => {
  const state = txnStates.get(txnId);
  const uncommitted = state === 'begun';
  const groupRows = entries.filter((e) => e.txn === txn);
  const slice = rollForward ? groupRows : [...groupRows].reverse();
  const results: Array<Record<string, unknown>> = [];
  const errors: string[] = [];

  for (const e of slice) {
    if (Number(e.schema ?? 1) < JOURNAL_SCHEMA_VERSION && (String(e.op ?? '') === 'symlink' || typeof e.symlink === 'string')) {
      errors.push(`refusing to recover legacy v1 symlink row for ${e.path}: its pre-image kind is not recorded; upgrade the journal or inspect it manually`);
      continue;
    }
    const abs = containedPath(root, String(e.path));
    if (!abs) { errors.push(`refusing path outside root: ${e.path}`); continue; }
    const symlinkTarget = e.symlink != null ? String(e.symlink) : null;
    const beforeSymlink = typeof e.beforeSymlink === 'string' ? e.beforeSymlink : undefined;
    const v2 = Number(e.schema ?? 1) >= JOURNAL_SCHEMA_VERSION;
    const beforeKind: JournalBeforeKind | null = v2 && (e.beforeKind === 'file' || e.beforeKind === 'symlink' || e.beforeKind === 'absent')
      ? e.beforeKind
      : null;
    let currentState: FileHashState | null = null;
    let actual: string | null = null;
    let actualTarget: string | null = null;
    if (symlinkTarget !== null) {
      try {
        if (lstatSync(abs).isSymbolicLink()) {
          actualTarget = readlinkSync(abs);
          actual = sha1(Buffer.from(`symlink:${actualTarget}`, 'utf8'));
        } else {
          actual = null;
        }
      } catch {
        actualTarget = null;
        actual = null;
      }
    } else {
      currentState = fileHashState(abs);
      if (currentState.status === 'unreadable') {
        errors.push(`cannot read ${e.path}: ${currentState.code}; refusing to recover it`);
        drift.push({ path: String(e.path), expected: e.after == null ? null : String(e.after), actual: null, unreadable: currentState.code });
        continue;
      }
      actual = currentState.status === 'present' ? currentState.hash : null;
    }

    if (!rollForward) {
      const recordedAfter = e.after == null ? null : String(e.after);
      let contentMoved: boolean;
      if (symlinkTarget !== null) {
        contentMoved = actualTarget !== symlinkTarget;
      } else if (beforeSymlink !== undefined && recordedAfter === null) {
        let present = true;
        try { lstatSync(abs); } catch { present = false; }
        contentMoved = present;
      } else {
        contentMoved = recordedAfter === null ? actual != null : actual !== recordedAfter;
      }
      let modeMoved = false;
      let modeExpected: number | null = null;
      let modeActual: number | null = null;
      if (!contentMoved && e.modeChanged && e.mode != null && process.platform !== 'win32') {
        modeExpected = modeNumber(e.mode);
        modeActual = statModeOf(resolveWriteTarget(abs));
        modeMoved = modeActual != null && modeExpected != null && modeActual !== modeExpected;
      }
      if (uncommitted) {
        const pre = e.backup == null ? null : String(e.backup);
        const post = e.after == null ? null : String(e.after);
        const known = actual === post || (pre === null ? actual == null : actual === pre);
        if (!known && !force) {
          drift.push({ path: String(e.path), expected: post, actual });
          errors.push(`${e.path} changed since the interrupted transaction (expected ${pre ?? 'absent'} or ${post ?? 'absent'}, found ${actual ?? 'absent'}); refusing — re-run with force to roll it back anyway`);
          continue;
        }
      }
      const moved = !uncommitted && (contentMoved || modeMoved);
      if (moved && !force) {
        drift.push({ path: String(e.path), expected: recordedAfter, actual, ...(modeMoved ? { modeExpected, modeActual } : {}) });
        const detail = modeMoved
          ? `file mode changed since that transaction (expected ${modeExpected?.toString(8)}, found ${modeActual?.toString(8)})`
          : symlinkTarget !== null
            ? `expected symlink ${symlinkTarget}, found ${actualTarget === null ? '(not a symlink)' : actualTarget}`
            : `expected ${recordedAfter ?? '(absent)'}, found ${actual ?? '(absent)'}`;
        errors.push(`${e.path} changed since that transaction (${detail}); refusing to overwrite newer work — re-run with force to roll it back anyway`);
        continue;
      }
      if (moved) drift.push({ path: String(e.path), expected: recordedAfter, actual, ...(modeMoved ? { modeExpected, modeActual } : {}) });

      // Schema v2 rows state their pre-image kind explicitly. Handle file and
      // absent pre-images before the legacy symlink heuristic so a forced
      // symlink move onto a file restores the file bytes, not the new link.
      if (beforeKind === 'file') {
        const backupName = String(e.backup ?? '');
        if (!backupName) { errors.push(`malformed v2 journal row for ${e.path}: beforeKind=file without backup`); continue; }
        const backup = verifiedBackupPath(root, backupName);
        if (!backup.ok) { errors.push(`backup ${backupName} for ${e.path} does not match its content address`); continue; }
        try { lstatSync(abs); rmSync(abs, { force: true }); } catch { /* absent */ }
        mkdirSync(dirname(abs) || '.', { recursive: true });
        writeAtomic(abs, readFileSync(backup.file), modeNumber(e.beforeMode ?? e.mode));
        results.push({ path: e.path, action: 'restored', beforeKind });
        continue;
      }
      if (beforeKind === 'absent') {
        try {
          removePathStrict(abs);
          results.push({ path: e.path, action: 'removed', beforeKind });
        } catch (err) {
          errors.push(`cannot remove ${e.path}: ${(err as Error).message}`);
        }
        continue;
      }

      // Restore a pre-image that was a symlink (including a removed/moved source
      // link or a legacy symlink row whose pre-image was the link itself).
      const restoreLinkTarget = beforeKind === 'symlink'
        ? beforeSymlink
        : beforeSymlink !== undefined ? beforeSymlink : (symlinkTarget !== null ? symlinkTarget : undefined);
      if (restoreLinkTarget !== undefined) {
        const backup = e.backup
          ? verifiedBackupPath(root, String(e.backup))
          : { file: '', ok: true };
        if (e.backup && !backup.ok) {
          errors.push(`backup ${e.backup} for ${e.path} does not match its content address`);
          continue;
        }
        // Validate the linked target before touching the link itself: if the
        // target was externally modified after a transaction that edited
        // through the symlink, restore would overwrite newer work.
        const targetAbs = e.backup
          ? (isAbsolute(restoreLinkTarget)
            ? restoreLinkTarget
            : resolve(dirname(abs), restoreLinkTarget))
          : null;
        if (e.backup && targetAbs) {
          const targetState = fileHashState(targetAbs);
          if (targetState.status === 'unreadable') {
            drift.push({ path: e.path, expected: e.after == null ? null : String(e.after), actual: null, unreadable: targetState.code });
            errors.push(`cannot read symlink target of ${e.path}: ${targetState.code}; refusing to recover it`);
            continue;
          }
          const targetHash = targetState.status === 'present' ? targetState.hash : null;
          // Intentionally accept the post-image or the pre-image backup: a
          // target still equal to the pre-image was never written (or a crash
          // left it unchanged), so restoring the link/pre-image is safe.
          const acceptable = [e.after, e.backup].filter((v) => v != null).map(String);
          const targetMoved = acceptable.length > 0 && (targetHash == null || !acceptable.includes(targetHash));
          if (targetMoved && !force) {
            drift.push({ path: e.path, expected: e.after == null ? (e.backup == null ? null : String(e.backup)) : String(e.after), actual: targetHash });
            errors.push(`${e.path} target changed since that transaction (expected ${e.after ?? e.backup}, found ${targetHash ?? '(absent)'}); refusing to overwrite newer work — re-run with force to roll it back anyway`);
            continue;
          }
          if (targetMoved) {
            drift.push({ path: e.path, expected: e.after == null ? (e.backup == null ? null : String(e.backup)) : String(e.after), actual: targetHash });
          }
        }
        try { lstatSync(abs); rmSync(abs, { force: true }); } catch { /* absent */ }
        // A symlink row with no pre-existing path (backup null and no recorded
        // pre-image link) is a creation: rolling it back removes the link.
        if ((symlinkTarget !== null && beforeSymlink === undefined && e.backup == null)) {
          results.push({ path: e.path, action: 'removed' });
          continue;
        }
        mkdirSync(dirname(abs) || '.', { recursive: true });
        symlinkSync(restoreLinkTarget, abs);
        const rowMode = modeNumber(e.beforeMode ?? e.mode);
        if (e.backup && targetAbs) {
          writeAtomic(targetAbs, readFileSync(backup.file), rowMode);
        }
        results.push({ path: e.path, action: 'restored' });
        continue;
      }

      if (!e.backup) {
        try { lstatSync(abs); rmSync(abs, { force: true }); results.push({ path: e.path, action: 'removed' }); } catch { /* absent */ }
        continue;
      }
      const backup = verifiedBackupPath(root, String(e.backup));
      if (!backup.ok) { errors.push(`backup ${e.backup} for ${e.path} does not match its content address`); continue; }
      try {
        if (lstatSync(abs).isSymbolicLink()) rmSync(abs, { force: true });
      } catch { /* absent */ }
      mkdirSync(dirname(abs) || '.', { recursive: true });
      const rowMode = modeNumber(e.beforeMode ?? e.mode);
      writeAtomic(abs, readFileSync(backup.file), rowMode);
      results.push({ path: e.path, action: 'restored' });
      continue;
    }

    // Roll-forward: verify current state is the pre-state or already the
    // post-state, then write the journal's recorded post-state.
    const postHash = e.after == null ? null : String(e.after);
    const preHash = e.backup == null ? null : String(e.backup);
    if (e.symlink != null) {
      const target = String(e.symlink);
      let already = false;
      let currentIsLink = false;
      try {
        currentIsLink = lstatSync(abs).isSymbolicLink();
        already = currentIsLink && readlinkSync(abs) === target;
      } catch { already = false; }
      if (already) {
        results.push({ path: e.path, action: 'already-applied' });
        continue;
      }
      if (v2 && beforeKind === 'file') {
        const cur = fileHashState(abs);
        if (cur.status === 'unreadable') {
          errors.push(`cannot read ${e.path}: ${cur.code}; refusing to roll forward`);
          continue;
        }
        const preExpected = e.backup == null ? null : String(e.backup);
        const curHash = cur.status === 'present' ? cur.hash : null;
        const preMatches = preExpected != null && curHash === preExpected;
        if (!preMatches && !force) {
          drift.push({ path: String(e.path), expected: preExpected ?? 'absent', actual: curHash });
          errors.push(`${e.path} changed since that transaction (expected ${preExpected ?? '(absent)'}, found ${curHash ?? '(absent)'}); refusing to roll forward — re-run with force to overwrite newer work`);
          continue;
        }
      } else if (v2 && beforeKind === 'symlink') {
        const preExpected = beforeSymlink;
        const preMatches = preExpected != null && currentIsLink && readlinkSync(abs) === preExpected;
        if (!preMatches && !force) {
          drift.push({ path: String(e.path), expected: preExpected ?? null, actual: actualTarget });
          errors.push(`${e.path} changed since that transaction (expected symlink ${preExpected ?? '(unknown)'}, found ${actualTarget ?? '(not a symlink)'}); refusing to roll forward — re-run with force to overwrite newer work`);
          continue;
        }
      } else {
        const preExpected = preHash;
        const moved = actual != null && preExpected != null && actual !== preExpected
          && (postHash == null || actual !== postHash);
        if (moved && !force) {
          drift.push({ path: String(e.path), expected: postHash, actual });
          errors.push(`${e.path} changed since that transaction (expected ${postHash ?? '(absent)'}, found ${actual ?? '(absent)'}); refusing to roll forward — re-run with force to overwrite newer work`);
          continue;
        }
      }
      try { lstatSync(abs); rmSync(abs, { force: true }); } catch { /* absent */ }
      symlinkSync(target, abs);
      results.push({ path: e.path, action: 'forwarded' });
      continue;
    }
    const derived = deriveRowPostImage(root, groupRows, e);
    if (!derived.ok) { errors.push(`${e.path}: ${derived.error}`); continue; }
    if (derived.kind === 'delete') {
      const preExpected = e.backup == null ? null : String(e.backup);
      const moved = uncommitted ? false : (preExpected === null ? actual != null : actual != null && actual !== preExpected);
      if (moved && !force) {
        drift.push({ path: String(e.path), expected: null, actual });
        errors.push(`${e.path} changed since that transaction (expected absent, found ${actual ?? '(absent)'}); refusing to roll forward — re-run with force to overwrite newer work`);
        continue;
      }
      try { lstatSync(abs); rmSync(abs, { force: true }); results.push({ path: e.path, action: 'removed' }); } catch { results.push({ path: e.path, action: 'already-applied' }); }
      continue;
    }
    if (derived.kind !== 'file' || !derived.buf) { errors.push(`${e.path}: post-image could not be derived`); continue; }
    const post = sha1(derived.buf);
    if (actual === post) {
      if (e.modeChanged && e.mode != null && process.platform !== 'win32') {
        const wanted = modeNumber(e.mode);
        const target = resolveWriteTarget(abs);
        if (wanted != null && statModeOf(target) !== wanted) {
          try { chmodSync(target, wanted); } catch { /* best effort */ }
        }
      }
      results.push({ path: e.path, action: 'already-applied' });
      continue;
    }
    const preMatches = e.op === 'create' || (e.op === 'symlink' && e.backup == null)
      ? actual == null
      : e.backup != null && actual === String(e.backup);
    if (!preMatches && !force) {
      drift.push({ path: String(e.path), expected: post, actual });
      errors.push(`${e.path} changed since that transaction (expected ${post}, found ${actual ?? '(absent)'}); refusing to roll forward — re-run with force to overwrite newer work`);
      continue;
    }
    mkdirSync(dirname(abs) || '.', { recursive: true });
    writeAtomic(abs, derived.buf, modeNumber(e.mode));
    results.push({ path: e.path, action: 'forwarded' });
  }
  if (uncommitted && !errors.length) {
    appendTxnState(root, txnId, rollForward ? 'committed' : 'aborted');
  }
  return { txn, restored: results.length, results, errors, failures: structuredFailures(errors), drift, forced: force, rollForward };
    });
  } catch (err) {
    const detail = (err as Error).message;
    return { txn, restored: 0, results: [], errors: [detail], failures: [{ path: '', code: 'lock', detail }], drift, forced: force, rollForward };
  }
}

/* ----------------------------------- lock --------------------------------- */

export interface LegacyPidLease {
  kind: 'legacy-pid';
  pid: number;
}

export interface JsonLease {
  kind: 'json';
  pid: number;
  bootId: string | null;
  startTime: string | null;
  token?: string;
  at?: number;
}

export type LockLease = LegacyPidLease | JsonLease;

function bootIdsConflict(owner: string | null | undefined, current: string | null | undefined): boolean {
  if (!owner || !current || owner === current) return false;
  const a = /^uptime:(\d+)$/.exec(owner);
  const b = /^uptime:(\d+)$/.exec(current);
  if (a && b) return Math.abs(Number(a[1]) - Number(b[1])) > 2;
  return true;
}

/** Boot identity where the OS exposes one (Linux boot_id; otherwise a stable
 * boot-epoch bucket derived from OS uptime). */
export function currentBootId(): string | null {
  try {
    const raw = readFileSync('/proc/sys/kernel/random/boot_id', 'utf8').trim();
    if (raw) return raw;
  } catch { /* not Linux */ }
  try {
    const boot = Date.now() - Math.floor(osUptime() * 1000);
    return `uptime:${Math.round(boot / 10000)}`;
  } catch {
    return null;
  }
}

/** Kernel start-time stamp for a pid (Linux /proc/<pid>/stat field 22), or null. */
export function processStartTime(pid: number): string | null {
  try {
    const raw = readFileSync(`/proc/${pid}/stat`, 'utf8');
    const close = raw.lastIndexOf(')');
    if (close < 0) return null;
    const fields = raw.slice(close + 2).trim().split(/\s+/);
    return fields[19] ?? null;
  } catch {
    return null;
  }
}

function parseLockLease(raw: string): LockLease | null {
  const text = raw.trim();
  if (!text) return null;
  if (/^\d+$/.test(text)) {
    const pid = Number(text);
    return pid > 0 ? { kind: 'legacy-pid', pid } : null;
  }
  try {
    const row = JSON.parse(text);
    const pid = Number(row?.pid);
    if (!row || typeof row !== 'object' || !Number.isInteger(pid) || pid <= 0) return null;
    return {
      kind: 'json',
      pid,
      bootId: typeof row.bootId === 'string' && row.bootId ? row.bootId : null,
      startTime: typeof row.startTime === 'string' && row.startTime ? row.startTime : null,
      ...(typeof row.token === 'string' ? { token: row.token } : {}),
      ...(typeof row.at === 'number' ? { at: row.at } : {}),
    };
  } catch {
    return null;
  }
}

let lockSeq = 0;

function withLock<T>(root: string, fn: () => T): T {
  const dir = journalDir(root);
  mkdirSync(dir, { recursive: true });
  const lock = join(dir, 'lock');
  for (let attempt = 0; attempt < 2; attempt += 1) {
    const lease: LockLease = {
      kind: 'json',
      pid: process.pid,
      bootId: currentBootId(),
      startTime: processStartTime(process.pid),
      token: `${process.pid}-${Date.now().toString(36)}-${(++lockSeq).toString(36)}`,
      at: Date.now(),
    };
    const leaseText = JSON.stringify(lease);
    const tmp = `${lock}.${process.pid}.${Date.now().toString(36)}.${lockSeq}.tmp`;
    let linked = false;
    try {
      // Create the lock atomically WITH its lease: write a private temp file, then
      // hard-link it into place. A racing process either sees no lock or sees a
      // complete one, so a half-written lock can no longer be stolen.
      writeFileSync(tmp, leaseText);
      try {
        linkSync(tmp, lock);
        linked = true;
      } finally {
        try { unlinkSync(tmp); } catch { /* temp already gone */ }
      }
    } catch (err) {
      try { unlinkSync(tmp); } catch { /* temp already gone */ }
      if ((err as NodeJS.ErrnoException).code !== 'EEXIST') throw err;
      let rawLease: string;
      try { rawLease = readFileSync(lock, 'utf8'); } catch { continue; }
      const leaseRow = parseLockLease(rawLease);
      const readable = leaseRow !== null;
      let pid = leaseRow?.pid ?? 0;
      let alive = false;
      if (readable && pid > 0) {
        try { process.kill(pid, 0); alive = true; } catch (e) {
          alive = (e as NodeJS.ErrnoException).code === 'EPERM';
        }
        if (alive && leaseRow && leaseRow.kind === 'json') {
          const boot = currentBootId();
          if (bootIdsConflict(leaseRow.bootId, boot)) {
            alive = false;
          } else if (leaseRow.startTime) {
            const actualStart = processStartTime(pid);
            if (actualStart && actualStart !== leaseRow.startTime) {
              alive = false;
            }
          }
        }
      }
      // An unreadable or empty lock is treated as held, never stolen. A live
      // lease whose boot/start identity matches is held too; a pid that is alive
      // but belongs to another boot/process is a reused pid, not the owner.
      if (!readable || alive) {
        throw new Error(readable
          ? `another apply is running in ${root} (pid ${pid})`
          : `another apply is running or an unreadable lock is present in ${root}: apply lock at ${lock} is unreadable or corrupt; confirm no apply is active, then remove that lock file manually`);
      }
      // Steal by comparing the exact lease bytes again right before removal: a
      // concurrent applier that replaced the stale lock must not lose its fresh
      // lock to our unlink.
      let againRaw: string;
      try { againRaw = readFileSync(lock, 'utf8'); } catch { continue; }
      if (againRaw !== rawLease) {
        throw new Error(`apply lock in ${root} changed while checking staleness; refusing to steal it`);
      }
      try { unlinkSync(lock); } catch { /* stale lock already gone */ }
      continue;
    }
    if (!linked) continue;
    try {
      const held = readFileSync(lock, 'utf8');
      if (held !== leaseText) {
        throw new Error(`apply lock in ${root} was stolen during acquisition; refusing to proceed`);
      }
      return fn();
    } finally {
      try {
        const current = parseLockLease(readFileSync(lock, 'utf8'));
        if (current && current.kind === 'json' && lease.kind === 'json' && current.token === lease.token) unlinkSync(lock);
      } catch { /* lock already released or replaced */ }
    }
  }
  throw new Error('could not acquire the apply lock');
}

/* ---------------------------------- apply --------------------------------- */

/**
 * Results for a patch that already landed: the same ops hash exists in the
 * journal and every file that transaction wrote still holds exactly those bytes.
 * Anything else (a file changed underneath, a missing row) falls through to a
 * real apply, so a replay can never mask drift.
 */
function replayOf(root: string, idem: unknown, loaded?: ReadonlyArray<Record<string, any>>): Array<Record<string, unknown>> | null {
  if (!idem) return null;
  // The side index answers this in one small read; the journal scan is only the
  // fallback for a journal written before the index existed.
  const indexed = lookupIdem(root, String(idem));
  const entries = loaded ?? readJournal(root).entries;
  let at = -1;
  if (indexed) {
    for (let i = entries.length - 1; i >= 0; i -= 1) {
      if (String(entries[i].txn ?? '') === indexed.txn) { at = i; break; }
    }
  }
  if (at < 0) {
    for (let i = entries.length - 1; i >= 0; i -= 1) {
      if (entries[i].idem === idem) { at = i; break; }
    }
  }
  if (at < 0) return null;
  const txn = entries[at].txn;
  const results: Array<Record<string, unknown>> = [];
  for (const row of entries.filter((e) => e.txn === txn)) {
    const abs = containedPath(root, String(row.path ?? ''));
    if (!abs) return null;
    if (row.symlink != null) {
      try {
        const target = String(row.symlink);
        if (row.after != null && sha1(Buffer.from(`symlink:${target}`, 'utf8')) !== String(row.after)) return null;
        if (!lstatSync(abs).isSymbolicLink() || readlinkSync(abs) !== target) return null;
      } catch {
        return null;
      }
      results.push({ kind: 'symlink', path: row.path, action: 'already-applied' });
      continue;
    }
    if (row.after == null) {
      let occupied = false;
      try { lstatSync(abs); occupied = true; } catch { occupied = false; }
      if (occupied) return null;
    } else {
      try {
        if (sha1(readFileSync(abs)) !== row.after) return null;
        if (row.modeChanged && row.mode != null && process.platform !== 'win32') {
          const actualMode = statModeOf(resolveWriteTarget(abs));
          const wanted = modeNumber(row.mode);
          if (actualMode != null && wanted != null && actualMode !== wanted) return null;
        }
      } catch {
        return null;
      }
    }
    results.push({ kind: row.op === 'delete' ? 'delete' : 'update', path: row.path, action: 'already-applied' });
  }
  return results.length ? results : null;
}

/**
 * @returns {{applied:number, dryRun:boolean, results:Array, errors:string[], blocked?:boolean, journal?:string}}
 */
/** One file's state as an apply transaction walks the ops. */
const IDEM_SIG_FILE = 'idem-sig.jsonl';

function idemSigPath(root: string): string {
  return join(journalDir(root), IDEM_SIG_FILE);
}

function readIdemSignatures(root: string): Array<{ idem: string; txn?: string; bands: string[] }> {
  const out: Array<{ idem: string; txn?: string; bands: string[] }> = [];
  const file = idemSigPath(root);
  try {
    const st = statSync(file);
    if (!st.isFile() || st.size === 0) return out;
    const tailBytes = 256 * 1024;
    const start = Math.max(0, st.size - tailBytes);
    let raw: string;
    if (start === 0) {
      raw = readFileSync(file, 'utf8');
    } else {
      const fd = openSync(file, 'r');
      try {
        const buf = Buffer.allocUnsafe(st.size - start);
        const n = readSync(fd, buf, 0, buf.length, start);
        raw = buf.toString('utf8', 0, n);
      } finally {
        closeSync(fd);
      }
      const firstNewline = raw.indexOf('\n');
      if (firstNewline >= 0) raw = raw.slice(firstNewline + 1);
    }
    const lines = raw.split('\n').filter((line) => line.trim());
    for (const line of lines.slice(-512)) {
      try {
        const row = JSON.parse(line);
        if (row && typeof row.idem === 'string' && Array.isArray(row.bands)) {
          out.push({
            idem: row.idem,
            ...(typeof row.txn === 'string' && row.txn ? { txn: row.txn } : {}),
            bands: row.bands.map(String),
          });
        }
      } catch { /* damaged hint line is ignored; hints are advisory */ }
    }
  } catch { /* no side index yet */ }
  return out;
}

function recordIdemSignature(root: string, idem: string, txn: string, bands: readonly string[]): void {
  if (!idem || !bands.length) return;
  try {
    mkdirSync(journalDir(root), { recursive: true });
    appendFileSync(idemSigPath(root), `${JSON.stringify({ idem, txn, bands, at: new Date().toISOString() })}\n`);
  } catch { /* hint metadata is best effort and never affects apply truth */ }
}

function findNearDuplicate(
  root: string,
  idem: string,
  bands: readonly string[],
): ApplyResult['nearDuplicateHints'] | undefined {
  if (!bands.length) return undefined;
  let best: { idem: string; txn?: string; similarity: number; bandMatches: number; source: 'lsh-hint' } | undefined;
  for (const row of readIdemSignatures(root)) {
    if (row.idem === idem) continue;
    const similarity = lshBandSimilarity(bands, row.bands);
    if (similarity < 0.75) continue;
    const bandMatches = Math.round(similarity * Math.max(bands.length, row.bands.length));
    if (!best || similarity > best.similarity) {
      best = {
        idem: row.idem,
        ...(row.txn ? { txn: row.txn } : {}),
        similarity,
        bandMatches,
        source: 'lsh-hint',
      };
    }
  }
  return best ? [best] : undefined;
}

/** Explicit intended change for one path (the only mutable part of FileState). */
export type PendingChange =
  | { kind: 'unchanged' }
  | { kind: 'write'; text: string }
  | { kind: 'chmod'; mode: number }
  | { kind: 'delete' }
  | { kind: 'symlink'; target: string };

/** Write a text change or access to the immutable before-image. */
export function fileStateAfterImage(st: FileState, nextBuf: Buffer | null, symlinkTarget?: string): FileImage {
  return afterImageOf(st, nextBuf, symlinkTarget);
}

/**
 * Explicit per-path lifecycle state: an immutable before-image plus one
 * discriminated pending change. Legacy field accessors project onto those two
 * sources so planning, journaling and rollback cannot disagree about the prior
 * state or the intended post-state.
 */
export class FileState {
  readonly abs: string;
  readonly before: FileImage;
  private pendingChange: PendingChange = { kind: 'unchanged' };
  private currentText: string | null;
  private currentMode: number | null;
  private currentBom: boolean;
  private currentEol: string;
  private currentSymlink: string | undefined;
  private currentSymlinkFlag: boolean;
  private currentDangling: boolean;
  private stagedTmp: string | undefined;
  private replaceLink = false;
  private mixedEolFlag = false;
  private currentTerminators: EolTerminator[] | undefined;

  constructor(
    abs: string,
    before: FileImage,
    init: {
      text?: string | null; mode?: number | null; bom?: boolean; eol?: string;
      symlinkTarget?: string; dangling?: boolean; mixedEol?: boolean; terminators?: readonly EolTerminator[];
    } = {},
  ) {
    this.abs = abs;
    this.before = before;
    this.currentText = init.text !== undefined ? init.text : (before.kind === 'file' ? before.text : null);
    this.currentMode = init.mode !== undefined ? init.mode : (before.kind === 'absent' ? null : before.mode);
    this.currentBom = init.bom !== undefined ? init.bom : (before.kind === 'file' ? before.bom : false);
    this.currentEol = init.eol !== undefined ? init.eol : (before.kind === 'file' ? before.eol : '\n');
    this.currentSymlink = init.symlinkTarget !== undefined
      ? init.symlinkTarget
      : (before.kind === 'symlink' ? before.target : undefined);
    this.currentSymlinkFlag = before.kind === 'symlink';
    this.currentDangling = init.dangling !== undefined ? init.dangling : (before.kind === 'symlink' ? before.dangling : false);
    this.mixedEolFlag = init.mixedEol === true;
    this.currentTerminators = init.terminators ? [...init.terminators] : undefined;
  }

  static absent(abs: string): FileState {
    return new FileState(abs, { kind: 'absent', abs });
  }

  get original(): Buffer | null {
    return this.before.kind === 'file' || this.before.kind === 'symlink' ? this.before.bytes : null;
  }
  get originalKind(): JournalBeforeKind { return this.before.kind; }
  get originalMode(): number | null { return this.before.kind === 'absent' ? null : this.before.mode; }
  get originalSymlink(): string | undefined { return this.before.kind === 'symlink' ? this.before.target : undefined; }
  get binary(): boolean { return this.before.kind === 'file' ? this.before.binary : false; }
  get invalidUtf8(): boolean { return this.before.kind === 'file' ? this.before.invalidUtf8 : false; }
  get mixedEol(): boolean { return this.mixedEolFlag; }
  get terminators(): readonly EolTerminator[] | undefined { return this.currentTerminators; }
  setTerminators(value: readonly EolTerminator[] | undefined): void {
    this.currentTerminators = value ? [...value] : undefined;
  }
  get text(): string | null { return this.currentText; }
  set text(value: string | null) { this.currentText = value; }
  get bom(): boolean { return this.currentBom; }
  set bom(value: boolean) { this.currentBom = value; }
  get eol(): string { return this.currentEol; }
  set eol(value: string) { this.currentEol = value; }
  get deleted(): boolean { return this.pendingChange.kind === 'delete'; }
  get mode(): number | null { return this.currentMode; }
  set mode(value: number | null) { this.currentMode = value; }
  get isSymlink(): boolean { return this.currentSymlinkFlag; }
  set isSymlink(value: boolean) {
    this.currentSymlinkFlag = value;
    if (!value) this.currentSymlink = undefined;
  }
  get symlinkTarget(): string | undefined { return this.currentSymlink; }
  set symlinkTarget(value: string | undefined) { this.currentSymlink = value; }
  get dangling(): boolean { return this.currentDangling; }
  set dangling(value: boolean) { this.currentDangling = value; }
  get tmp(): string | undefined { return this.stagedTmp; }
  set tmp(value: string | undefined) { this.stagedTmp = value; }
  /** True when a move replaces a symlink directory entry rather than writing through it. */
  get replacesSymlinkPath(): boolean { return this.replaceLink; }
  markReplaceSymlinkPath(): void { this.replaceLink = true; }
  get pending(): PendingChange { return this.pendingChange; }

  applyWrite(text: string, mode: number | null = null): void {
    this.pendingChange = { kind: 'write', text };
    this.currentText = text;
    this.currentTerminators = undefined;
    this.currentSymlinkFlag = false;
    this.currentSymlink = undefined;
    this.currentDangling = false;
    if (mode != null) this.currentMode = mode;
  }

  applyUpdate(text: string, terminators?: readonly EolTerminator[]): void {
    this.pendingChange = { kind: 'write', text };
    this.currentText = text;
    this.currentTerminators = terminators ? [...terminators] : undefined;
  }

  applyDelete(): void {
    this.pendingChange = { kind: 'delete' };
    this.currentText = null;
    this.currentTerminators = undefined;
  }

  applyChmod(mode: number): void {
    this.currentMode = mode;
    if (this.pendingChange.kind === 'unchanged') this.pendingChange = { kind: 'chmod', mode };
  }

  applyCopyFrom(from: FileState): void {
    if (from.isSymlink) {
      const target = from.symlinkTarget ?? from.originalSymlink ?? '';
      this.currentSymlinkFlag = true;
      this.currentSymlink = target;
      this.currentText = null;
      this.currentTerminators = undefined;
      this.currentDangling = false;
      this.currentBom = false;
      this.currentEol = '\n';
      this.currentMode = from.mode;
      this.pendingChange = { kind: 'symlink', target };
    } else {
      this.currentSymlinkFlag = false;
      this.currentSymlink = undefined;
      this.currentText = from.text;
      this.currentTerminators = from.terminators ? [...from.terminators] : undefined;
      this.currentDangling = false;
      this.currentBom = from.bom;
      this.currentEol = from.eol;
      this.currentMode = from.mode;
      this.pendingChange = { kind: 'write', text: from.text ?? '' };
    }
  }
}

export function applyOpsToDisk(ops: readonly Op[], opts: Opts = {}): ApplyResult {
  const {
    root = process.cwd(), dryRun = false, force = false, review = false, fuzzy = false,
  } = opts;
  // Provenance: who asked for this transaction, which request it came from, and
  // (for an undo) which earlier transaction this one is the inverse of.
  const actor = String(opts.actor ?? 'unknown');
  const request = opts.request == null ? null : String(opts.request);
  const parents: string[] = Array.isArray(opts.parents) ? opts.parents.map((p: unknown) => String(p)) : [];
  const rootAbs = resolve(root);
  const results: Array<Record<string, unknown>> = [];
  const errors: string[] = [];
  const excluded: Array<{ path: string; role: string; reason: string }> = [];
  const state = new Map<string, FileState>();
  const failedState = new Map<string, string>();
  const touched = new Set<string>();

  // A target we cannot read is an error for that op, not a crash for the whole
  // run: a directory, a permission error or a FIFO used to escape as an
  // exception with a stack trace instead of the documented `errors` contract.
  const getState = (abs: string): FileState | null => {
    if (state.has(abs)) return state.get(abs) as FileState;
    if (failedState.has(abs)) return null;
    let lst;
    try {
      lst = lstatSync(abs);
    } catch (err) {
      const code = (err as NodeJS.ErrnoException).code;
      if (code === 'ENOENT' || code === 'ENOTDIR') {
        const absent = FileState.absent(abs);
        state.set(abs, absent);
        return absent;
      }
      const message = `cannot read ${relative(rootAbs, abs) || abs}: ${code || (err as Error).message}`;
      failedState.set(abs, message);
      errors.push(message);
      return null;
    }
    if (lst.isFIFO() || lst.isSocket() || lst.isCharacterDevice() || lst.isBlockDevice()) {
      const message = `cannot read ${relative(rootAbs, abs) || abs}: it is a special file (FIFO/socket/device)`;
      failedState.set(abs, message);
      errors.push(message);
      return null;
    }
    if (lst.isDirectory()) {
      const message = `cannot read ${relative(rootAbs, abs) || abs}: it is a directory`;
      failedState.set(abs, message);
      errors.push(message);
      return null;
    }
    const isSymlink = lst.isSymbolicLink();
    let symlinkTarget: string | undefined;
    let dangling = false;
    if (isSymlink) {
      try { symlinkTarget = readlinkSync(abs); } catch { /* unreadable link */ }
      try { realpathSync(abs); } catch { dangling = true; }
    }
    let read: ReadText | null = null;
    if (!dangling) {
      try {
        read = readTextFile(abs);
      } catch (err) {
        const code = (err as NodeJS.ErrnoException).code;
        const message = `cannot read ${relative(rootAbs, abs) || abs}: ${code || (err as Error).message}`;
        failedState.set(abs, message);
        errors.push(message);
        return null;
      }
    }
    const modePath = isSymlink && !dangling ? resolveWriteTarget(abs) : abs;
    const mode = statModeOf(modePath);
    const before: FileImage = isSymlink
      ? {
        kind: 'symlink', abs, target: symlinkTarget ?? '',
        bytes: read?.buf ?? null, mode, dangling,
      }
      : {
        kind: 'file', abs, bytes: read?.buf ?? null, text: read?.text ?? null,
        mode, bom: read?.bom ?? false, eol: read?.eol ?? '\n',
        binary: read?.binary === true, invalidUtf8: read?.invalidUtf8 === true,
      };
    const st = new FileState(abs, before, {
      text: read?.text ?? null,
      mode,
      bom: read?.bom ?? false,
      eol: read?.eol ?? '\n',
      ...(symlinkTarget !== undefined ? { symlinkTarget } : {}),
      dangling,
      mixedEol: read?.mixedEol === true,
      ...(read?.terminators ? { terminators: read.terminators } : {}),
    });
    state.set(abs, st);
    return st;
  };

  const mark = (st: FileState): void => {
    touched.add(st.abs);
  };

  // Optimistic concurrency control. A plan is only allowed to land if the file
  // still holds the bytes the plan was made against: another agent, an editor or
  // a second `thaum apply` may have moved the file since, and silently
  // overwriting that is the one failure a journal cannot repair.
  const conflicts: ApplyConflict[] = [];
  const plannedCount = (): number => results.filter((r) => (
    r.action !== 'already-applied' && r.action !== 'would-edit' && r.action !== 'excluded' && r.action !== 'unchanged'
  )).length;
  const blocked = (list: ApplyConflict[], planned = plannedCount()): ApplyResult => {
    const conflictErrors = list.map((c) => c.reason === 'unreadable'
      ? `cannot read ${c.path}: ${c.unreadable || 'unreadable'}; nothing was written`
      : `CONFLICT ${c.path}: expected ${c.expected}, found ${c.actual ?? '(absent)'}; nothing was written`);
    const errorsOut = [...new Set([...errors, ...conflictErrors])];
    const planningFailures = structuredFailures(errors);
    const conflictFailures = list.map((c, i) => ({
      path: canonicalRelPath(c.path),
      code: c.reason === 'unreadable' ? 'unreadable' as const : (c.reason === 'changed-since-plan' ? 'stale-plan' as const : 'conflict' as const),
      detail: conflictErrors[i]!,
    }));
    const seen = new Set<string>();
    const failures = [...planningFailures, ...conflictFailures].filter((f) => {
      const key = `${f.code}\u0000${f.path}\u0000${f.detail}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
    return {
      applied: NO_LANDED,
      planned,
      dryRun,
      results: [...results],
      errors: errorsOut,
      failures,
      blocked: true,
      conflicts: list,
    };
  };

  const checkExpectHashes = (): void => {
    if (conflicts.length) return;
    for (const [rel, expected] of expectationMap(opts.expectHashes)) {
      const abs = containedPath(rootAbs, rel);
      if (!abs) {
        conflicts.push({ path: rel, expected, actual: null, reason: 'unreadable', unreadable: 'path is outside root or root is unavailable' });
        continue;
      }
      const state = fileHashState(abs);
      if (state.status === 'unreadable') {
        conflicts.push({ path: rel, expected, actual: null, reason: 'unreadable', unreadable: state.message || state.code });
        continue;
      }
      const actual = state.status === 'present' ? state.hash : null;
      const stale = expected === 'absent' ? actual != null : actual !== expected;
      if (stale) conflicts.push({ path: rel, expected, actual, reason: 'changed-since-plan' });
    }
  };
  checkExpectHashes();
  if (conflicts.length) return blocked(conflicts);

  if (review) {
    const reviewable = (ops || []).filter((op) => {
      const primary = op.kind === 'move' ? op.from : op.path;
      if (!primary) return true;
      const rel = canonicalRelPath(primary);
      const claim = classifyFileRole(rel, { ...opts, root: rootAbs });
      const value = claim.value;
      return !(value && isExcludedFileRole(value.role) && !isExplicitlyAllowedTarget(rel, opts));
    });
    const report = reviewOps(reviewable, opts);
    if (!report.ok) {
      const reviewErrors = report.issues.filter((i) => i.level === 'error').map((i) => i.message);
      const effectiveErrors = reviewErrors.length ? reviewErrors : ['review blocked the plan without an error-level finding'];
      return {
        applied: NO_LANDED,
        dryRun,
        results: [...results],
        errors: effectiveErrors,
        failures: (reviewErrors.length ? report.issues.filter((i) => i.level === 'error') : [{ level: 'error' as const, code: 'review', message: effectiveErrors[0]! }]).map((i) => ({
          path: canonicalRelPath((i as { path?: string }).path ?? ''),
          code: 'review' as const,
          detail: i.message,
        })),
        blocked: true,
      };
    }
  }

  const targetOwners = new Map<string, string>();
  const claimTarget = (absPath: string, relForError: string): boolean => {
    let target = resolve(absPath);
    try {
      const ls = lstatSync(absPath);
      if (ls.isSymbolicLink()) target = realpathSync(absPath);
    } catch { /* absent target keeps lexical path */ }
    const key = process.platform === 'win32' ? target.toLowerCase() : target;
    const owner = targetOwners.get(key);
    if (owner && owner !== absPath) {
      errors.push(`duplicate real target ${relForError} (already targeted via ${owner})`);
      return false;
    }
    targetOwners.set(key, absPath);
    return true;
  };

  let cachedPreImages: Map<string, string> | null | undefined;
  const journalBaseFor = (path: string): string | undefined => {
    if (cachedPreImages === undefined) {
      try { cachedPreImages = preImages(rootAbs, opts); } catch { cachedPreImages = null; }
    }
    return cachedPreImages?.get(canonicalRelPath(path));
  };
  for (const op of ops || []) {
    const shapeProblem = validateOpShape(op);
    if (shapeProblem) {
      const rawPath = (op as { path?: unknown; from?: unknown }).path
        ?? (op as { from?: unknown }).from ?? '';
      errors.push(`${op?.kind ?? 'operation'} ${String(rawPath)}: ${shapeProblem}`.trim());
      continue;
    }
    const primary = op.kind === 'move' ? op.from : op.path;
    if (!primary) { errors.push(`operation ${op.kind} has no path`); continue; }
    if (String(primary).includes('\0')) { errors.push(`invalid path contains NUL byte`); continue; }
    const abs = containedPath(rootAbs, primary);
    if (!abs) { errors.push(`refusing path outside root: ${primary}`); continue; }

    const requestedMode = (op as { modeChange?: { new?: unknown }; mode?: unknown }).modeChange?.new
      ?? (op as { mode?: unknown }).mode;
    if (requestedMode != null && modeNumber(requestedMode) == null) {
      errors.push(`invalid file mode "${String(requestedMode)}" for ${String(primary)}`);
      continue;
    }

    const relPath = canonicalRelPath(primary);
    const roleClaim = classifyFileRole(relPath, { ...opts, root: rootAbs });
    const roleValue = roleClaim.value;
    if (roleValue && isExcludedFileRole(roleValue.role) && !isExplicitlyAllowedTarget(relPath, opts)) {
      // Binary targets keep the original refusal contract (an error mentioning
      // binary), while still being listed in `excluded` for the role claim.
      if (roleValue.role === 'binary') {
        errors.push(`${relPath} is a binary file; refusing to edit`);
      }
      const target = {
        path: relPath, role: roleValue.role, reason: roleValue.reason,
        evidence: roleClaim.evidence, claim: roleClaim,
      };
      excluded.push({ path: relPath, role: roleValue.role, reason: roleValue.reason });
      results.push({
        kind: op.kind, path: primary, action: 'excluded', role: roleValue.role,
        reason: roleValue.reason, note: excludedTargetNotice(target),
      });
      continue;
    }
    if (!claimTarget(abs, relPath)) continue;

    if (op.kind === 'add' || op.kind === 'write') {
      const st = getState(abs);
      if (!st) continue;
      if (st.invalidUtf8) { errors.push(`${op.path} is not valid UTF-8 text; refusing to write`); continue; }
      if (st.dangling) { errors.push(`${op.path} is a dangling symlink; refusing to write`); continue; }
      if (st.binary) { errors.push(`${op.path} is a binary file; refusing to write`); continue; }
      if (op.kind === 'add' && (st.original != null || st.isSymlink) && !force) {
        const wanted = Buffer.from(encodeText(canonicalContent(op.content), { bom: st.bom, eol: st.eol }), 'utf8');
        if (!st.isSymlink && st.original != null && st.original.equals(wanted)) {
          results.push({ kind: op.kind, path: op.path, action: 'already-applied' });
          continue;
        }
        errors.push(`${op.path} already exists; use force to overwrite an existing file`);
        continue;
      }
      const declared = modeNumber(op.mode);
      const content = canonicalContent(op.content);
      st.applyWrite(content, declared);
      if (content.includes('\0')) {
        errors.push(`${op.path}: content contains NUL; refusing to write a file this tool cannot read back`);
        continue;
      }
      const modeChanged = st.mode != null && st.originalMode != null && st.mode !== st.originalMode;
      const nextBuf = Buffer.from(encodeText(content, { bom: st.bom, eol: st.eol }), 'utf8');
      if (st.original != null && st.original.equals(nextBuf) && !modeChanged) {
        results.push({ kind: op.kind, path: op.path, action: 'unchanged' });
        continue;
      }
      mark(st);
      results.push({ kind: op.kind, path: op.path, action: op.kind === 'add' && st.original == null && !st.isSymlink ? 'create' : 'write' });
      continue;
    }

    if (op.kind === 'delete') {
      const st = getState(abs);
      if (!st) continue;
      if (st.original == null && !st.dangling && !st.isSymlink) {
        if (wasDeletedByJournal(rootAbs, relPath)) {
          results.push({ kind: 'delete', path: op.path, action: 'already-applied' });
          continue;
        }
        errors.push(`cannot delete ${op.path}: file does not exist`);
        continue;
      }
      st.applyDelete();
      mark(st);
      results.push({ kind: 'delete', path: op.path, action: 'delete' });
      continue;
    }

    if (op.kind === 'move') {
      if (String(op.to).includes('\0')) { errors.push('invalid move target contains NUL byte'); continue; }
      const toAbs = containedPath(rootAbs, op.to);
      if (!toAbs) { errors.push(`refusing move target outside root: ${op.to}`); continue; }
      if (abs === toAbs || canonicalRelPath(relative(rootAbs, abs)) === canonicalRelPath(relative(rootAbs, toAbs))) {
        errors.push(`cannot move ${primary} onto itself`);
        continue;
      }
      if (!claimTarget(toAbs, canonicalRelPath(op.to))) continue;
      const from = getState(abs);
      const to = getState(toAbs);
      if (!from || !to) continue;
      if (from.original == null && !from.dangling && !from.isSymlink) { errors.push(`cannot move ${primary}: file does not exist`); continue; }
      const fromReal = resolveWriteTarget(abs);
      const toReal = resolveWriteTarget(toAbs);
      if (fromReal === toAbs || toReal === abs || fromReal === toReal) {
        errors.push(`cannot move ${primary} onto itself (both resolve to ${relative(rootAbs, fromReal) || fromReal})`);
        continue;
      }
      if ((to.original != null || to.dangling || to.isSymlink) && !force) { errors.push(`move target ${op.to} already exists; use force to overwrite`); continue; }
      if (to.before.kind === 'symlink') to.markReplaceSymlinkPath();
      to.applyCopyFrom(from);
      from.applyDelete();
      mark(from);
      mark(to);
      results.push({ kind: 'move', from: primary, to: op.to, action: 'rename' });
      continue;
    }

    if (op.kind === 'update') {
      if (!Array.isArray(op.hunks) || !op.hunks.length) {
        errors.push(`update ${op.path} has no hunks`);
        continue;
      }
      const st = getState(abs);
      if (!st) continue;
      if (st.invalidUtf8) { errors.push(`${op.path} is not valid UTF-8 text; refusing to edit`); continue; }
      if (st.dangling) { errors.push(`${op.path} is a dangling symlink; refusing to edit`); continue; }
      if (st.binary) { errors.push(`${op.path} is a binary file; refusing to edit`); continue; }
      if (st.original == null) {
        if (dryRun) { results.push({ kind: 'update', path: op.path, action: 'would-edit', missing: true }); continue; }
        errors.push(`cannot update ${op.path}: file does not exist`);
        continue;
      }
      let modeChanged = false;
      if (op.modeChange?.new) {
        const mode = modeNumber(op.modeChange.new);
        if (mode != null && mode !== st.mode) { st.applyChmod(mode); modeChanged = true; mark(st); }
      }
      let journalBases: readonly string[] = [];
      const latest = journalBaseFor(op.path ?? '');
      if (latest !== undefined) journalBases = [latest];
      const sim = simulateUpdate(st.text ?? '', op, {
        fuzzy, applyOpts: opts,
        ...(journalBases.length ? { bases: journalBases } : {}),
      });
      for (const step of sim.steps) {
        if (step.outcome.ok && step.resolution.kind === 'already-applied') {
          results.push({ kind: 'update', path: op.path, action: 'already-applied' });
        }
      }
      if (sim.failure) {
        const kind = sim.failure.resolutionKind;
        if (kind === 'ambiguous') {
          const count = sim.failure.count ?? 0;
          errors.push(op.replaceAll === true
            ? `oldString matches ${count} regions in ${op.path}`
            : `oldString matches ${count} regions in ${op.path}; mark the patch replaceAll to change all of them`);
        } else if (kind === 'context-free') {
          errors.push(`cannot apply a context-free insertion to ${op.path} without a patch tool or line numbers`);
        } else if (kind === 'eof-append') {
          errors.push(`cannot apply the end-of-file append to ${op.path}`);
        } else {
          errors.push(`oldString not found in ${op.path}`);
        }
        continue;
      }
      const text = sim.text;
      const changed = sim.changed;
      const already = sim.already;
      if (text.includes('\0')) {
        errors.push(`${op.path}: content contains NUL; refusing to write a file this tool cannot re-read`);
        continue;
      }
      if (changed) {
        const beforeText = st.text ?? '';
        const afterTerms = deriveTerminators(beforeText, st.terminators, text, st.eol);
        st.applyUpdate(text, afterTerms);
        mark(st);
        results.push({ kind: 'update', path: op.path, action: 'edit', hunks: changed, ...(modeChanged ? { modeChanged: true } : {}) });
      } else if (already && !results.some((r) => r.path === op.path && r.action === 'already-applied')) {
        results.push({ kind: 'update', path: op.path, action: 'already-applied' });
      }
      if (modeChanged && !changed) {
        mark(st);
        results.push({ kind: 'update', path: op.path, action: 'chmod', mode: st.mode });
      }
      continue;
    }

    errors.push(`unknown operation kind: ${(op as Op).kind}`);
  }

  const applied = results.filter((r) => (
    r.action !== 'already-applied' && r.action !== 'would-edit' && r.action !== 'excluded' && r.action !== 'unchanged'
  )).length;
  const journalPath = join(journalDir(rootAbs), 'journal.jsonl');
  if (dryRun && !errors.length) {
    const previewRead = readJournal(rootAbs);
    if (previewRead.errors.length) {
      const detail = `the journal at ${journalPath} could not be read (${previewRead.errors[0]!.file}:${previewRead.errors[0]!.line}: ${previewRead.errors[0]!.reason}); refusing a dry-run plan over a corrupt journal`;
      return {
        applied: NO_LANDED, planned: applied, dryRun, results: [...results], blocked: true, journal: journalPath,
        errors: [detail],
        failures: [{ path: '', code: 'journal', detail }],
      };
    }
  }
  if (errors.length || dryRun) {
    return {
      applied: NO_LANDED, planned: applied, dryRun, results, errors,
      failures: structuredFailures(errors),
      ...(excluded.length ? { excluded } : {}),
    };
  }
  if (!ops || !ops.length) {
    return { applied: NO_LANDED, planned: 0, dryRun: false, results: [], errors: [], failures: [] };
  }

  // Canonical hash over op semantics (sorted keys, NFC/slash paths, normalized
  // mode spellings) so equivalent retries replay instead of applying twice.
  const canonicalOps = (value: unknown): string => {
    const walk = (v: unknown, key?: string): unknown => {
      if (Array.isArray(v)) return v.map((x) => walk(x));
      if (v && typeof v === 'object') {
        const out: Record<string, unknown> = {};
        for (const k of Object.keys(v as Record<string, unknown>).sort()) {
          const val = (v as Record<string, unknown>)[k];
          if (val === undefined) continue;
          if (k === 'modeChange' && val && typeof val === 'object' && !Array.isArray(val)) {
            const mc = val as Record<string, unknown>;
            const normalized: Record<string, unknown> = {};
            for (const mk of Object.keys(mc).sort()) {
              const mv = mc[mk];
              if (mv === undefined) continue;
              if ((mk === 'old' || mk === 'new') && mv != null) {
                const n = modeNumber(mv);
                normalized[mk] = n == null ? mv : n;
              } else {
                normalized[mk] = walk(mv, mk);
              }
            }
            out[k] = normalized;
            continue;
          }
          out[k] = walk(val, k);
        }
        return out;
      }
      if (typeof v === 'string' && (key === 'path' || key === 'from' || key === 'to' || key === 'moveTo')) {
        return canonicalRelPath(v);
      }
      if (key === 'mode' && v != null) return modeNumber(v);
      return v;
    };
    return JSON.stringify(walk(value));
  };
  const canonicalText = canonicalOps(ops);
  const idem = sha1(canonicalText);
  const idemBands = lshBands(canonicalText);
  let nearDuplicateHints: ApplyResult['nearDuplicateHints'];
  const txn = `${Date.now().toString(36)}-${process.pid}-${(++txnSeq).toString(36)}`;
  let commitFailure: string | null = null;
  let replayed: ApplyResult | null = null;
  let journalBlocked: string | null = null;
  let postCommitVerification: { checked: number; mismatches: number } | null = null;

  const txnProtocol = new TxnProtocol(rootAbs, txn);
  try {
    withLock(rootAbs, () => {
    txnProtocol.transition('locked');
    // The pre-lock check is only an early rejection: bytes can move between
    // planning and lock acquisition, so the authoritative expectation check
    // happens here, before the transaction is begun.
    checkExpectHashes();
    if (conflicts.length) { txnProtocol.transition('aborted'); return; }
    txnProtocol.transition('checked');
    // One read of the journal per transaction, not four: the rows are needed for
    // the replay check, for the chain head, and for nothing else. A read error is
    // fatal here — a journal we cannot parse is not a journal that says "nothing
    // was applied yet", and applying on top of it would fork the provenance.
    const read = readJournal(rootAbs);
    if (read.errors.length) {
      const first = read.errors[0];
      journalBlocked = `the journal at ${journalPath} could not be read (${first.file}:${first.line}: ${first.reason}); refusing to apply on top of a journal that does not verify. Run \`thaum audit\` and repair or archive it first`;
      txnProtocol.transition('aborted');
      return;
    }
    // The replay check happens under the lock: two concurrent retries of the
    // same patch must not both pass it before either journaled the transaction.
    const replay = replayOf(rootAbs, idem, read.entries);
    if (replay) {
      replayed = {
        applied: NO_LANDED, dryRun: false, results: replay, errors: [], idempotent: true, journal: journalPath,
      };
      txnProtocol.transition('aborted');
      return;
    }
    nearDuplicateHints = findNearDuplicate(rootAbs, String(idem), idemBands);
    const existing = read.entries;
    let prevHash = existing.length ? String(existing[existing.length - 1].hash || '') : '';
    // Non-deleted files first, deletions last, so a crash leaves extra files
    // rather than a hole. Every row carries the same txn id.
    const ordered = [...touched].sort(
      (a, b) => Number(state.get(a)?.deleted ?? false) - Number(state.get(b)?.deleted ?? false),
    );

/** One staged file write in a transaction: staged first, then renamed. */
interface PlanRow {
  abs: string;
  /** Where the bytes actually go (the symlink's target when there is one). */
  target: string;
  rel: string;
  st: FileState;
  before: FileImage;
  after: FileImage;
  nextBuf: Buffer | null;
  symlinkTarget?: string;
  modeChanged?: boolean;
  tmp?: string;
}

    const plan: PlanRow[] = [];
    for (const abs of ordered) {
      const st = state.get(abs);
      if (!st) continue;
      const rel = relative(rootAbs, abs).replace(/\\/g, '/');
      const before = beforeImageOf(st);
      if (st.deleted) {
        // Delete/move of a symlink acts on the link itself, not its target.
        const target = st.isSymlink ? abs : (st.original ? resolveWriteTarget(abs) : abs);
        plan.push({ abs, target, rel, st, before, after: afterImageOf(st, null), nextBuf: null });
        continue;
      }
      if (st.isSymlink && st.symlinkTarget !== undefined && st.text == null) {
        plan.push({
          abs, target: abs, rel, st, before,
          after: afterImageOf(st, null, st.symlinkTarget),
          nextBuf: null, symlinkTarget: st.symlinkTarget,
        });
        continue;
      }
      const preserveLink = st.before.kind === 'symlink' && !st.replacesSymlinkPath;
      const target = st.original && preserveLink ? resolveWriteTarget(abs) : abs;
      const nextBuf = Buffer.from(encodeWithTerminators(st.text ?? '', st.terminators, { bom: st.bom, eol: st.eol }), 'utf8');
      const modeChanged = st.mode != null && st.originalMode != null && st.mode !== st.originalMode;
      if (st.original && st.original.equals(nextBuf) && !modeChanged && !st.replacesSymlinkPath) continue;
      plan.push({
        abs, target, rel, st, before, after: afterImageOf(st, nextBuf), nextBuf,
        ...(modeChanged ? { modeChanged: true } : {}),
      });
    }

    // The read that produced the plan happened before this lock was taken; that
    // window is exactly where a concurrent writer hides. Compare what is on disk
    // now with the bytes the plan was computed from, and refuse the whole
    // transaction if anything moved. Nothing is staged or journaled yet.
    for (const p of plan) {
      const currentState = fileHashState(p.abs);
      const current = currentState.status === 'present' ? currentState.hash : null;
      const recorded = preImageHash(p.st.original);
      if (currentState.status === 'unreadable') {
        conflicts.push({ path: p.rel, expected: recorded ?? 'absent', actual: null, reason: 'unreadable', unreadable: currentState.code });
        continue;
      }
      const rechecked = containedPath(rootAbs, p.rel);
      const preserveLink = p.st.before.kind === 'symlink' && !p.st.replacesSymlinkPath;
      const liveTarget = p.st.isSymlink ? p.abs : (p.st.original && preserveLink ? resolveWriteTarget(p.abs) : p.abs);
      if (!rechecked || resolve(liveTarget) !== resolve(p.target)) {
        conflicts.push({ path: p.rel, expected: recorded ?? 'absent', actual: current, reason: 'changed-since-read' });
        continue;
      }
      if (current !== recorded) {
        conflicts.push({ path: p.rel, expected: recorded ?? 'absent', actual: current, reason: 'changed-since-read' });
      }
    }
    if (conflicts.length) { txnProtocol.transition('aborted'); return; }
    txnProtocol.transition('prepared');
    txnProtocol.transition('begun');
    txnProtocol.record('begun');

    // Phase 1: stage every new body next to its target. Nothing in the worktree
    // changes until all of them are staged, so a failure here (disk full, a
    // permission, a name collision) leaves the tree exactly as it was instead of
    // half-applied.
    txnProtocol.transition('staging');
    const staged = [];
    const ensuredDirs = new Set<string>();
    try {
      for (const p of plan) {
        if (!p.nextBuf || p.symlinkTarget !== undefined) continue;
        const dir = dirname(p.target) || '.';
        if (!ensuredDirs.has(dir)) {
          mkdirSync(dir, { recursive: true });
          ensuredDirs.add(dir);
        }
        const tmp = `${p.target}.thaum-${process.pid}-${Date.now()}-${(++tmpSeq).toString(36)}.tmp`;
        p.tmp = tmp;
        // Stage with the mode the file already had, and fsync before the rename:
        // a rename can be durable while the bytes behind it are not.
        const fd = openSync(tmp, 'w', p.st.mode == null ? 0o666 : p.st.mode);
        try {
          writeFileSync(fd, p.nextBuf);
          fsyncSync(fd);
        } finally {
          closeSync(fd);
        }
        if (p.st.mode != null) {
          try { chmodSync(tmp, p.st.mode); } catch { /* best effort: ownership */ }
        }
        staged.push(p);
      }
    } catch (err) {
      for (const p of plan) {
        if (p.tmp) { try { rmSync(p.tmp, { force: true }); } catch { /* temp already gone */ } }
      }
      try { txnProtocol.record('aborted'); } catch { /* best effort */ }
      txnProtocol.transition('aborted');
      commitFailure = `staging failed: ${(err as Error).message}; nothing was left half-applied`;
      return;
    }
    txnProtocol.transition('staged');

    // Phase 2: journal the whole transaction, then move everything into place.
    // Every row of one transaction shares a timestamp, an actor and a request,
    // and states the content hash on both sides of the change: `before`/`backup`
    // already carry the pre-image hash, `inputHash`/`outputHash` say so under the
    // names a reader of the provenance looks for.
    const at = new Date().toISOString();
    let firstRow = true;
    const inlineOps = ops || [];
    const inlineBytes = Buffer.byteLength(JSON.stringify(inlineOps), 'utf8');
    const opsBlobMeta = inlineBytes > OPS_INLINE_LIMIT ? writeJournalOpsBlob(rootAbs, inlineOps) : null;
    try {
    for (const p of plan) {
      const backup = p.st.original ? backupBuffer(rootAbs, p.st.original) : null;
      const afterSymlink = p.after.kind === 'symlink' ? p.after.target : undefined;
      const symlinkHash = afterSymlink !== undefined ? sha1(Buffer.from(`symlink:${afterSymlink}`, 'utf8')) : null;
      const after = afterSymlink !== undefined
        ? symlinkHash
        : p.after.kind === 'file' && p.after.bytes ? sha1(p.after.bytes) : null;
      const beforeSymlink = p.before.kind === 'symlink' ? p.before.target : undefined;
      const beforeKind: JournalBeforeKind = p.before.kind;
      const afterKind: JournalAfterKind = p.after.kind;
      const rowModeChanged = afterKind !== 'symlink' && p.st.mode != null && p.st.originalMode != null && p.st.mode !== p.st.originalMode;
      const imageEol = p.after.kind === 'file' ? p.after.eol : '\n';
      const imageBom = p.after.kind === 'file' ? p.after.bom : false;
      const mixedVector = p.after.kind === 'file' && hasMixedTerminators(p.st.terminators) && p.st.terminators
        ? encodeTerminatorVector(p.st.terminators)
        : undefined;
      prevHash = appendJournal(rootAbs, {
        schema: JOURNAL_SCHEMA_VERSION,
        contentEncoding: 'utf8',
        eol: imageEol,
        bom: imageBom,
        ...(mixedVector !== undefined ? { terminatorCodes: mixedVector } : {}),
        beforeKind,
        afterKind,
        txn,
        idem,
        at,
        op: p.after.kind === 'symlink'
          ? 'symlink'
          : p.after.kind === 'file'
            ? (p.before.kind === 'absent' ? 'create' : 'write')
            : 'delete',
        path: p.rel,
        before: backup,
        ...(backup && p.st.original ? { backupSha256: sha256(p.st.original) } : {}),
        after,
        backup,
        mode: p.st.mode,
        beforeMode: p.st.originalMode,
        ...(rowModeChanged ? { modeChanged: true } : {}),
        ...(beforeSymlink !== undefined ? { beforeSymlink } : {}),
        ...(afterSymlink !== undefined ? { symlink: afterSymlink } : {}),
        actor,
        request,
        inputHash: backup ?? 'absent',
        outputHash: after ?? 'absent',
        ...(parents.length ? { parents } : {}),
        ...(firstRow ? {
          ...(opsBlobMeta
            ? { opsBlob: opsBlobMeta.hash, opsBytes: opsBlobMeta.size }
            : { ops: inlineOps }),
          applyOpts: { fuzzy, keepTrailingWs: opts.keepTrailingWs, lang: opts.lang },
        } : {}),
      }, prevHash);
      firstRow = false;
    }
    // The idempotency index is written once per transaction, after the rows it
    // names, so a crash between the two only costs a fallback scan.
    recordIdem(rootAbs, String(idem), txn);
    recordIdemSignature(rootAbs, String(idem), txn, idemBands);
    } catch (err) {
      for (const p of plan) {
        if (p.tmp) { try { rmSync(p.tmp, { force: true }); } catch { /* temp already gone */ } }
      }
      try { txnProtocol.record('aborted'); } catch { /* best effort */ }
      txnProtocol.transition('aborted');
      commitFailure = `journal write failed: ${(err as Error).message}`;
      return;
    }
    txnProtocol.transition('journaled');
    txnProtocol.transition('committing');
    // The moves themselves are all-or-nothing: if one fails, the ones already
    // done go back to their pre-image. The journal has been written by now, so
    // `thaum recover` can finish any file this could not restore.
    const committed: PlanRow[] = [];
    try {
      for (const p of plan) {
        if (p.symlinkTarget !== undefined) {
          try { lstatSync(p.abs); rmSync(p.abs, { force: true }); } catch { /* absent */ }
          symlinkSync(p.symlinkTarget, p.abs);
          committed.push(p);
          continue;
        }
        if (!p.nextBuf) {
          try { lstatSync(p.target); rmSync(p.target, { force: true }); } catch { /* absent */ }
          committed.push(p);
          continue;
        }
        if (!p.tmp) throw new Error(`staged write for ${p.rel} has no temp file`);
        renameSync(p.tmp, p.target);
        committed.push(p);
        if (p.st.mode != null) {
          try { chmodSync(p.target, p.st.mode); } catch { /* chmod is best-effort on some filesystems */ }
        }
      }
      // Durability of the renames above: fsync each directory once, not each
      // file. N files in one directory share one directory-entry update.
      const dirs = new Set<string>();
      for (const p of plan) dirs.add(dirname(p.target) || '.');
      for (const dir of dirs) {
        try {
          const fd = openSync(dir, 'r');
          try { fsyncSync(fd); } finally { closeSync(fd); }
        } catch { /* directory fsync is best effort on some platforms */ }
      }
      // Read back every landed target before recording the transaction as
      // committed. A short/torn rename must not be reported as success.
      txnProtocol.transition('verifying');
      let checked = 0;
      let mismatches = 0;
      for (const p of plan) {
        checked += 1;
        let ok = true;
        if (p.after.kind === 'symlink') {
          try { ok = lstatSync(p.abs).isSymbolicLink() && readlinkSync(p.abs) === p.after.target; } catch { ok = false; }
        } else if (p.after.kind === 'absent') {
          let present = false;
          try { lstatSync(p.target); present = true; } catch { present = false; }
          ok = !present;
        } else {
          try { ok = p.after.bytes != null && readFileSync(p.target).equals(p.after.bytes); } catch { ok = false; }
        }
        if (!ok) {
          mismatches += 1;
          postCommitVerification = { checked, mismatches };
          throw new Error(`post-commit verification failed for ${p.rel}: on-disk post-image does not match the planned bytes`);
        }
      }
      postCommitVerification = { checked, mismatches: 0 };
      txnProtocol.record('committed');
      txnProtocol.transition('committed');
    } catch (err) {
      if (txnProtocol.currentPhase === 'committing' || txnProtocol.currentPhase === 'verifying') txnProtocol.transition('rolling-back');
      const unrestored = restorePreImages(
        [...committed].reverse().map((p) => ({
          abs: p.abs,
          rel: p.rel,
          original: p.before.kind === 'file' || p.before.kind === 'symlink' ? p.before.bytes : null,
          mode: p.st.originalMode,
          beforeSymlink: p.before.kind === 'symlink' ? p.before.target : undefined,
          beforeKind: p.before.kind,
        })),
      );
      for (const p of plan) {
        if (p.tmp && !committed.includes(p)) { try { rmSync(p.tmp, { force: true }); } catch { /* already gone */ } }
      }
      if (!unrestored.length) {
        txnProtocol.record('aborted');
        txnProtocol.transition('aborted');
      } else {
        txnProtocol.transition('failed');
      }
      commitFailure = unrestored.length
        ? `${(err as Error).message}; could not restore ${unrestored.join(', ')} — run \`thaum recover\` to restore from the journal`
        : `${(err as Error).message}; rolled back ${plural(committed.length, 'file')}, nothing was left half-applied`;
    }
  });
  } catch (err) {
    const message = (err as Error).message || String(err);
    // Existing contract: a held/changed lock is an exception (the caller must
    // retry or inspect the live lock). Failures inside the locked apply are
    // reported through the documented errors result instead.
    if (/another apply is running|another apply may be running|apply lock in .* changed while checking staleness|could not acquire the apply lock/.test(message)) {
      throw err;
    }
    commitFailure = `apply failed: ${message}`;
  }

  if (replayed) return replayed;
  if (journalBlocked) {
    return {
      applied: NO_LANDED, dryRun: false, results: [], errors: [journalBlocked], blocked: true, journal: journalPath,
      failures: [{ path: '', code: 'journal', detail: journalBlocked }],
    };
  }
  if (conflicts.length) return blocked(conflicts);
  if (commitFailure) {
    return {
      applied: NO_LANDED, dryRun: false, results: [], errors: [commitFailure], blocked: true, journal: journalPath,
      failures: [{ path: '', code: 'commit-failed', detail: commitFailure }],
      verified: false,
      ...(postCommitVerification ? { verification: postCommitVerification } : {}),
    };
  }

  return {
    applied: landedCount(applied), planned: applied, dryRun, results, errors,
    failures: structuredFailures(errors), journal: journalPath,
    verified: true,
    verification: postCommitVerification ?? { checked: 0, mismatches: 0 },
    ...(excluded.length ? { excluded } : {}),
    ...(nearDuplicateHints ? { nearDuplicateHints } : {}),
  };
}

export { detectEol, encodeText };
