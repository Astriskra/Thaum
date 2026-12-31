// Version-control detection for repository-aware replies.
//
// The module is split into a cheap filesystem locator (`locate`) and a cached
// inspector (`inspect`). Detection never assumes one CLI: a colocated checkout
// prefers `.jj`, a broken marker stops the upward walk, and failures are
// classified with actionable reasons instead of collapsing into "not runnable".
// Legacy synchronous helpers (`detectVcs`, `describeVcs`) stay available for
// synchronous callers and tests; they use the same state model and probes.

import { lstatSync, readFileSync, statSync } from 'node:fs';
import { spawnSync, execFile } from 'node:child_process';
import { delimiter, dirname, join, relative, resolve, sep } from 'node:path';

export type VcsKind = 'git' | 'jj' | 'none';

export type UnavailableReason =
  | 'not-installed'
  | 'timeout'
  | 'output-too-large'
  | 'dubious-ownership'
  | 'not-a-worktree'
  | 'corrupt'
  | 'signalled'
  | 'exit'
  | 'not-requested';

export type Head =
  | { t: 'branch'; name: string }
  | { t: 'detached' }
  | { t: 'unknown' };

export interface WorkCounts {
  staged: number;
  unstaged: number;
  untracked: number;
  conflicted: number;
  renamed: number;
}

export type Work =
  | { t: 'clean'; counts?: WorkCounts }
  | ({ t: 'dirty'; entries?: number } & WorkCounts)
  | { t: 'unknown'; reason: UnavailableReason; detail?: string };

export type MarkerOutcome =
  | { t: 'found'; kind: 'git' | 'jj'; dir: string; marker: string }
  | { t: 'broken'; kind: 'git' | 'jj'; dir: string; marker: string; reason: string; detail?: string }
  | { t: 'none' };

export interface GitView {
  head: Head;
  work: Work;
  branch: string | null;
  dirty: boolean | null;
  changed: number | null;
  summary: string;
}

export interface VcsStatus {
  kind: VcsKind;
  /** Absolute repository root, or null when no marker was found. */
  root: string | null;
  /** Root relative to the probe directory, for stable user-facing text. */
  displayRoot: string;
  /** Legacy projected view: first local bookmark / git branch, or null. */
  branch: string | null;
  /** jj change id, when `jj` is installed and answers. */
  changeId: string | null;
  dirty: boolean | null;
  changed: number | null;
  /** Deterministic sentence describing the repository state. */
  summary: string;
  /** Explicit typed head/work state (no illegal branch+detached combos). */
  head: Head;
  work: Work;
  /** Local jj bookmarks; remote refs are intentionally excluded. */
  bookmarks: string[];
  reason?: UnavailableReason;
  detail?: string;
  stderrTail?: string;
  /** Colocated git view when jj is unavailable; clearly labeled, not truth. */
  fallbackGit?: GitView;
  marker?: { kind: 'git' | 'jj'; dir: string };
}

export interface InspectOptions {
  /** When false, skip the dirtiness child process (identity-only / FS fast path). */
  work?: boolean;
  timeoutMs?: number;
  now?: number;
}

export interface VcsProbeEvent {
  cmd: string;
  ok: boolean;
  durationMs: number;
  reason?: UnavailableReason;
  cacheHit?: boolean;
}

const MAX_BUFFER = 64 * 1024 * 1024;
const STDERR_LIMIT = 8 * 1024;
const DEFAULT_TIMEOUT = 1500;
const CACHE_TTL_MS = 2000;
const CACHE_LIMIT = 128;

interface GitDirInfo {
  dir: string;
  commonDir: string;
}

type RunResult =
  | { ok: true; status: number; stdout: string; stderr: string; durationMs: number }
  | {
      ok: false; status: number | null; stdout: string; stderr: string;
      reason: UnavailableReason; detail?: string; durationMs: number;
    };

interface GitRaw {
  head: Head;
  work: Work;
  entries: number | null;
  reason?: UnavailableReason;
  detail?: string;
  stderrTail?: string;
}

interface JjRaw {
  ok: boolean;
  changeId: string | null;
  bookmarks: string[];
  work: Work;
  entries: number | null;
  reason?: UnavailableReason;
  detail?: string;
  stderrTail?: string;
}

/* ------------------------------- diagnostics ------------------------------ */

const recentProbes: VcsProbeEvent[] = [];
let probeListener: ((event: VcsProbeEvent) => void) | null = null;

export function getVcsDiagnostics(): readonly VcsProbeEvent[] {
  return [...recentProbes];
}

export function resetVcsDiagnostics(): void {
  recentProbes.length = 0;
}

export function setVcsProbeListener(listener: ((event: VcsProbeEvent) => void) | null): void {
  probeListener = listener;
}

function recordProbe(event: VcsProbeEvent): void {
  recentProbes.push(event);
  while (recentProbes.length > 64) recentProbes.shift();
  if (probeListener) {
    try { probeListener(event); } catch { /* telemetry must never break probing */ }
  }
}

/* --------------------------------- env/run -------------------------------- */

/** Remove git/jj override variables so `-C root` is authoritative and probes are hermetic. */
export function sanitizedVcsEnv(source: NodeJS.ProcessEnv = process.env): NodeJS.ProcessEnv {
  const out: NodeJS.ProcessEnv = {};
  for (const [key, value] of Object.entries(source)) {
    if (value === undefined) continue;
    if (/^GIT_/i.test(key) || /^JJ_/i.test(key)) continue;
    out[key] = value;
  }
  out.LC_ALL = 'C';
  out.LANG = 'C';
  return out;
}

function tailText(value: unknown, limit = STDERR_LIMIT): string {
  const text = typeof value === 'string' ? value : value == null ? '' : String(value);
  return text.length > limit ? text.slice(-limit) : text;
}

function firstLine(text: string): string {
  const line = text.split(/\r?\n/).map((l) => l.trim()).find(Boolean) || '';
  return line.length > 240 ? `${line.slice(0, 240)}…` : line;
}

function classifyStderr(stderr: string): { reason: UnavailableReason; detail?: string } {
  const lower = stderr.toLowerCase();
  if (/dubious ownership|detected dubious ownership/.test(lower)) {
    return { reason: 'dubious-ownership', detail: firstLine(stderr) || 'dubious ownership' };
  }
  if (/must be run in a work tree/.test(lower)) {
    return { reason: 'not-a-worktree', detail: firstLine(stderr) || 'not a work tree' };
  }
  if (/not a git repository|not a jj repository|no jj repo/.test(lower)) {
    return { reason: 'corrupt', detail: firstLine(stderr) || 'not a repository' };
  }
  if (/bad object|index file corrupt|corrupt|loose object|fatal: bad|invalid object/.test(lower)) {
    return { reason: 'corrupt', detail: firstLine(stderr) || 'corrupt repository' };
  }
  return { reason: 'exit', detail: firstLine(stderr) || undefined };
}

function errorCode(err: unknown): string | undefined {
  if (!err || typeof err !== 'object') return undefined;
  const code = (err as { code?: unknown }).code;
  return typeof code === 'string' ? code : undefined;
}

function classifyRunError(err: unknown, stderr: string, status: number | null, timedOut: boolean): { reason: UnavailableReason; detail?: string } {
  const code = errorCode(err);
  if (code === 'ENOENT') return { reason: 'not-installed', detail: 'executable not found' };
  if (code === 'ETIMEDOUT' || timedOut) return { reason: 'timeout', detail: 'probe timed out' };
  if (code === 'ENOBUFS') return { reason: 'output-too-large', detail: 'status output exceeded the buffer limit' };
  if (status === null) return { reason: 'signalled', detail: err instanceof Error ? err.message : 'terminated by signal' };
  return classifyStderr(stderr);
}

function probeSync(cmd: string, args: readonly string[], cwd: string, timeoutMs: number): RunResult {
  const started = performance.now();
  try {
    const res = spawnSync(cmd, args, {
      cwd,
      encoding: 'utf8',
      timeout: timeoutMs,
      windowsHide: true,
      maxBuffer: MAX_BUFFER,
      env: sanitizedVcsEnv(),
    });
    const durationMs = Math.round(performance.now() - started);
    const stdout = typeof res.stdout === 'string' ? res.stdout : '';
    const stderr = tailText(res.stderr);
    if (res.error) {
      const failure = classifyRunError(res.error, stderr, res.status ?? null, errorCode(res.error) === 'ETIMEDOUT');
      recordProbe({ cmd, ok: false, durationMs, reason: failure.reason });
      return { ok: false, status: res.status ?? null, stdout, stderr, ...failure, durationMs };
    }
    if (res.status === null) {
      const failure = classifyRunError(null, stderr, null, false);
      recordProbe({ cmd, ok: false, durationMs, reason: failure.reason });
      return { ok: false, status: null, stdout, stderr, ...failure, durationMs };
    }
    if (res.status !== 0) {
      const failure = classifyStderr(stderr);
      recordProbe({ cmd, ok: false, durationMs, reason: failure.reason });
      return { ok: false, status: res.status, stdout, stderr, ...failure, durationMs };
    }
    recordProbe({ cmd, ok: true, durationMs });
    return { ok: true, status: res.status, stdout, stderr, durationMs };
  } catch (err) {
    const durationMs = Math.round(performance.now() - started);
    const failure = classifyRunError(err, '', null, false);
    recordProbe({ cmd, ok: false, durationMs, reason: failure.reason });
    return { ok: false, status: null, stdout: '', stderr: '', ...failure, durationMs };
  }
}

function probeAsync(cmd: string, args: readonly string[], cwd: string, timeoutMs: number): Promise<RunResult> {
  const started = performance.now();
  return new Promise<RunResult>((resolveResult) => {
    try {
      execFile(cmd, [...args], {
        cwd,
        encoding: 'utf8',
        timeout: timeoutMs,
        windowsHide: true,
        maxBuffer: MAX_BUFFER,
        env: sanitizedVcsEnv(),
      }, (err, stdoutArg, stderrArg) => {
        const durationMs = Math.round(performance.now() - started);
        const stdout = typeof stdoutArg === 'string' ? stdoutArg : '';
        const stderr = tailText(stderrArg);
        if (err) {
          const code = errorCode(err);
          const timedOut = code === 'ETIMEDOUT' || (err as { killed?: boolean }).killed === true;
          const statusValue = (err as unknown as { status?: unknown }).status;
          const status = typeof statusValue === 'number'
            ? statusValue
            : typeof err.code === 'number' ? err.code : null;
          const signal = (err as { signal?: unknown }).signal;
          const failure = code === 'ENOENT' || code === 'ETIMEDOUT' || code === 'ENOBUFS'
            ? classifyRunError(err, stderr, status, timedOut)
            : signal != null && status === null
              ? { reason: 'signalled' as const, detail: String(signal) }
              : status != null && status > 0
                ? classifyStderr(stderr)
                : classifyRunError(err, stderr, status, timedOut);
          recordProbe({ cmd, ok: false, durationMs, reason: failure.reason });
          resolveResult({ ok: false, status, stdout, stderr, ...failure, durationMs });
          return;
        }
        recordProbe({ cmd, ok: true, durationMs });
        resolveResult({ ok: true, status: 0, stdout, stderr, durationMs });
      });
    } catch (err) {
      const durationMs = Math.round(performance.now() - started);
      const failure = classifyRunError(err, '', null, false);
      recordProbe({ cmd, ok: false, durationMs, reason: failure.reason });
      resolveResult({ ok: false, status: null, stdout: '', stderr: '', ...failure, durationMs });
    }
  });
}

/* ------------------------------ marker locating ---------------------------- */

function lstatPresent(path: string): { present: boolean; error?: Error } {
  try {
    const st = lstatSync(path, { throwIfNoEntry: false });
    return { present: Boolean(st), ...(st ? {} : {}) };
  } catch (err) {
    return { present: true, error: err as Error };
  }
}

function resolveGitDir(markerDir: string): { ok: true; info: GitDirInfo } | { ok: false; reason: string; detail: string } {
  const dot = join(markerDir, '.git');
  try {
    const st = statSync(dot);
    if (st.isDirectory()) return { ok: true, info: { dir: dot, commonDir: dot } };
    if (!st.isFile()) return { ok: false, reason: 'invalid-marker', detail: '.git is not a directory or gitdir file' };
  } catch (err) {
    const code = errorCode(err);
    if (code === 'ENOENT') {
      try { lstatSync(dot); return { ok: false, reason: 'dangling-marker', detail: '.git marker target is missing (dangling symlink)' }; } catch { return { ok: false, reason: 'missing-marker', detail: '.git marker not present' }; }
    }
    return { ok: false, reason: 'unreadable-marker', detail: err instanceof Error ? err.message : '.git marker unreadable' };
  }
  let raw: string;
  try {
    raw = readFileSync(dot, 'utf8');
  } catch (err) {
    return { ok: false, reason: 'invalid-marker', detail: err instanceof Error ? err.message : '.git file unreadable' };
  }
  const m = /^gitdir:\s*(.+)$/im.exec(raw);
  if (!m) return { ok: false, reason: 'invalid-marker', detail: '.git file has no gitdir: line' };
  const dir = resolve(markerDir, m[1]!.trim());
  try {
    if (!statSync(dir).isDirectory()) return { ok: false, reason: 'invalid-marker', detail: `gitdir target is not a directory: ${dir}` };
  } catch {
    return { ok: false, reason: 'dangling-gitdir', detail: `gitdir target is missing: ${dir}` };
  }
  let commonDir = dir;
  try {
    const common = readFileSync(join(dir, 'commondir'), 'utf8').trim();
    if (common) commonDir = resolve(dir, common);
  } catch { /* a normal repository has no commondir file */ }
  return { ok: true, info: { dir, commonDir } };
}

function markerAt(dir: string, kind: 'git' | 'jj'): MarkerOutcome | null {
  const marker = kind === 'jj' ? '.jj' : '.git';
  const p = join(dir, marker);
  const present = lstatPresent(p);
  if (!present.present) return null;
  if (present.error) {
    return { t: 'broken', kind, dir, marker, reason: 'unreadable-marker', detail: present.error.message };
  }
  if (kind === 'jj') {
    try {
      if (!statSync(p).isDirectory()) return { t: 'broken', kind, dir, marker, reason: 'invalid-marker', detail: '.jj is not a directory' };
    } catch {
      return { t: 'broken', kind, dir, marker, reason: 'dangling-marker', detail: '.jj marker target is missing (dangling symlink)' };
    }
    return { t: 'found', kind, dir, marker };
  }
  const resolved = resolveGitDir(dir);
  if (!resolved.ok) return { t: 'broken', kind, dir, marker, reason: resolved.reason, detail: resolved.detail };
  return { t: 'found', kind, dir, marker };
}

function ceilingsFromEnv(): Set<string> {
  const raw = process.env.GIT_CEILING_DIRECTORIES;
  const out = new Set<string>();
  if (!raw) return out;
  for (const item of raw.split(delimiter)) {
    const trimmed = item.trim();
    if (trimmed) out.add(resolve(trimmed));
  }
  return out;
}

function findMarkerSync(start: string): MarkerOutcome {
  let dir = resolve(start);
  const ceilings = ceilingsFromEnv();
  for (;;) {
    // `.jj` wins in a colocated checkout: jj is the active manager when present.
    const jj = markerAt(dir, 'jj');
    if (jj) return jj;
    const git = markerAt(dir, 'git');
    if (git) return git;
    const parent = dirname(dir);
    if (parent === dir) break;
    if (ceilings.has(parent)) break;
    try {
      if (statSync(dir).dev !== statSync(parent).dev) break;
    } catch { /* filesystem boundary check is best effort */ }
    dir = parent;
  }
  return { t: 'none' };
}

const locateMemo = new Map<string, { kind: 'git' | 'jj'; dir: string }>();
const LOCATE_MEMO_LIMIT = 256;

function locateSync(startInput: string): MarkerOutcome {
  const start = resolve(startInput || process.cwd());
  const memo = locateMemo.get(start);
  if (memo) {
    const current = markerAt(memo.dir, memo.kind);
    if (current) return current;
    locateMemo.delete(start);
  }
  const outcome = findMarkerSync(start);
  if (outcome.t !== 'none') {
    if (locateMemo.size >= LOCATE_MEMO_LIMIT) {
      const oldest = locateMemo.keys().next().value;
      if (oldest !== undefined) locateMemo.delete(oldest);
    }
    locateMemo.set(start, { kind: outcome.kind, dir: outcome.dir });
  }
  return outcome;
}

/** Cheap FS-only upward walk; never spawns a child process. */
export async function locate(probeRoot: string = process.cwd()): Promise<MarkerOutcome> {
  return locateSync(probeRoot);
}

function displayRootFor(start: string, root: string | null): string {
  if (!root) return '.';
  const rel = relative(resolve(start), root);
  if (!rel || rel === '') return '.';
  if (rel === '..' || rel.startsWith(`..${sep}`) || rel.startsWith('../')) return root.replace(/\\/g, '/');
  return rel.replace(/\\/g, '/');
}

/* -------------------------------- git probe -------------------------------- */

function headFromGitDir(dir: string): Head {
  try {
    const head = readFileSync(join(dir, 'HEAD'), 'utf8').trim();
    if (!head) return { t: 'unknown' };
    const m = /^ref:\s*refs\/heads\/(.+)$/.exec(head);
    if (m) return { t: 'branch', name: m[1]! };
    const full = /^ref:\s*(.+)$/.exec(head);
    if (full) return { t: 'branch', name: full[1]! };
    if (/^[0-9a-f]{40}(?:[0-9a-f]{24})?$/i.test(head)) return { t: 'detached' };
    return { t: 'unknown' };
  } catch {
    return { t: 'unknown' };
  }
}

/** FS-only git head read; exported for identity-only callers and tests. */
export function readGitHead(markerDir: string): Head {
  const resolved = resolveGitDir(markerDir);
  return resolved.ok ? headFromGitDir(resolved.info.dir) : { t: 'unknown' };
}

function branchOfHead(head: Head): string | null {
  return head.t === 'branch' ? head.name : null;
}

function parsePorcelainV2(out: string): { head?: Head; counts: WorkCounts; entries: number } {
  const counts: WorkCounts = { staged: 0, unstaged: 0, untracked: 0, conflicted: 0, renamed: 0 };
  let head: Head | undefined;
  let entries = 0;
  const tokens = out.split('\0');
  for (let i = 0; i < tokens.length; i += 1) {
    const rec = tokens[i]!;
    if (!rec) continue;
    if (rec.startsWith('# branch.head ')) {
      const value = rec.slice('# branch.head '.length).trim();
      if (value === '(detached)') head = { t: 'detached' };
      else if (value) head = { t: 'branch', name: value };
      continue;
    }
    if (rec.startsWith('#')) continue;
    if (rec.startsWith('1 ')) {
      entries += 1;
      const m = /^1 ([^ ]{2}) /.exec(rec);
      if (m) {
        if (m[1]![0] !== '.') counts.staged += 1;
        if (m[1]![1] !== '.') counts.unstaged += 1;
      }
    } else if (rec.startsWith('2 ')) {
      entries += 1;
      counts.renamed += 1;
      const m = /^2 ([^ ]{2}) /.exec(rec);
      if (m) {
        if (m[1]![0] !== '.') counts.staged += 1;
        if (m[1]![1] !== '.') counts.unstaged += 1;
      }
      i += 1; // with -z the original path is the next NUL token
    } else if (rec.startsWith('u ')) {
      entries += 1;
      counts.conflicted += 1;
    } else if (rec.startsWith('? ')) {
      entries += 1;
      counts.untracked += 1;
    }
  }
  return { ...(head ? { head } : {}), counts, entries };
}

function statusCountsWork(counts: WorkCounts, entries: number): Work {
  if (entries === 0) return { t: 'clean', counts };
  return { t: 'dirty', entries, ...counts };
}

function gitStatusArgs(root: string): string[] {
  return [
    '--no-optional-locks', '-C', root, '-c', 'core.fsmonitor=false',
    'status', '--porcelain=v2', '-z', '--branch', '--untracked-files=normal',
  ];
}

function isBareGitDir(info: GitDirInfo): boolean {
  for (const cfg of [join(info.commonDir, 'config'), join(info.dir, 'config')]) {
    try {
      const raw = readFileSync(cfg, 'utf8');
      if (/^\s*bare\s*=\s*true\s*$/im.test(raw)) return true;
    } catch { /* missing config */ }
  }
  return false;
}

function interpretGitRun(markerDir: string, res: RunResult, opts: InspectOptions): GitRaw {
  const resolved = resolveGitDir(markerDir);
  const fsHead = resolved.ok ? headFromGitDir(resolved.info.dir) : { t: 'unknown' as const };
  if (opts.work === false) {
    return { head: fsHead, work: { t: 'unknown', reason: 'not-requested', detail: 'identity-only probe' }, entries: null };
  }
  if (resolved.ok && isBareGitDir(resolved.info)) {
    return {
      head: fsHead,
      work: { t: 'unknown', reason: 'not-a-worktree', detail: 'bare repository (core.bare=true)' },
      entries: null,
    };
  }
  if (!res.ok) {
    return {
      head: fsHead,
      work: { t: 'unknown', reason: res.reason, detail: res.detail },
      entries: null,
      reason: res.reason,
      ...(res.detail ? { detail: res.detail } : {}),
      ...(res.stderr ? { stderrTail: res.stderr } : {}),
    };
  }
  const parsed = parsePorcelainV2(res.stdout);
  return {
    head: parsed.head ?? fsHead,
    work: statusCountsWork(parsed.counts, parsed.entries),
    entries: parsed.entries,
  };
}

function gitRawSync(markerDir: string, opts: InspectOptions): GitRaw {
  const resolved = resolveGitDir(markerDir);
  const work = opts.work !== false;
  if (!work) return interpretGitRun(markerDir, { ok: true, status: 0, stdout: '', stderr: '', durationMs: 0 }, opts);
  if (resolved.ok && isBareGitDir(resolved.info)) {
    return interpretGitRun(markerDir, { ok: true, status: 0, stdout: '', stderr: '', durationMs: 0 }, opts);
  }
  const root = markerDir;
  const res = probeSync('git', gitStatusArgs(root), root, opts.timeoutMs ?? DEFAULT_TIMEOUT);
  return interpretGitRun(markerDir, res, opts);
}

async function gitRawAsync(markerDir: string, opts: InspectOptions): Promise<GitRaw> {
  const resolved = resolveGitDir(markerDir);
  const work = opts.work !== false;
  if (!work) return interpretGitRun(markerDir, { ok: true, status: 0, stdout: '', stderr: '', durationMs: 0 }, opts);
  if (resolved.ok && isBareGitDir(resolved.info)) {
    return interpretGitRun(markerDir, { ok: true, status: 0, stdout: '', stderr: '', durationMs: 0 }, opts);
  }
  const res = await probeAsync('git', gitStatusArgs(markerDir), markerDir, opts.timeoutMs ?? DEFAULT_TIMEOUT);
  return interpretGitRun(markerDir, res, opts);
}

/* --------------------------------- jj probe -------------------------------- */

const JJ_TEMPLATE_WORK = 'change_id.short() ++ "\\0" ++ local_bookmarks.map(|b| b.name()).join("\\0") ++ "\\0" ++ if(empty, "clean", "dirty") ++ "\\0" ++ diff.files().len()';
const JJ_TEMPLATE_ID = 'change_id.short() ++ "\\0" ++ local_bookmarks.map(|b| b.name()).join("\\0")';
const JJ_TEMPLATE_ID_OLD = 'change_id.short() ++ "\\0" ++ bookmarks';

function jjTemplateArgs(template: string, ignoreWorkingCopy: boolean): string[] {
  return [
    '--no-pager', '--color=never',
    ...(ignoreWorkingCopy ? ['--ignore-working-copy'] : []),
    'log', '-r', '@', '--no-graph', '-T', template,
  ];
}

function parseJjTemplate(stdout: string, includeWork: boolean): { changeId: string | null; bookmarks: string[]; work: Work; entries: number | null } {
  const raw = stdout.replace(/\r?\n$/, '');
  const parts = raw.split('\0');
  let statusRaw = '';
  let countRaw = '';
  if (includeWork) {
    countRaw = parts.pop() ?? '';
    statusRaw = parts.pop() ?? '';
  }
  const changeId = parts.shift()?.trim() || null;
  const bookmarks = parts
    .map((p) => p.replace(/\r?\n$/, '').trim())
    .filter((name) => name.length > 0);
  if (!includeWork) {
    return { changeId, bookmarks, work: { t: 'unknown', reason: 'not-requested', detail: 'identity-only probe' }, entries: null };
  }
  const countMatch = /^\s*(\d+)\s*$/.exec(countRaw);
  if (statusRaw === 'clean' && countMatch && Number(countMatch[1]) === 0) {
    return { changeId, bookmarks, work: { t: 'clean' }, entries: 0 };
  }
  if (statusRaw === 'dirty') {
    const count = countMatch ? Number(countMatch[1]) : null;
    if (count !== null && Number.isFinite(count)) {
      return {
        changeId, bookmarks, entries: count,
        work: { t: 'dirty', entries: count, staged: 0, unstaged: count, untracked: 0, conflicted: 0, renamed: 0 },
      };
    }
  }
  if (statusRaw === 'clean') {
    const count = countMatch ? Number(countMatch[1]) : 0;
    if (count === 0) return { changeId, bookmarks, work: { t: 'clean' }, entries: 0 };
  }
  return { changeId, bookmarks, work: { t: 'unknown', reason: 'corrupt', detail: 'unexpected jj template output' }, entries: null };
}

function parseJjStatusText(stdout: string): number {
  let inChanges = false;
  let changed = 0;
  for (const line of stdout.split(/\r?\n/)) {
    if (/^Working copy changes:\s*$/i.test(line)) { inChanges = true; continue; }
    // Modern jj prints `Parent commit (@-):`; older versions print `Parent commit:`. The dead
    // `Working copy parent:` sentinel was removed.
    if (/^(?:Working copy parent|Parent commit)(?:\s*\([^)]*\))?\s*:/i.test(line)) { inChanges = false; continue; }
    if (inChanges && /^\s*[A-Z?]\s+\S/.test(line)) changed += 1;
  }
  return changed;
}

interface JjLegacyResult { ok: boolean; changeId: string | null; bookmarks: string[]; changed: number | null; reason?: UnavailableReason; detail?: string; stderrTail?: string; }

function jjLegacySync(root: string, opts: InspectOptions): JjLegacyResult {
  const timeout = opts.timeoutMs ?? DEFAULT_TIMEOUT;
  const status = probeSync('jj', ['--no-pager', '--color=never', 'status'], root, timeout);
  if (!status.ok) {
    return { ok: false, changeId: null, bookmarks: [], changed: null, reason: status.reason, ...(status.detail ? { detail: status.detail } : {}), stderrTail: status.stderr };
  }
  const changed = parseJjStatusText(status.stdout);
  let idRun = probeSync('jj', jjTemplateArgs(JJ_TEMPLATE_ID, true), root, timeout);
  if (!idRun.ok) idRun = probeSync('jj', jjTemplateArgs(JJ_TEMPLATE_ID_OLD, true), root, timeout);
  let changeId: string | null = null;
  let bookmarks: string[] = [];
  if (idRun.ok) {
    const parsed = parseJjTemplate(idRun.stdout, false);
    changeId = parsed.changeId;
    bookmarks = parsed.bookmarks;
  }
  return { ok: true, changeId, bookmarks, changed };
}

async function jjLegacyAsync(root: string, opts: InspectOptions): Promise<JjLegacyResult> {
  const timeout = opts.timeoutMs ?? DEFAULT_TIMEOUT;
  const status = await probeAsync('jj', ['--no-pager', '--color=never', 'status'], root, timeout);
  if (!status.ok) {
    return { ok: false, changeId: null, bookmarks: [], changed: null, reason: status.reason, ...(status.detail ? { detail: status.detail } : {}), stderrTail: status.stderr };
  }
  const changed = parseJjStatusText(status.stdout);
  let idRun = await probeAsync('jj', jjTemplateArgs(JJ_TEMPLATE_ID, true), root, timeout);
  if (!idRun.ok) idRun = await probeAsync('jj', jjTemplateArgs(JJ_TEMPLATE_ID_OLD, true), root, timeout);
  let changeId: string | null = null;
  let bookmarks: string[] = [];
  if (idRun.ok) {
    const parsed = parseJjTemplate(idRun.stdout, false);
    changeId = parsed.changeId;
    bookmarks = parsed.bookmarks;
  }
  return { ok: true, changeId, bookmarks, changed };
}

function jjWorkFromChanged(changed: number): Work {
  if (changed === 0) return { t: 'clean' };
  return { t: 'dirty', entries: changed, staged: 0, unstaged: changed, untracked: 0, conflicted: 0, renamed: 0 };
}

function interpretJjTemplateRun(res: RunResult): JjRaw {
  if (!res.ok) {
    return {
      ok: false, changeId: null, bookmarks: [],
      work: { t: 'unknown', reason: res.reason, ...(res.detail ? { detail: res.detail } : {}) },
      entries: null, reason: res.reason,
      ...(res.detail ? { detail: res.detail } : {}),
      ...(res.stderr ? { stderrTail: res.stderr } : {}),
    };
  }
  return { ok: true, ...parseJjTemplate(res.stdout, true) };
}

function interpretJjIdentityRun(res: RunResult): JjRaw {
  if (!res.ok) {
    return {
      ok: false, changeId: null, bookmarks: [],
      work: { t: 'unknown', reason: res.reason, ...(res.detail ? { detail: res.detail } : {}) },
      entries: null, reason: res.reason,
      ...(res.detail ? { detail: res.detail } : {}),
      ...(res.stderr ? { stderrTail: res.stderr } : {}),
    };
  }
  return { ok: true, ...parseJjTemplate(res.stdout, false) };
}

function jjRawSync(root: string, opts: InspectOptions): JjRaw {
  const timeout = opts.timeoutMs ?? DEFAULT_TIMEOUT;
  if (opts.work === false) {
    return interpretJjIdentityRun(probeSync('jj', jjTemplateArgs(JJ_TEMPLATE_ID, true), root, timeout));
  }
  const primary = probeSync('jj', jjTemplateArgs(JJ_TEMPLATE_WORK, false), root, timeout);
  if (primary.ok) return interpretJjTemplateRun(primary);
  if (primary.reason === 'exit') {
    const legacy = jjLegacySync(root, opts);
    if (legacy.ok && legacy.changed !== null) {
      return { ok: true, changeId: legacy.changeId, bookmarks: legacy.bookmarks, work: jjWorkFromChanged(legacy.changed), entries: legacy.changed };
    }
  }
  return interpretJjTemplateRun(primary);
}

async function jjRawAsync(root: string, opts: InspectOptions): Promise<JjRaw> {
  const timeout = opts.timeoutMs ?? DEFAULT_TIMEOUT;
  if (opts.work === false) {
    return interpretJjIdentityRun(await probeAsync('jj', jjTemplateArgs(JJ_TEMPLATE_ID, true), root, timeout));
  }
  const primary = await probeAsync('jj', jjTemplateArgs(JJ_TEMPLATE_WORK, false), root, timeout);
  if (primary.ok) return interpretJjTemplateRun(primary);
  if (primary.reason === 'exit') {
    const legacy = await jjLegacyAsync(root, opts);
    if (legacy.ok && legacy.changed !== null) {
      return { ok: true, changeId: legacy.changeId, bookmarks: legacy.bookmarks, work: jjWorkFromChanged(legacy.changed), entries: legacy.changed };
    }
  }
  return interpretJjTemplateRun(primary);
}

/* --------------------------------- summaries -------------------------------- */

function headText(head: Head): string {
  if (head.t === 'branch') return `branch ${head.name}`;
  if (head.t === 'detached') return 'detached HEAD';
  return 'branch unknown';
}

function workDirty(work: Work): boolean | null {
  if (work.t === 'clean') return false;
  if (work.t === 'dirty') return true;
  return null;
}

function workChanged(work: Work): number | null {
  if (work.t === 'clean') return 0;
  if (work.t === 'dirty') {
    return work.entries ?? (work.staged + work.unstaged + work.untracked + work.conflicted + work.renamed);
  }
  return null;
}

function workSummary(work: Work, tool: 'git' | 'jj'): string {
  if (work.t === 'clean') return tool === 'jj' ? 'working copy clean' : 'working tree clean';
  if (work.t === 'dirty') {
    if (tool === 'jj') {
      const n = work.entries ?? work.unstaged;
      return `working copy has ${n} change${n === 1 ? '' : 's'}`;
    }
    const n = work.entries ?? (work.staged + work.unstaged + work.untracked + work.conflicted + work.renamed);
    return `${n} changed entr${n === 1 ? 'y' : 'ies'} (staged ${work.staged}, unstaged ${work.unstaged}, untracked ${work.untracked}, conflicted ${work.conflicted}, renamed ${work.renamed})`;
  }
  const prefix = tool === 'jj' ? 'working copy status unavailable' : 'working tree status unavailable';
  const detail = work.detail ? `: ${work.detail}` : '';
  switch (work.reason) {
    case 'not-installed': return `${prefix} (${tool} is not installed)`;
    case 'timeout': return `${prefix} (${tool} timed out)`;
    case 'output-too-large': return `${prefix} (${tool} status output exceeded the 64 MiB limit)`;
    case 'dubious-ownership': return `${prefix} (${tool} refused: dubious ownership; see safe.directory)`;
    case 'not-a-worktree': return `${prefix} (${work.detail || `${tool}: not a work tree / bare repository`})`;
    case 'corrupt': return `${prefix} (${tool} repository looks corrupt${detail})`;
    case 'signalled': return `${prefix} (${tool} was terminated by a signal)`;
    case 'not-requested': return tool === 'jj' ? 'working copy status not requested' : 'working tree status not requested';
    case 'exit': return `${prefix} (${tool} status failed${detail})`;
  }
}

function jjReasonText(reason: UnavailableReason | undefined): string {
  switch (reason) {
    case 'not-installed': return 'jj is not installed';
    case 'timeout': return 'jj timed out';
    case 'output-too-large': return 'jj output exceeded the 64 MiB limit';
    case 'dubious-ownership': return 'jj refused: dubious ownership';
    case 'not-a-worktree': return 'not a jj work tree';
    case 'corrupt': return 'jj repository looks corrupt';
    case 'signalled': return 'jj was terminated by a signal';
    case 'not-requested': return 'not requested';
    default: return 'jj probe failed';
  }
}

function buildGitStatus(marker: MarkerOutcome & { t: 'found' }, start: string, raw: GitRaw): VcsStatus {
  const displayRoot = displayRootFor(start, marker.dir);
  const branch = branchOfHead(raw.head);
  const dirty = workDirty(raw.work);
  const changed = raw.entries ?? workChanged(raw.work) ?? null;
  const summary = `git repository at ${displayRoot} · ${headText(raw.head)} · ${workSummary(raw.work, 'git')}`;
  return {
    kind: 'git',
    root: marker.dir,
    displayRoot,
    branch,
    changeId: null,
    dirty,
    changed,
    summary,
    head: raw.head,
    work: raw.work,
    bookmarks: [],
    ...(raw.reason ? { reason: raw.reason } : {}),
    ...(raw.detail ? { detail: raw.detail } : {}),
    ...(raw.stderrTail ? { stderrTail: raw.stderrTail } : {}),
    marker: { kind: 'git', dir: marker.dir },
  };
}

function buildGitView(start: string, marker: MarkerOutcome & { t: 'found' }, raw: GitRaw): GitView {
  const displayRoot = displayRootFor(start, marker.dir);
  const summary = `${headText(raw.head)} · ${workSummary(raw.work, 'git')}`;
  return {
    head: raw.head,
    work: raw.work,
    branch: branchOfHead(raw.head),
    dirty: workDirty(raw.work),
    changed: raw.entries ?? workChanged(raw.work) ?? null,
    summary: `${summary}${displayRoot === '.' ? '' : ` (root ${displayRoot})`}`,
  };
}

function buildJjStatus(marker: MarkerOutcome & { t: 'found' }, start: string, raw: JjRaw, fallback?: GitView): VcsStatus {
  const displayRoot = displayRootFor(start, marker.dir);
  const branch = raw.bookmarks[0] ?? null;
  const dirty = workDirty(raw.work);
  const entries = raw.entries ?? workChanged(raw.work);
  const bits: string[] = [`jj repository at ${displayRoot}`];
  if (raw.changeId) bits.push(`change ${raw.changeId}`);
  else if (!raw.ok) bits.push(`change unavailable (${jjReasonText(raw.reason)})`);
  if (raw.bookmarks.length === 1) bits.push(`bookmark ${raw.bookmarks[0]}`);
  else if (raw.bookmarks.length > 1) bits.push(`bookmarks ${raw.bookmarks.join(', ')}`);
  bits.push(workSummary(raw.work, 'jj'));
  if (fallback) bits.push(`git view: ${fallback.summary}`);
  const summary = bits.join(' · ');
  return {
    kind: 'jj',
    root: marker.dir,
    displayRoot,
    branch,
    changeId: raw.changeId,
    dirty,
    changed: entries,
    summary,
    head: raw.bookmarks.length ? { t: 'branch', name: raw.bookmarks[0]! } : { t: 'unknown' },
    work: raw.work,
    bookmarks: raw.bookmarks,
    ...(raw.reason ? { reason: raw.reason } : {}),
    ...(raw.detail ? { detail: raw.detail } : {}),
    ...(raw.stderrTail ? { stderrTail: raw.stderrTail } : {}),
    ...(fallback ? { fallbackGit: fallback } : {}),
    marker: { kind: 'jj', dir: marker.dir },
  };
}

function buildBrokenStatus(marker: MarkerOutcome & { t: 'broken' }, start: string): VcsStatus {
  const displayRoot = displayRootFor(start, marker.dir);
  const detail = marker.detail ? `${marker.reason}: ${marker.detail}` : marker.reason;
  const work: Work = { t: 'unknown', reason: 'corrupt', detail: `broken marker (${detail})` };
  const summary = `${marker.kind} repository marker at ${displayRoot} is broken (${detail}) — not probing further`;
  return {
    kind: marker.kind,
    root: marker.dir,
    displayRoot,
    branch: null,
    changeId: null,
    dirty: null,
    changed: null,
    summary,
    head: { t: 'unknown' },
    work,
    bookmarks: [],
    reason: 'corrupt',
    detail,
    marker: { kind: marker.kind, dir: marker.dir },
  };
}

function buildNoneStatus(start: string): VcsStatus {
  return {
    kind: 'none',
    root: null,
    displayRoot: '.',
    branch: null,
    changeId: null,
    dirty: null,
    changed: null,
    summary: 'no git or jj repository found here',
    head: { t: 'unknown' },
    work: { t: 'unknown', reason: 'not-a-worktree', detail: `no repository marker found under ${resolve(start)}` },
    bookmarks: [],
  };
}

/* ---------------------------------- caching -------------------------------- */

interface CacheEntry { key: string; root: string; state: VcsStatus; expires: number }

const resultCache = new Map<string, CacheEntry>();
const inflight = new Map<string, Promise<VcsStatus>>();

function statStamp(path: string): string {
  try {
    const st = statSync(path);
    return `${st.size}:${Math.trunc(st.mtimeMs)}:${st.isDirectory() ? 'd' : st.isFile() ? 'f' : 'o'}`;
  } catch {
    return 'absent';
  }
}

function gitCacheKey(marker: MarkerOutcome & { t: 'found' }, opts: InspectOptions): string {
  const resolved = resolveGitDir(marker.dir);
  const dir = resolved.ok ? resolved.info.dir : join(marker.dir, '.git');
  const common = resolved.ok ? resolved.info.commonDir : dir;
  return [
    'git', resolve(marker.dir), opts.work === false ? 'i' : 'w',
    statStamp(join(dir, 'HEAD')),
    statStamp(join(dir, 'index')),
    statStamp(join(common, 'config')),
    statStamp(join(common, 'info', 'exclude')),
    statStamp(join(marker.dir, '.gitignore')),
    statStamp(marker.dir),
  ].join('|');
}

function jjCacheKey(marker: MarkerOutcome & { t: 'found' }, opts: InspectOptions): string {
  return [
    'jj', resolve(marker.dir), opts.work === false ? 'i' : 'w',
    statStamp(join(marker.dir, '.jj')),
    statStamp(join(marker.dir, '.jj', 'repo', 'op_heads', 'heads')),
    statStamp(join(marker.dir, '.jj', 'working_copy', 'checkout')),
    statStamp(join(marker.dir, '.git', 'HEAD')),
    statStamp(join(marker.dir, '.git', 'index')),
    statStamp(join(marker.dir, '.gitignore')),
    statStamp(marker.dir),
  ].join('|');
}

function cacheKeyFor(marker: MarkerOutcome & { t: 'found' }, opts: InspectOptions): string {
  return marker.kind === 'git' ? gitCacheKey(marker, opts) : jjCacheKey(marker, opts);
}

function cacheGet(key: string, now: number): VcsStatus | null {
  const hit = resultCache.get(key);
  if (!hit) return null;
  if (hit.expires <= now) { resultCache.delete(key); return null; }
  resultCache.delete(key);
  resultCache.set(key, hit);
  return hit.state;
}

function cacheSet(key: string, root: string, state: VcsStatus, now: number): void {
  if (resultCache.has(key)) resultCache.delete(key);
  resultCache.set(key, { key, root, state, expires: now + CACHE_TTL_MS });
  while (resultCache.size > CACHE_LIMIT) {
    const oldest = resultCache.keys().next().value;
    if (oldest === undefined) break;
    resultCache.delete(oldest);
  }
}

export function invalidateVcsCache(root?: string): void {
  if (!root) {
    resultCache.clear();
    inflight.clear();
    locateMemo.clear();
    return;
  }
  const abs = resolve(root);
  for (const [key, entry] of resultCache) {
    if (entry.root === abs) resultCache.delete(key);
  }
  for (const key of [...inflight.keys()]) {
    if (key === abs || key.includes(`|${abs}|`)) inflight.delete(key);
  }
  locateMemo.clear();
}

function colocatedGitMarker(dir: string): (MarkerOutcome & { t: 'found' }) | null {
  const outcome = markerAt(dir, 'git');
  return outcome && outcome.t === 'found' ? outcome : null;
}

function jjNeedsFallback(raw: JjRaw): boolean {
  return !raw.ok || raw.work.t === 'unknown' || raw.changeId === null;
}

/* --------------------------------- sync API -------------------------------- */

function detectVcsSync(probeRoot: string, opts: InspectOptions = {}): VcsStatus {
  const start = resolve(probeRoot || process.cwd());
  const marker = locateSync(start);
  if (marker.t === 'none') return buildNoneStatus(start);
  if (marker.t === 'broken') return buildBrokenStatus(marker, start);
  const now = opts.now ?? Date.now();
  const key = cacheKeyFor(marker, opts);
  const hit = cacheGet(key, now);
  if (hit) {
    recordProbe({ cmd: 'cache', ok: true, durationMs: 0, cacheHit: true });
    return hit;
  }
  let state: VcsStatus;
  if (marker.kind === 'git') {
    state = buildGitStatus(marker, start, gitRawSync(marker.dir, opts));
  } else {
    const raw = jjRawSync(marker.dir, opts);
    let fallback: GitView | undefined;
    if (jjNeedsFallback(raw)) {
      const gitMarker = colocatedGitMarker(marker.dir);
      if (gitMarker) fallback = buildGitView(start, gitMarker, gitRawSync(gitMarker.dir, opts));
    }
    state = buildJjStatus(marker, start, raw, fallback);
  }
  cacheSet(key, start, state, now);
  return state;
}

/** Detect Git or jj state under `probeRoot` (default: process.cwd()). */
export function detectVcs(probeRoot: string = process.cwd()): VcsStatus {
  return detectVcsSync(probeRoot);
}

/** Async detection with FS identity fast path support via `opts.work=false`. */
export async function detectVcsAsync(probeRoot: string = process.cwd(), opts: InspectOptions = {}): Promise<VcsStatus> {
  const start = resolve(probeRoot || process.cwd());
  const marker = await locate(start);
  return inspect(marker, start, opts);
}

/* --------------------------------- async API ------------------------------- */

async function inspectFound(marker: MarkerOutcome & { t: 'found' }, start: string, opts: InspectOptions): Promise<VcsStatus> {
  const now = opts.now ?? Date.now();
  const key = cacheKeyFor(marker, opts);
  const hit = cacheGet(key, now);
  if (hit) {
    recordProbe({ cmd: 'cache', ok: true, durationMs: 0, cacheHit: true });
    return hit;
  }
  const existing = inflight.get(key);
  if (existing) {
    recordProbe({ cmd: 'cache', ok: true, durationMs: 0, cacheHit: true });
    return existing;
  }
  const probe = (async (): Promise<VcsStatus> => {
    let state: VcsStatus;
    if (marker.kind === 'git') {
      state = buildGitStatus(marker, start, await gitRawAsync(marker.dir, opts));
    } else {
      const raw = await jjRawAsync(marker.dir, opts);
      let fallback: GitView | undefined;
      if (jjNeedsFallback(raw)) {
        const gitMarker = colocatedGitMarker(marker.dir);
        if (gitMarker) fallback = buildGitView(start, gitMarker, await gitRawAsync(gitMarker.dir, opts));
      }
      state = buildJjStatus(marker, start, raw, fallback);
    }
    cacheSet(key, start, state, now);
    return state;
  })();
  inflight.set(key, probe);
  try {
    return await probe;
  } finally {
    inflight.delete(key);
  }
}

/** Inspect a located marker asynchronously; repeated calls are cached and single-flight. */
export async function inspect(
  marker: MarkerOutcome,
  start: string = marker.t === 'none' ? process.cwd() : marker.dir,
  opts: InspectOptions = {},
): Promise<VcsStatus> {
  const resolvedStart = resolve(start);
  if (marker.t === 'none') return buildNoneStatus(resolvedStart);
  if (marker.t === 'broken') return buildBrokenStatus(marker, resolvedStart);
  return inspectFound(marker, resolvedStart, opts);
}

/** Pure sentence formatting over structured state. */
export function formatVcs(status: VcsStatus): string {
  if (status.kind === 'none') return 'No git or jj repository found here.';
  const core = status.summary.trim();
  const sentence = status.kind === 'git' && core.startsWith('git repository')
    ? `Git${core.slice(3)}`
    : core;
  return sentence.endsWith('.') ? sentence : `${sentence}.`;
}

/** One-line reply text for repository/status intents. */
export function describeVcs(status: VcsStatus): string {
  return formatVcs(status);
}

/* ------------------------------ exported pure helpers ---------------------- */

export function classifyVcsFailure(stderr: string): { reason: UnavailableReason; detail?: string } {
  return classifyStderr(stderr);
}

export function parseGitStatusV2(out: string): ReturnType<typeof parsePorcelainV2> {
  return parsePorcelainV2(out);
}

export function parseJjTemplateOutput(out: string, includeWork = true): ReturnType<typeof parseJjTemplate> {
  return parseJjTemplate(out, includeWork);
}

export function parseJjStatusOutput(out: string): number {
  return parseJjStatusText(out);
}

export function gitStatusArgsFor(root: string): string[] {
  return gitStatusArgs(root);
}
