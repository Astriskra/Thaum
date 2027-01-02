// Detached server management: spawn the CLI as a detached child that survives
// terminal exit, and track it through a state file (pid/host/port) plus a log
// file. The child writes its own state file on startup via SYMBOLIC_PID_FILE.
import { spawn } from 'node:child_process';
import {
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readFileSync,
  readSync,
  renameSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { config } from './config.js';
import type { Opts } from './types.js';

const CLI = process.argv[1]
  ? resolve(process.argv[1])
  : fileURLToPath(new URL('./cli.js', import.meta.url));

const sleep = (ms: number): Promise<void> => new Promise((resolvePromise) => setTimeout(resolvePromise, ms));

export function daemonPaths(root: string, opts: Opts = {}): {
  root: string;
  dir: string;
  stateFile: string;
  logFile: string;
  lockFile: string;
} {
  const rootAbs = resolve(root || process.cwd());
  const dir = config.journalDir
    ? resolve(rootAbs, config.journalDir)
    : join(rootAbs, '.thaum');
  const stateFile = opts.pidFile
    ? resolve(rootAbs, opts.pidFile)
    : config.pidFile
      ? resolve(rootAbs, config.pidFile)
      : join(dir, 'serve.json');
  const logFile = opts.logFile
    ? resolve(rootAbs, opts.logFile)
    : config.logFile
      ? resolve(rootAbs, config.logFile)
      : join(dir, 'serve.log');
  return { root: rootAbs, dir, stateFile, logFile, lockFile: `${stateFile}.lock` };
}

export function readDaemonState(file: string): Record<string, any> | null {
  try {
    const state = JSON.parse(readFileSync(file, 'utf8'));
    return state && Number.isFinite(state.pid) && state.pid > 0 ? state : null;
  } catch {
    return null;
  }
}

export type DaemonClassification =
  | { kind: 'absent' }
  | { kind: 'corrupt'; raw: string }
  | { kind: 'stale'; state: Record<string, any> }
  | { kind: 'foreign'; state: Record<string, any> }
  | { kind: 'ready'; state: Record<string, any> };

/**
 * Single classification of the on-disk daemon state. A live process whose
 * identity cannot be positively proven is `foreign`, never stale: start/stop
 * must not delete or signal it.
 */
export function classifyDaemon(paths: { stateFile: string }): DaemonClassification {
  let raw: string;
  try {
    raw = readFileSync(paths.stateFile, 'utf8');
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === 'ENOENT') return { kind: 'absent' };
    return { kind: 'corrupt', raw: '' };
  }
  let parsed: any;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return { kind: 'corrupt', raw };
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)
    || !Number.isFinite(Number(parsed.pid)) || Number(parsed.pid) <= 0) {
    return { kind: 'corrupt', raw };
  }
  const state = parsed as Record<string, any>;
  if (!isRunning(Number(state.pid))) return { kind: 'stale', state };
  return daemonIdentityMatches(state) ? { kind: 'ready', state } : { kind: 'foreign', state };
}

export type DaemonLifecycle = 'stopped' | 'starting' | 'running' | 'stale' | 'foreign' | 'corrupt';

/** Explicit lifecycle view used by status/start/stop. */
export function daemonLifecycle(paths: { stateFile: string; lockFile: string }): {
  lifecycle: DaemonLifecycle;
  classification: DaemonClassification;
  locked: boolean;
} {
  const classification = classifyDaemon(paths);
  const locked = existsSync(paths.lockFile);
  if (locked) return { lifecycle: 'starting', classification, locked: true };
  switch (classification.kind) {
    case 'absent': return { lifecycle: 'stopped', classification, locked: false };
    case 'corrupt': return { lifecycle: 'corrupt', classification, locked: false };
    case 'stale': return { lifecycle: 'stale', classification, locked: false };
    case 'foreign': return { lifecycle: 'foreign', classification, locked: false };
    case 'ready': return { lifecycle: 'running', classification, locked: false };
  }
}

/**
 * Positive process identity verification before signalling or reusing a PID.
 * A token-less or CLI-less state is unproven (`false`), never trusted. On Linux
 * the daemon's unique token must be present in /proc/<pid>/environ; on other
 * platforms the recorded CLI path must match as well as carrying the token.
 */
export function daemonIdentityMatches(state: Record<string, any> | null): boolean {
  if (!state || !Number.isFinite(Number(state.pid)) || Number(state.pid) <= 0) return false;
  const pid = Number(state.pid);
  if (!isRunning(pid)) return false;
  const token = typeof state.token === 'string' && state.token ? state.token : '';
  if (!token) return false;
  if (process.platform === 'linux') {
    try {
      const env = readFileSync(`/proc/${pid}/environ`, 'utf8');
      return env.split('\0').includes(`SYMBOLIC_DAEMON_TOKEN=${token}`);
    } catch {
      return false;
    }
  }
  // Without readable process environments, require both the token and the CLI
  // recorded by this invocation; never accept a token-less state or a fallback.
  return typeof state.cli === 'string' && state.cli === CLI;
}

let daemonTokenSeq = 0;
function newDaemonToken(): string {
  daemonTokenSeq += 1;
  return `daemon-${process.pid}-${Date.now().toString(36)}-${daemonTokenSeq.toString(36)}`;
}

type LockAcquireResult = { ok: true; token: string } | { ok: false; reason: string };
const LOCK_STALE_MS = 60_000;

function createLockFile(lockFile: string, token: string): boolean {
  try {
    const fd = openSync(lockFile, 'wx', 0o600);
    try {
      writeFileSync(fd, `${JSON.stringify({ pid: process.pid, token, at: new Date().toISOString() })}\n`);
    } finally {
      closeSync(fd);
    }
    return true;
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === 'EEXIST') return false;
    throw err;
  }
}

function acquireDaemonLock(paths: { stateFile: string; lockFile: string }): LockAcquireResult {
  mkdirSync(dirname(paths.lockFile), { recursive: true });
  const token = newDaemonToken();
  try {
    if (createLockFile(paths.lockFile, token)) return { ok: true, token };
  } catch (err) {
    return { ok: false, reason: `could not create lock ${paths.lockFile}: ${(err as Error).message}` };
  }
  let heldRaw = '';
  try {
    heldRaw = readFileSync(paths.lockFile, 'utf8');
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === 'ENOENT') {
      try {
        if (createLockFile(paths.lockFile, token)) return { ok: true, token };
      } catch (createErr) {
        return { ok: false, reason: `could not create lock ${paths.lockFile}: ${(createErr as Error).message}` };
      }
    }
    return { ok: false, reason: `lock ${paths.lockFile} is unreadable: ${(err as Error).message}` };
  }
  let held: any = null;
  let parseOk = false;
  try {
    held = JSON.parse(heldRaw);
    parseOk = !!held && typeof held === 'object' && !Array.isArray(held);
  } catch {
    parseOk = false;
  }
  let holderLive = false;
  if (parseOk && Number.isFinite(Number(held?.pid)) && Number(held.pid) > 0) {
    holderLive = isRunning(Number(held.pid));
    if (holderLive) {
      return { ok: false, reason: `another daemon start is already in progress (lock ${paths.lockFile}, pid ${held.pid})` };
    }
  } else {
    // Crash between exclusive create and write, or a torn lock: mtime is the
    // only evidence available. Reclaim old locks, but never steal a fresh one.
    let ageMs = 0;
    try {
      ageMs = Math.max(0, Date.now() - statSync(paths.lockFile).mtimeMs);
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') {
        try {
          if (createLockFile(paths.lockFile, token)) return { ok: true, token };
        } catch (createErr) {
          return { ok: false, reason: `could not create lock ${paths.lockFile}: ${(createErr as Error).message}` };
        }
      }
      return { ok: false, reason: `lock ${paths.lockFile} is unreadable: ${(err as Error).message}` };
    }
    if (ageMs <= LOCK_STALE_MS) {
      return {
        ok: false,
        reason: `lock ${paths.lockFile} is unreadable and is only ${Math.round(ageMs / 1000)}s old (reclaim threshold ${LOCK_STALE_MS / 1000}s); remove it only if no daemon is starting`,
      };
    }
  }
  // Holder is dead or the unparseable lock is stale: reclaim once with an
  // exclusive create; a race simply returns a clear busy result.
  try { unlinkSync(paths.lockFile); } catch { /* raced with another starter */ }
  try {
    if (createLockFile(paths.lockFile, token)) return { ok: true, token };
  } catch (err) {
    return { ok: false, reason: `could not reclaim lock ${paths.lockFile}: ${(err as Error).message}` };
  }
  return { ok: false, reason: `another daemon start is already in progress (lock ${paths.lockFile})` };
}

function releaseDaemonLock(paths: { lockFile: string }, token: string): void {
  try {
    const held = JSON.parse(readFileSync(paths.lockFile, 'utf8'));
    if (held?.token === token) unlinkSync(paths.lockFile);
  } catch { /* already released */ }
}

export function isRunning(pid: number): boolean {
  if (!Number.isFinite(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return (err as NodeJS.ErrnoException).code === 'EPERM';
  }
}

function writeStateAtomic(file: string, state: unknown): void {
  mkdirSync(dirname(file), { recursive: true });
  const tmp = `${file}.${process.pid}.tmp`;
  writeFileSync(tmp, `${JSON.stringify(state, null, 2)}\n`);
  renameSync(tmp, file);
}

export function recordRunning(meta: Record<string, any> = {}) {
  const file = process.env.SYMBOLIC_PID_FILE;
  if (!file) return;
  try {
    writeStateAtomic(file, {
      pid: process.pid,
      host: meta.host,
      port: meta.port,
      root: meta.root,
      cli: CLI,
      token: process.env.SYMBOLIC_DAEMON_TOKEN || '',
      startedAt: new Date().toISOString(),
    });
  } catch (err) {
    console.error(`[symbolic] oops: I couldn't write the daemon pid file (${(err as Error).message}). The server is still running; check the .thaum folder permissions if you use daemon mode.`);
  }
}

export function clearRunningState() {
  const file = process.env.SYMBOLIC_PID_FILE;
  if (!file) return;
  const state = readDaemonState(file);
  if (state && state.pid === process.pid) {
    try {
      unlinkSync(file);
    } catch {
      /* already gone */
    }
  }
}

/**
 * The last 2 KB of the log, read by seeking rather than loading the file.
 *
 * The daemon's log grows for the life of the process, and this runs on the
 * readiness path; reading megabytes to show 2000 characters is pure waste.
 */
function tail(file: string): string {
  const want = 2048;
  let fd: number | null = null;
  try {
    const size = statSync(file).size;
    const start = Math.max(0, size - want);
    const length = size - start;
    if (length <= 0) return '';
    const buf = Buffer.alloc(length);
    fd = openSync(file, 'r');
    readSync(fd, buf, 0, length, start);
    return buf.toString('utf8').slice(-2000);
  } catch {
    return '';
  } finally {
    if (fd != null) { try { closeSync(fd); } catch { /* already closed */ } }
  }
}

function waitReady(
  child: import('node:child_process').ChildProcess,
  paths: { stateFile: string; logFile: string },
): Promise<Record<string, any>> {
  return new Promise((resolvePromise, reject) => {
    let settled = false;
    const cleanup = () => {
      clearTimeout(timer);
      clearInterval(poll);
      child.off('exit', onExit);
      child.off('error', onError);
    };
    const fail = (err: Error) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    };
    const done = (state: Record<string, any>) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolvePromise(state);
    };
    const timer = setTimeout(
      () => fail(new Error(
        `server did not become ready within 10s; see ${paths.logFile}\n${tail(paths.logFile)}`,
      )),
      10000,
    );
    const poll = setInterval(() => {
      const state = readDaemonState(paths.stateFile);
      if (state && state.pid === child.pid) done(state);
    }, 100);
    const onExit = (code: number | null, signal: NodeJS.Signals | null) => fail(new Error(
      `server exited before ready (code ${code ?? 'null'}, signal ${signal ?? 'none'}); see ${paths.logFile}\n${tail(paths.logFile)}`,
    ));
    const onError = (err: Error) => fail(err);
    child.once('exit', onExit);
    child.once('error', onError);
  });
}

export async function startDaemon(opts: Opts = {}) {
  const paths = daemonPaths(opts.root ?? process.cwd(), opts);
  const lock = acquireDaemonLock(paths);
  if (!lock.ok) {
    const existingRace = classifyDaemon(paths);
    if (existingRace.kind === 'ready') {
      return { already: true, state: existingRace.state, paths };
    }
    throw new Error(`another daemon start is already in progress: ${lock.reason}`);
  }
  const lockToken = lock.token;
  try {
    const existing = classifyDaemon(paths);
    if (existing.kind === 'ready') {
      return { already: true, state: existing.state, paths };
    }
    if (existing.kind === 'foreign') {
      throw new Error(
        `a server is already running on this root (pid ${existing.state.pid}) but was not started by this CLI; `
        + `use its own CLI or stop pid ${existing.state.pid} manually`,
      );
    }
    if (existing.kind === 'stale' || existing.kind === 'corrupt') {
      try {
        unlinkSync(paths.stateFile);
      } catch {
        /* stale/corrupt file already gone */
      }
    }
    mkdirSync(dirname(paths.logFile), { recursive: true });
    const logFd = openSync(paths.logFile, 'a');
    let child;
    try {
      child = spawn(process.execPath, [
        CLI,
        'serve',
        '--root',
        paths.root,
        '--host',
        String(opts.host ?? config.host),
        '--port',
        String(opts.port ?? config.port),
      ], {
        cwd: paths.root,
        env: {
          ...process.env,
          ...(config.configFile ? { SYMBOLIC_CONFIG: config.configFile } : {}),
          SYMBOLIC_DAEMON_CHILD: '1',
          SYMBOLIC_DAEMON_TOKEN: lockToken,
          SYMBOLIC_PID_FILE: paths.stateFile,
          SYMBOLIC_LOG_FILE: paths.logFile,
        },
        detached: true,
        stdio: ['ignore', logFd, logFd],
        windowsHide: true,
      });
    } catch (err) {
      closeSync(logFd);
      throw err;
    }
    closeSync(logFd);
    if (!child.pid) {
      child.once('error', () => {});
      try {
        child.kill('SIGTERM');
      } catch {
        /* no process */
      }
      throw new Error('could not spawn the server process');
    }
    try {
      const state = await waitReady(child, paths);
      child.unref();
      return { already: false, state, paths };
    } catch (err) {
      try {
        child.kill('SIGTERM');
      } catch {
        /* no process */
      }
      try {
        child.unref();
      } catch {
        /* no handle */
      }
      throw err;
    }
  } finally {
    releaseDaemonLock(paths, lockToken);
  }
}

function kill(pid: number, signal?: NodeJS.Signals): boolean {
  try {
    process.kill(pid, signal);
    return true;
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === 'ESRCH') return false;
    throw err;
  }
}

export async function stopDaemon(opts: Opts = {}) {
  const paths = daemonPaths(opts.root ?? process.cwd(), opts);
  const cls = classifyDaemon(paths);
  if (cls.kind === 'absent') return { found: false, stopped: false, paths };
  if (cls.kind === 'corrupt') {
    try { unlinkSync(paths.stateFile); } catch { /* stale file already gone */ }
    return { found: true, stopped: false, stale: true, status: 'corrupt', paths };
  }
  if (cls.kind === 'stale') {
    try { unlinkSync(paths.stateFile); } catch { /* stale file already gone */ }
    return { found: true, stopped: false, stale: true, status: 'stale', state: cls.state, paths };
  }
  if (cls.kind === 'foreign') {
    return {
      found: true,
      stopped: false,
      stale: false,
      foreign: true,
      status: 'foreign',
      state: cls.state,
      paths,
      reason: `pid ${cls.state.pid} is alive but its daemon identity is unproven; refusing to signal it or delete ${paths.stateFile}`,
    };
  }
  const state = cls.state;
  try {
    if (!kill(state.pid, 'SIGTERM')) {
      // It exited between classification and signal; only remove our state file.
      try { unlinkSync(paths.stateFile); } catch { /* already gone */ }
      return { found: true, stopped: true, forced: false, stale: false, status: 'ready', state, paths };
    }
  } catch (err) {
    return {
      found: true, stopped: false, stale: false, status: 'ready', state, paths,
      error: `could not signal pid ${state.pid}: ${(err as Error).message}`,
    };
  }
  const deadline = Date.now() + 5000;
  while (Date.now() < deadline && isRunning(state.pid)) {
    await sleep(100);
  }
  let forced = false;
  if (isRunning(state.pid)) {
    forced = true;
    try {
      kill(state.pid, 'SIGKILL');
    } catch (err) {
      return {
        found: true, stopped: false, forced: true, stale: false, status: 'ready', state, paths,
        error: `could not force-stop pid ${state.pid}: ${(err as Error).message}`,
      };
    }
    await sleep(200);
  }
  const stopped = !isRunning(state.pid);
  if (stopped) {
    try {
      unlinkSync(paths.stateFile);
    } catch {
      /* already gone */
    }
  }
  return { found: true, stopped, forced, stale: false, status: 'ready', state, paths };
}

export function daemonStatus(opts: Opts = {}) {
  const paths = daemonPaths(opts.root ?? process.cwd(), opts);
  const cls = classifyDaemon(paths);
  if (cls.kind === 'absent') return null;
  if (cls.kind === 'corrupt') {
    return { state: null, running: false, status: 'corrupt', raw: cls.raw, paths };
  }
  return {
    state: cls.state,
    running: cls.kind === 'ready',
    status: cls.kind,
    paths,
  };
}
