// Regression coverage for the vcs.ts review (F1-F19): failure taxonomy,
// broken markers, jj/git fallbacks, porcelain v2 parsing, hermetic probes,
// side-effect-free status flags, async locate/inspect cache and diagnostics.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';

import {
  detectVcs, detectVcsAsync, describeVcs, formatVcs, locate, inspect,
  invalidateVcsCache, resetVcsDiagnostics, getVcsDiagnostics,
  sanitizedVcsEnv, readGitHead, classifyVcsFailure, parseGitStatusV2,
  parseJjTemplateOutput, parseJjStatusOutput, gitStatusArgsFor,
} from '../src/vcs.js';

const GIT = spawnSync('git', ['--version'], { encoding: 'utf8' }).status === 0;
const JJ_AVAILABLE = spawnSync('jj', ['--version'], { encoding: 'utf8' }).status === 0;
const tempDir = (prefix: string): string => mkdtempSync(join(tmpdir(), prefix));

function git(root: string, ...args: string[]): string {
  const res = spawnSync('git', ['-C', root, ...args], { encoding: 'utf8' });
  assert.equal(res.status, 0, `git ${args.join(' ')}: ${res.stderr}`);
  return res.stdout;
}

function initRepo(root: string, branch = 'main'): void {
  git(root, 'init', '-q', '-b', branch);
  git(root, 'config', 'user.email', 'test@example.com');
  git(root, 'config', 'user.name', 'Test');
  writeFileSync(join(root, 'seed.txt'), 'seed\n');
  git(root, 'add', '.');
  git(root, 'commit', '-q', '-m', 'init');
}

test('vcs F4: no repository and repository descriptions use the corrected grammar', () => {
  const dir = tempDir('thaum-vcs-grammar-');
  try {
    const none = detectVcs(dir);
    assert.equal(none.kind, 'none');
    assert.equal(none.head.t, 'unknown');
    assert.equal(none.work.t, 'unknown');
    assert.equal(describeVcs(none), 'No git or jj repository found here.');
    assert.equal(formatVcs(none), 'No git or jj repository found here.');
    mkdirSync(join(dir, '.git'));
    writeFileSync(join(dir, '.git', 'HEAD'), 'ref: refs/heads/main\n');
    const gitStatus = detectVcs(dir);
    assert.match(describeVcs(gitStatus), /^Git repository at \./);
    assert.equal(describeVcs(gitStatus).includes('Repository: '), false);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('vcs F1: failures are classified from stderr and keep the FS-derived head', () => {
  assert.equal(classifyVcsFailure('fatal: detected dubious ownership in repository at /x').reason, 'dubious-ownership');
  assert.equal(classifyVcsFailure('fatal: this operation must be run in a work tree').reason, 'not-a-worktree');
  assert.equal(classifyVcsFailure('fatal: bad object HEAD').reason, 'corrupt');
  assert.equal(classifyVcsFailure('something else failed').reason, 'exit');

  const dir = tempDir('thaum-vcs-classified-');
  try {
    mkdirSync(join(dir, '.git'));
    writeFileSync(join(dir, '.git', 'HEAD'), 'ref: refs/heads/main\n');
    const status = detectVcs(dir);
    assert.equal(status.kind, 'git');
    assert.equal(status.branch, 'main');
    assert.equal(status.head.t, 'branch');
    assert.equal(status.work.t, 'unknown');
    assert.equal(status.work.reason, 'corrupt');
    assert.match(status.summary, /branch main/);
    assert.equal(/not runnable/i.test(status.summary), false);
    assert.ok(status.stderrTail, 'stderr tail is retained for diagnosis');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('vcs F3: a broken marker stops the upward walk and never reports an ancestor repo', () => {
  const outer = tempDir('thaum-vcs-broken-');
  const child = join(outer, 'child');
  try {
    if (GIT) initRepo(outer);
    else { mkdirSync(join(outer, '.git')); writeFileSync(join(outer, '.git', 'HEAD'), 'ref: refs/heads/main\n'); }
    mkdirSync(child);
    writeFileSync(join(child, '.git'), 'gitdir: /definitely/not/a/real/gitdir\n');
    const status = detectVcs(child);
    assert.equal(status.kind, 'git');
    assert.equal(status.root, child);
    assert.equal(status.kind === 'git' ? status.root : null, child);
    assert.equal(status.work.t, 'unknown');
    assert.equal(status.work.reason, 'corrupt');
    assert.match(status.summary, /broken/);
    assert.match(status.summary, /dangling-gitdir|gitdir target/);
    assert.notEqual(status.root, outer);
  } finally {
    rmSync(outer, { recursive: true, force: true });
  }
});

test('vcs F5/F15/F16: Head is explicit and readGitHead distinguishes branch, detached and unknown', () => {
  const dir = tempDir('thaum-vcs-head-');
  try {
    mkdirSync(join(dir, '.git'));
    writeFileSync(join(dir, '.git', 'HEAD'), 'ref: refs/heads/main\n');
    assert.deepEqual(readGitHead(dir), { t: 'branch', name: 'main' });
    writeFileSync(join(dir, '.git', 'HEAD'), `${'a'.repeat(40)}\n`);
    assert.deepEqual(readGitHead(dir), { t: 'detached' });
    writeFileSync(join(dir, '.git', 'HEAD'), 'not a valid head\n');
    assert.deepEqual(readGitHead(dir), { t: 'unknown' });
    rmSync(join(dir, '.git', 'HEAD'));
    assert.deepEqual(readGitHead(dir), { t: 'unknown' });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('vcs F6/F7/F13/F17: pure parsers handle porcelain v2, NUL template bookmarks and jj status terminator', () => {
  const args = gitStatusArgsFor('/repo');
  for (const flag of ['--no-optional-locks', 'core.fsmonitor=false', 'status', '--porcelain=v2', '-z', '--branch', '--untracked-files=normal']) {
    assert.ok(args.includes(flag), `missing git flag ${flag}`);
  }
  const v2 = [
    '# branch.head main',
    '# branch.oid 123',
    '1 M. N... 100644 100644 100644 aaa bbb staged.txt',
    '1 .M N... 100644 100644 100644 aaa bbb unstaged.txt',
    '2 R. N... 100644 100644 100644 aaa bbb R100 new.txt',
    'old.txt',
    'u UU N... 100644 100644 100644 100644 aaa bbb conflict.txt',
    '? untracked.txt',
    '! ignored.txt',
  ].join('\0');
  const parsed = parseGitStatusV2(v2);
  assert.deepEqual(parsed.head, { t: 'branch', name: 'main' });
  assert.deepEqual(parsed.counts, { staged: 2, unstaged: 1, untracked: 1, conflicted: 1, renamed: 1 });
  assert.equal(parsed.entries, 5);

  const jj = parseJjTemplateOutput('abc123\0main\0weird name\0dirty\0 3\n', true);
  assert.equal(jj.changeId, 'abc123');
  assert.deepEqual(jj.bookmarks, ['main', 'weird name']);
  assert.equal(jj.work.t, 'dirty');
  assert.equal(jj.entries, 3);

  const modern = [
    'Working copy changes:',
    'M first.txt',
    'A second.txt',
    'Parent commit (@-): abcdef',
    'D not-counted.txt',
    'Working copy parent: replaced sentinel',
    'M after-terminator.txt',
  ].join('\n');
  assert.equal(parseJjStatusOutput(modern), 2);
  const older = ['Working copy changes:', 'M one.txt', 'Parent commit: old', 'M trailing.txt'].join('\n');
  assert.equal(parseJjStatusOutput(older), 1);
});

test('vcs F8: sanitized env removes GIT_DIR/JJ_REPOSITORY overrides and probes the correct repo', { skip: !GIT }, () => {
  const a = tempDir('thaum-vcs-env-a-');
  const b = tempDir('thaum-vcs-env-b-');
  const savedDir = process.env.GIT_DIR;
  const savedWork = process.env.GIT_WORK_TREE;
  try {
    initRepo(a, 'main');
    initRepo(b, 'other');
    const env = sanitizedVcsEnv({ PATH: 'x', GIT_DIR: join(b, '.git'), GIT_WORK_TREE: b, JJ_REPOSITORY: b, HOME: '/home/a' });
    assert.equal(env.GIT_DIR, undefined);
    assert.equal(env.GIT_WORK_TREE, undefined);
    assert.equal(env.JJ_REPOSITORY, undefined);
    assert.equal(env.PATH, 'x');
    assert.equal(env.HOME, '/home/a');
    process.env.GIT_DIR = join(b, '.git');
    process.env.GIT_WORK_TREE = b;
    const status = detectVcs(a);
    assert.equal(status.root, a);
    assert.equal(status.branch, 'main');
    assert.equal(status.kind === 'git' ? status.head.t : '', 'branch');
  } finally {
    if (savedDir === undefined) delete process.env.GIT_DIR; else process.env.GIT_DIR = savedDir;
    if (savedWork === undefined) delete process.env.GIT_WORK_TREE; else process.env.GIT_WORK_TREE = savedWork;
    rmSync(a, { recursive: true, force: true });
    rmSync(b, { recursive: true, force: true });
  }
});

test('vcs F10/F13/F17: real git probes count categories and leave the index untouched', { skip: !GIT }, () => {
  const dir = tempDir('thaum-vcs-real-');
  try {
    initRepo(dir);
    writeFileSync(join(dir, 'seed.txt'), 'seed\nchanged\n');
    writeFileSync(join(dir, 'staged.txt'), 'staged\n');
    git(dir, 'add', 'staged.txt');
    writeFileSync(join(dir, 'untracked.txt'), 'untracked\n');
    const index = join(dir, '.git', 'index');
    const before = statSync(index);
    invalidateVcsCache(dir);
    const status = detectVcs(dir);
    const after = statSync(index);
    assert.equal(status.kind, 'git');
    assert.equal(status.work.t, 'dirty');
    if (status.work.t === 'dirty') {
      assert.equal(status.work.staged, 1);
      assert.equal(status.work.unstaged, 1);
      assert.equal(status.work.untracked, 1);
      assert.equal(status.work.conflicted, 0);
      assert.equal(status.work.renamed, 0);
      assert.equal(status.work.entries, 3);
    }
    assert.equal(status.changed, 3);
    assert.equal(status.dirty, true);
    assert.equal(before.mtimeMs, after.mtimeMs);
    assert.equal(before.size, after.size);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('vcs F2: colocated jj fallback reports a labeled git view when jj is unavailable', { skip: !GIT || JJ_AVAILABLE }, () => {
  const dir = tempDir('thaum-vcs-colocated-');
  try {
    initRepo(dir);
    mkdirSync(join(dir, '.jj'));
    invalidateVcsCache(dir);
    const status = detectVcs(dir);
    assert.equal(status.kind, 'jj');
    assert.ok(status.fallbackGit, 'fallback git view is present');
    assert.equal(status.fallbackGit!.branch, 'main');
    assert.equal(status.fallbackGit!.work.t, 'clean');
    assert.match(status.summary, /git view: branch main · working tree clean/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('vcs F18: core.bare repositories report not-a-worktree instead of not runnable', () => {
  const dir = tempDir('thaum-vcs-bare-');
  try {
    mkdirSync(join(dir, '.git'));
    writeFileSync(join(dir, '.git', 'HEAD'), 'ref: refs/heads/main\n');
    writeFileSync(join(dir, '.git', 'config'), '[core]\n\tbare = true\n');
    const status = detectVcs(dir);
    assert.equal(status.kind, 'git');
    assert.equal(status.work.t, 'unknown');
    assert.equal(status.work.reason, 'not-a-worktree');
    assert.match(status.summary, /bare repository/);
    assert.match(status.summary, /branch main/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('vcs F11/F12/F14: async locate/inspect is FS-only for identity, cached, single-flight and diagnosed', { skip: !GIT }, async () => {
  const dir = tempDir('thaum-vcs-cache-');
  try {
    initRepo(dir);
    invalidateVcsCache(dir);
    resetVcsDiagnostics();
    const marker = await locate(join(dir));
    assert.equal(marker.t, 'found');
    assert.equal(getVcsDiagnostics().length, 0, 'locate never spawns');

    const idOnly = await inspect(marker, dir, { work: false });
    assert.equal(idOnly.kind, 'git');
    assert.equal(idOnly.branch, 'main');
    assert.equal(idOnly.work.t, 'unknown');
    assert.equal(idOnly.work.reason, 'not-requested');
    assert.equal(getVcsDiagnostics().filter((e) => e.cmd === 'git').length, 0, 'identity fast path spawns nothing');

    invalidateVcsCache(dir);
    resetVcsDiagnostics();
    const [a, b] = await Promise.all([inspect(marker, dir), inspect(marker, dir)]);
    assert.equal(a.kind, 'git');
    assert.equal(b.kind, 'git');
    assert.equal(a.work.t, 'clean');
    assert.equal(getVcsDiagnostics().filter((e) => e.cmd === 'git' && !e.cacheHit).length, 1, 'single-flight spawns git once');

    resetVcsDiagnostics();
    const cached = await inspect(marker, dir);
    assert.equal(cached.work.t, 'clean');
    assert.equal(getVcsDiagnostics().filter((e) => e.cmd === 'git' && !e.cacheHit).length, 0, 'second inspect is cached');
    assert.equal(getVcsDiagnostics().some((e) => e.cacheHit), true);

    invalidateVcsCache(dir);
    writeFileSync(join(dir, 'seed.txt'), 'seed\nchanged\n');
    const fresh = await detectVcsAsync(dir);
    assert.equal(fresh.work.t, 'dirty');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
