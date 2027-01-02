// Regression coverage for the core audit findings: journal integrity, proof
// witnesses, model correctness, and exact bounds/fail-closed behavior.

import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import {
  mkdtempSync, mkdirSync, writeFileSync, readFileSync, appendFileSync,
  existsSync, unlinkSync, symlinkSync, rmSync, lstatSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

import { applyOpsToDisk, replayJournal, recoverLast, journalDir, journalEntries, classifyApplyFailure } from '../src/apply.js';
import { appendJournal } from '../src/journal.js';
import { applicable, invertOp, compose } from '../src/calculus.js';
import { ClassicalConditioning } from '../src/behavior.js';
import {
  focused, vacuous, decide, vacuity, belief, keyOf, idsOf, universal,
  type Mass,
} from '../src/belief.js';
import {
  infer, cptFactor, ELIMINATION_BUDGET, type BayesModel,
} from '../src/bayes.js';
import { activeQuestions, calibrationReport } from '../src/calibration.js';
import { pathContainmentVerdict, nfaAccepts, globToNfa } from '../src/automata.js';
import { rat } from '../src/posterior.js';
import type { Hunk, Op } from '../src/types.js';

const tempDir = (): string => mkdtempSync(join(tmpdir(), 'thaum-audit-'));
const frac = (p: { num: bigint; den: bigint }): string => `${p.num}/${p.den}`;
const sha1 = (text: string | Buffer): string => createHash('sha1').update(text).digest('hex');

const hunkOf = (oldText: string, newText: string): Hunk => ({
  header: null,
  startOld: null,
  startNew: null,
  changes: [
    ...(oldText ? [{ type: 'del' as const, text: oldText }] : []),
    { type: 'add' as const, text: newText },
  ],
});

const updateOp = (path: string, oldText: string, newText: string): Op => ({
  kind: 'update',
  path,
  hunks: [hunkOf(oldText, newText)],
});

test('audit S0: CRLF add content replays and read errors fail closed', () => {
  const dir = tempDir();
  try {
    const applied = applyOpsToDisk([{ kind: 'add', path: 'a.txt', content: 'x\r\ny' }], { root: dir });
    assert.equal(applied.errors.length, 0);
    assert.equal(readFileSync(join(dir, 'a.txt'), 'utf8'), 'x\ny');
    const replay = replayJournal(dir);
    assert.equal(replay.ok, true, replay.reason);
    assert.equal(replay.errors.length, 0);

    appendFileSync(join(journalDir(dir), 'journal.jsonl'), '{"txn": broken\n');
    const corrupt = replayJournal(dir);
    assert.equal(corrupt.ok, false);
    assert.ok(corrupt.errors.length > 0);
    assert.match(corrupt.reason || '', /unreadable/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('audit S0: journal rows carry schema v2 metadata', () => {
  const dir = tempDir();
  try {
    const applied = applyOpsToDisk([{ kind: 'add', path: 'a.txt', content: 'x\r\ny' }], { root: dir });
    assert.equal(applied.errors.length, 0);
    const rows = journalEntries(dir);
    assert.equal(rows.length, 1);
    const row = rows[0]!;
    assert.equal(row.schema, 2);
    assert.equal(row.beforeKind, 'absent');
    assert.equal(row.afterKind, 'file');
    assert.equal(row.contentEncoding, 'utf8');
    assert.equal(row.eol, '\n');
    assert.equal(row.bom, false);
    assert.equal(row.inputHash, 'absent');
    assert.equal(replayJournal(dir).ok, true);

    appendJournal(dir, {
      txn: 'legacy-symlink', at: new Date().toISOString(), op: 'symlink', path: 'link',
      after: sha1('symlink:target'), outputHash: sha1('symlink:target'), symlink: 'target',
    }, '');
    const legacy = recoverLast(dir, { txn: 'legacy-symlink' });
    assert.ok(legacy.errors.some((e) => /legacy v1 symlink row/.test(e)), JSON.stringify(legacy.errors));
    assert.ok(legacy.failures?.some((f) => f.code === 'legacy-journal'), JSON.stringify(legacy.failures));
    assert.equal(existsSync(join(dir, 'link')), false);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('audit schema/type: apply reports structured failure codes alongside rendered errors', () => {
  const dir = tempDir();
  try {
    const ambiguous = classifyApplyFailure('oldString matches 2 regions in dup.txt; mark the patch replaceAll to change all of them');
    assert.deepEqual([ambiguous.code, ambiguous.path], ['ambiguous', 'dup.txt']);

    writeFileSync(join(dir, 'dup.txt'), 'a\na\n');
    const stale = applyOpsToDisk([updateOp('dup.txt', 'missing', 'b')], { root: dir });
    assert.deepEqual(stale.failures?.map((f) => [f.code, f.path]), [['stale', 'dup.txt']]);

    writeFileSync(join(dir, 'bin.dat'), Buffer.from([0, 1, 2]));
    const binary = applyOpsToDisk([{ kind: 'write', path: 'bin.dat', content: 'text' }], { root: dir });
    assert.ok(binary.failures?.some((f) => f.code === 'binary' && f.path === 'bin.dat'), JSON.stringify(binary.failures));

    const outside = applyOpsToDisk([{ kind: 'add', path: '../escape.txt', content: 'x' }], { root: dir });
    assert.ok(outside.failures?.some((f) => f.code === 'outside-root'), JSON.stringify(outside.failures));

    const noHunks = applyOpsToDisk([{ kind: 'update', path: 'dup.txt', hunks: [] }], { root: dir });
    assert.ok(noHunks.failures?.some((f) => f.code === 'no-hunks' && f.path === 'dup.txt'), JSON.stringify(noHunks.failures));

    const nul = applyOpsToDisk([{ kind: 'add', path: 'nul.txt', content: 'a\0b' }], { root: dir });
    assert.ok(nul.failures?.some((f) => f.code === 'nul-content' && f.path === 'nul.txt'), JSON.stringify(nul.failures));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('audit S0: forced symlink move journals and restores destination pre-image under schema v2', { skip: process.platform === 'win32' }, () => {
  const dir = tempDir();
  try {
    writeFileSync(join(dir, 'target.txt'), 'TARGET\n');
    writeFileSync(join(dir, 'b.txt'), 'IMPORTANT\n');
    symlinkSync('target.txt', join(dir, 'a.txt'));
    const result = applyOpsToDisk([{ kind: 'move', from: 'a.txt', to: 'b.txt' }], { root: dir, force: true });
    assert.equal(result.errors.length, 0, JSON.stringify(result.errors));
    assert.equal(lstatSync(join(dir, 'b.txt')).isSymbolicLink(), true);
    assert.equal(existsSync(join(dir, 'a.txt')), false);
    const destRow = journalEntries(dir).find((r) => r.path === 'b.txt')!;
    assert.equal(destRow.schema, 2);
    assert.equal(destRow.beforeKind, 'file');
    assert.equal(destRow.afterKind, 'symlink');
    assert.equal(destRow.contentEncoding, 'utf8');
    assert.equal(destRow.inputHash, destRow.backup);
    assert.equal(replayJournal(dir).ok, true, replayJournal(dir).reason);

    const recovered = recoverLast(dir);
    assert.equal(recovered.errors.length, 0, JSON.stringify(recovered.errors));
    assert.equal(readFileSync(join(dir, 'b.txt'), 'utf8'), 'IMPORTANT\n');
    assert.equal(lstatSync(join(dir, 'a.txt')).isSymbolicLink(), true);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('audit S0: recoverLast takes the apply lock and fails closed while held', () => {
  const dir = tempDir();
  try {
    const applied = applyOpsToDisk([{ kind: 'add', path: 'a.txt', content: 'x\n' }], { root: dir });
    assert.equal(applied.errors.length, 0);
    mkdirSync(journalDir(dir), { recursive: true });
    const lock = join(journalDir(dir), 'lock');
    writeFileSync(lock, String(process.pid));
    const blocked = recoverLast(dir);
    assert.ok(blocked.errors.some((e) => /another apply is running/.test(e)), JSON.stringify(blocked.errors));
    assert.equal(existsSync(join(dir, 'a.txt')), true);
    unlinkSync(lock);
    const recovered = recoverLast(dir);
    assert.equal(recovered.errors.length, 0);
    assert.equal(existsSync(join(dir, 'a.txt')), false);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('audit S1: applicable, compose and invert use current content witnesses', () => {
  const multi: Op = {
    kind: 'update', path: 'a.txt',
    hunks: [hunkOf('first', 'second'), hunkOf('second', 'third')],
  };
  assert.equal(applicable(multi, { files: { 'a.txt': 'first\n' } }).status, 'proven');

  const aToB = updateOp('f.txt', 'A', 'B');
  const bToC = updateOp('f.txt', 'B', 'C');
  assert.equal(compose(aToB, bToC, { files: { 'f.txt': 'A B' } }).status, 'unknown');

  const update = updateOp('a.js', 'old', 'new');
  assert.equal(invertOp(update).claim.status, 'unknown');
  assert.equal(invertOp(update, { files: { 'a.js': 'old\n' } }).claim.status, 'proven');
  assert.equal(invertOp(update, { files: { 'a.js': 'old old\n' } }).claim.status, 'unknown');
});

test('audit S1: failed update hunk reports no edit result and leaves the file untouched', () => {
  const dir = tempDir();
  try {
    writeFileSync(join(dir, 'a.txt'), 'old\n');
    const op: Op = {
      kind: 'update', path: 'a.txt',
      hunks: [hunkOf('old', 'new'), hunkOf('missing', 'X')],
    };
    const result = applyOpsToDisk([op], { root: dir });
    assert.ok(result.errors.length > 0);
    assert.equal(result.results.some((r) => r.action === 'edit'), false);
    assert.equal(readFileSync(join(dir, 'a.txt'), 'utf8'), 'old\n');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('audit S1: expectHashes accepts a path under a symlinked in-root directory', { skip: process.platform === 'win32' }, () => {
  const dir = tempDir();
  try {
    mkdirSync(join(dir, 'real'));
    writeFileSync(join(dir, 'real', 'b.txt'), 'old\n');
    symlinkSync('real', join(dir, 'a'));
    const result = applyOpsToDisk([updateOp('a/b.txt', 'old', 'new')], {
      root: dir,
      expectHashes: { 'a/b.txt': sha1('old\n') },
    });
    assert.equal(result.errors.length, 0, JSON.stringify(result.errors));
    assert.equal(readFileSync(join(dir, 'real', 'b.txt'), 'utf8'), 'new\n');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('audit S2: activeQuestions tolerates disjoint answer sets and path checks allow ..hidden', () => {
  const result = activeQuestions({ a: '1/2', b: '1/2' }, [
    { id: 'q', likelihood: { a: { yes: '1' }, b: { no: '1' } } },
  ]);
  assert.equal(result.ok, true);
  assert.equal(result.questions.length, 1);
  assert.equal(result.questions[0]!.valid, true);

  const root = resolve('root');
  assert.equal(pathContainmentVerdict('..hidden', root).verdict, 'inside');
  assert.equal(pathContainmentVerdict('../outside', root).verdict, 'outside');
  assert.equal(pathContainmentVerdict('a.txt', resolve('root*')).verdict, 'inside');
});

test('audit S2: Rescorla-Wagner uses raw sum for error and supports zero trials', () => {
  const model = new ClassicalConditioning();
  model.condition(['A', 'B'], 'US', { alpha: '1/1', beta: '1/1', lambda: '1/1' }, 1);
  assert.equal(frac(model.get('A', 'US')!.strength), '1/1');
  assert.equal(frac(model.get('B', 'US')!.strength), '1/1');
  model.condition(['A', 'B'], 'US', { alpha: '1/1', beta: '1/1', lambda: '1/1' }, 1);
  assert.equal(frac(model.get('A', 'US')!.strength), '0/1');
  assert.equal(frac(model.get('B', 'US')!.strength), '0/1');

  const before = model.condition(['tone'], 'food', {}, 0);
  assert.equal(before.delta.num, 0n);
  assert.equal(model.get('tone', 'food'), undefined);
  assert.throws(() => model.condition(['tone'], 'food', {}, -1), /non-negative/);
});

test('audit S2/S3: topology/parameters fail closed and disclose assumptions', () => {
  const dir = tempDir();
  try {
    writeFileSync(join(dir, 'a.txt'), 'old\n');
    const zero = applyOpsToDisk([{ kind: 'update', path: 'a.txt', hunks: [] }], { root: dir });
    assert.ok(zero.errors.some((e) => /has no hunks/.test(e)));
    const nul = applyOpsToDisk([{ kind: 'add', path: 'nul.txt', content: 'a\0b' }], { root: dir });
    assert.ok(nul.errors.some((e) => /NUL/.test(e)));
    assert.equal(existsSync(join(dir, 'nul.txt')), false);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }

  const model: BayesModel = {
    variables: [
      { name: 'R', values: ['yes', 'no'] },
      { name: 'Q', values: ['x', 'y'] },
    ],
    factors: [cptFactor('R', ['yes', 'no'], [], {}, () => ({ yes: '1/2', no: '1/2' }))],
  };
  const uniform = infer(model, 'Q');
  assert.equal(uniform.ok, true);
  assert.ok(uniform.explanation?.some((line) => /appears in no factor/.test(line)));
  const refused = infer(model, 'R', {}, { budget: 1n });
  assert.equal(refused.ok, false);
  assert.match(refused.reason || '', /budget 1/);
  assert.ok(ELIMINATION_BUDGET <= (1n << 16n));
  assert.throws(() => cptFactor('S', ['yes', 'no'], ['P'], {}, () => ({ yes: '1/2', no: '1/2' })), /has no domain/);

  const report = calibrationReport([{ p: '1/2', outcome: 1 }], 2);
  assert.ok(report.bins.some((bin) => bin.count === 0 && bin.expected === undefined && bin.observed === undefined));
});

test('audit S2: belief refuses unproven tops, separates conflicts and avoids theta/key collisions', () => {
  const vac = decide(vacuous(), { minBelief: rat(1n, 2n), maxConflict: rat(1n, 4n) });
  assert.equal(vac.claim.status, 'unknown');
  assert.equal(vac.top, null);
  assert.equal(vac.candidate, null);

  const low = decide(focused(['p1'], rat(1n, 4n)), { minBelief: rat(1n, 2n), maxConflict: rat(1n, 4n) });
  assert.equal(low.claim.status, 'unknown');
  assert.equal(low.top, null);
  assert.equal(low.candidate, 'p1');

  const star = focused(['*']);
  assert.equal(universal(keyOf(['*'])), false);
  assert.equal(vacuity(star).num, 0n);
  assert.equal(frac(belief(star, '*')), '1/1');
  const weird = 'a\u0001b';
  assert.deepEqual(idsOf(keyOf([weird])), [weird]);

  const conflicted: Mass = { m: new Map([[keyOf(['p1']), rat(1n, 1n)]]), conflict: rat(1n, 1n), lastConflict: rat(0n, 1n) };
  const accepted = decide(conflicted, { minBelief: rat(1n, 2n), maxConflict: rat(1n, 2n) });
  assert.equal(accepted.claim.status, 'proven', 'cumulative conflict is diagnostic; lastConflict=0 passes the gate');
  assert.equal(accepted.top, 'p1');
  assert.equal(frac(accepted.conflict), '1/1');
  assert.equal(frac(accepted.lastConflict!), '0/1');

  const recentConflict: Mass = { m: new Map([[keyOf(['p1']), rat(1n, 1n)]]), conflict: rat(1n, 1n), lastConflict: rat(1n, 2n) };
  const refused = decide(recentConflict, { minBelief: rat(1n, 2n), maxConflict: rat(1n, 4n) });
  assert.equal(refused.claim.status, 'unknown');
  assert.equal(refused.top, null);
  assert.equal(frac(refused.lastConflict!), '1/2');
});

test('audit S4: long NFA paths use active-width budget, not per-character exhaustion', () => {
  assert.equal(nfaAccepts(globToNfa('root/**'), `root/${'a'.repeat(5000)}`), true);
});
