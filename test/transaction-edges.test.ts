// Regression tests for the transactional edge defects in apply/journal/replay.

import test from 'node:test';
import assert from 'node:assert/strict';
import {
  mkdtempSync, writeFileSync, readFileSync, chmodSync, statSync,
  symlinkSync, lstatSync, readlinkSync, existsSync, appendFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import {
  applyOpsToDisk, replayJournal, recoverLast, preImages, containedPath, journalEntries, journalDir,
} from '../src/apply.js';
import type { Op } from '../src/types.js';

const temp = () => mkdtempSync(join(tmpdir(), 'thaum-txn-'));
const replace = (path: string, from: string, to: string, extra: Partial<Op> = {}): Op => ({
  kind: 'update', path,
  hunks: [{ header: null, startOld: 1, startNew: 1, changes: [
    { type: 'del', text: from }, { type: 'add', text: to },
  ] }],
  ...extra,
} as Op);

test('mode-only update is staged, journaled, replayed and recoverable', { skip: process.platform === 'win32' }, () => {
  const root = temp();
  const file = join(root, 'run.sh');
  writeFileSync(file, '#!/bin/sh\necho hi\n');
  chmodSync(file, 0o644);
  const apply = applyOpsToDisk([{
    kind: 'update', path: 'run.sh', hunks: [], modeChange: { old: '100644', new: '100755' },
  }] as Op[], { root });
  assert.deepEqual(apply.errors, []);
  assert.equal(apply.applied, 1);
  assert.equal(statSync(file).mode & 0o777, 0o755);
  const row = journalEntries(root)[0]!;
  assert.equal(row.modeChanged, true);
  assert.equal(row.mode, 0o755);
  assert.equal(replayJournal(root).ok, true);

  // A later mode change is drift for recovery unless forced.
  chmodSync(file, 0o644);
  const drift = recoverLast(root);
  assert.equal(drift.restored, 0);
  assert.ok(drift.drift.length >= 1);
  const restored = recoverLast(root, { force: true });
  assert.equal(restored.restored, 1);
  assert.equal(readFileSync(file, 'utf8'), '#!/bin/sh\necho hi\n');
  assert.equal(statSync(file).mode & 0o777, 0o644);
});

test('non-UTF-8 text is refused instead of writing replacement characters', () => {
  const root = temp();
  const file = join(root, 'latin.txt');
  const original = Buffer.from([0x63, 0x61, 0x66, 0xe9, 0x0a]);
  writeFileSync(file, original);
  const result = applyOpsToDisk([{ kind: 'write', path: 'latin.txt', content: 'x\n' }], { root });
  assert.equal(result.applied, 0);
  assert.match(result.errors.join('\n'), /UTF-8/);
  assert.deepEqual(readFileSync(file), original);
});

test('replay verifies a move transaction instead of failing both rows', () => {
  const root = temp();
  writeFileSync(join(root, 'a.js'), 'a\n');
  const applied = applyOpsToDisk([{ kind: 'move', from: 'a.js', to: 'b.js' }], { root });
  assert.deepEqual(applied.errors, []);
  const report = replayJournal(root);
  assert.equal(report.ok, true);
  assert.equal(report.checked, 2);
  assert.equal(report.skipped, 0);
  assert.ok(report.rows.every((r) => r.ok));
  assert.equal(existsSync(join(root, 'a.js')), false);
  assert.equal(readFileSync(join(root, 'b.js'), 'utf8'), 'a\n');
});

test('a backup whose bytes no longer match its content address is rejected', () => {
  const root = temp();
  writeFileSync(join(root, 'x.js'), 'one\n');
  applyOpsToDisk([replace('x.js', 'one', 'two')], { root });
  const backups = join(journalDir(root), 'backups');
  const name = journalEntries(root)[0]!.backup as string;
  writeFileSync(join(backups, name), 'tampered\n');
  assert.equal(preImages(root).has('x.js'), false, 'tampered backup is not a merge base');
  const replay = replayJournal(root);
  assert.equal(replay.rows[0]!.ok, false);
  assert.match(replay.rows[0]!.note!, /content address/);
  // recovery also refuses to restore a tampered backup
  writeFileSync(join(root, 'x.js'), 'two\n');
  const recovered = recoverLast(root, { force: true });
  assert.equal(recovered.restored, 0);
  assert.match(recovered.errors.join('\n'), /content address/);
});

test('..foo is a normal file name and containment rejects NUL/escape paths', () => {
  const root = temp();
  writeFileSync(join(root, '..foo'), 'a\n');
  assert.ok(containedPath(root, '..foo'));
  assert.equal(containedPath(root, '../outside'), null);
  assert.equal(containedPath(root, 'x\0y'), null);
  const applied = applyOpsToDisk([replace('..foo', 'a', 'b')], { root });
  assert.deepEqual(applied.errors, []);
  assert.equal(readFileSync(join(root, '..foo'), 'utf8'), 'b\n');
});

test('move onto itself is refused and never deletes the file', () => {
  const root = temp();
  writeFileSync(join(root, 'a.js'), 'a\n');
  const result = applyOpsToDisk([{ kind: 'move', from: 'a.js', to: 'a.js' }], { root, force: true });
  assert.equal(result.applied, 0);
  assert.match(result.errors.join('\n'), /onto itself/);
  assert.equal(readFileSync(join(root, 'a.js'), 'utf8'), 'a\n');
});

test('symlink delete/move act on the link, and dangling links refuse writes', (t) => {
  if (process.platform === 'win32') { t.skip('symlinks require privileges on Windows'); return; }
  const root = temp();
  const target = join(root, 'real.js');
  writeFileSync(target, 'real\n');
  symlinkSync('real.js', join(root, 'link.js'));
  const del = applyOpsToDisk([{ kind: 'delete', path: 'link.js' }], { root });
  assert.deepEqual(del.errors, []);
  assert.equal(existsSync(join(root, 'link.js')), false);
  assert.equal(readFileSync(target, 'utf8'), 'real\n', 'target survives link delete');

  symlinkSync('real.js', join(root, 'link2.js'));
  const moved = applyOpsToDisk([{ kind: 'move', from: 'link2.js', to: 'link3.js' }], { root });
  assert.deepEqual(moved.errors, []);
  assert.equal(lstatSync(join(root, 'link3.js')).isSymbolicLink(), true);
  assert.equal(readlinkSync(join(root, 'link3.js')), 'real.js');
  assert.equal(readFileSync(target, 'utf8'), 'real\n');

  symlinkSync('missing.js', join(root, 'dangling.js'));
  const add = applyOpsToDisk([{ kind: 'add', path: 'dangling.js', content: 'new\n' }], { root, force: true });
  assert.equal(add.applied, 0);
  assert.match(add.errors.join('\n'), /dangling symlink/);
  assert.equal(lstatSync(join(root, 'dangling.js')).isSymbolicLink(), true);
});

test('same real file via symlink alias is refused in one transaction', (t) => {
  if (process.platform === 'win32') { t.skip('symlinks require privileges on Windows'); return; }
  const root = temp();
  writeFileSync(join(root, 'real.js'), 'one\n');
  symlinkSync('real.js', join(root, 'alias.js'));
  const result = applyOpsToDisk([
    replace('real.js', 'one', 'two'),
    replace('alias.js', 'one', 'three'),
  ], { root });
  assert.equal(result.applied, 0);
  assert.match(result.errors.join('\n'), /duplicate real target/);
  assert.equal(readFileSync(join(root, 'real.js'), 'utf8'), 'one\n');
});

test('idempotency key ignores key order and ./ path spelling', () => {
  const root = temp();
  writeFileSync(join(root, 'x.js'), 'one\n');
  applyOpsToDisk([{ kind: 'write', path: 'x.js', content: 'two\n' }], { root });
  const retry = applyOpsToDisk([{ content: 'two\n', path: './x.js', kind: 'write' } as unknown as Op], { root });
  assert.equal(retry.idempotent, true);
  assert.equal(retry.applied, 0);
});

test('uncommitted and aborted transactions are ignored by replay and handled by recover', () => {
  const root = temp();
  const file = join(root, 'a.js');
  writeFileSync(file, 'one\n');
  applyOpsToDisk([replace('a.js', 'one', 'two')], { root });
  const txn = String(journalEntries(root)[0]!.txn);
  const stateFile = join(journalDir(root), 'txns.jsonl');

  // A crash after journaling but before commit leaves the txn in 'begun'.
  appendFileSync(stateFile, `${JSON.stringify({ txn, state: 'begun' })}\n`);
  const replayUncommitted = replayJournal(root);
  assert.equal(replayUncommitted.ok, true);
  assert.equal(replayUncommitted.drift.length, 0);
  const recovered = recoverLast(root);
  assert.deepEqual(recovered.errors, []);
  assert.equal(recovered.restored, 1);
  assert.equal(readFileSync(file, 'utf8'), 'one\n');

  // A transaction explicitly aborted after rollback is skipped cleanly.
  applyOpsToDisk([replace('a.js', 'one', 'three')], { root });
  const txn2 = String(journalEntries(root).at(-1)!.txn);
  appendFileSync(stateFile, `${JSON.stringify({ txn: txn2, state: 'aborted' })}\n`);
  assert.equal(replayJournal(root).ok, true);
  const afterAbort = recoverLast(root);
  assert.deepEqual(afterAbort.errors, []);
  assert.equal(afterAbort.restored, 0);
});

test('replay re-derives a replaceAll transaction', () => {
  const root = temp();
  writeFileSync(join(root, 'x.js'), 'same\nmiddle\nsame\n');
  const op = {
    kind: 'update', path: 'x.js', replaceAll: true,
    hunks: [{ header: null, startOld: 1, startNew: 1, changes: [
      { type: 'del', text: 'same' }, { type: 'add', text: 'changed' },
    ] }],
  } as Op;
  const applied = applyOpsToDisk([op], { root });
  assert.deepEqual(applied.errors, []);
  assert.equal(readFileSync(join(root, 'x.js'), 'utf8'), 'changed\nmiddle\nchanged\n');
  const report = replayJournal(root);
  assert.equal(report.ok, true);
  assert.equal(report.rows[0]!.ok, true);
});

test('a FIFO target is refused as a special file instead of blocking', { skip: process.platform === 'win32' }, (t) => {
  const root = temp();
  const fifo = join(root, 'pipe');
  const made = spawnSync('mkfifo', [fifo], { encoding: 'utf8' });
  if (made.status !== 0) { t.skip('mkfifo is unavailable'); return; }
  const result = applyOpsToDisk([{ kind: 'write', path: 'pipe', content: 'x\n' }], { root });
  assert.equal(result.applied, 0);
  assert.match(result.errors.join('\n'), /special file/);
});

test('review skips excluded targets and preserves caller options', () => {
  const root = temp();
  writeFileSync(join(root, 'app.log'), 'log\n');
  // The log target would fail review (context-free insertion), but role
  // exclusion happens before review and it is reported as excluded, not blocking.
  const result = applyOpsToDisk([{
    kind: 'update', path: 'app.log',
    hunks: [{ header: null, startOld: null, startNew: null, changes: [{ type: 'add', text: 'more\n' }] }],
  }], { root, review: true });
  assert.equal(result.blocked, undefined);
  assert.ok(result.excluded?.some((e) => e.path === 'app.log'));
});

test('dry-run refuses a corrupt journal', () => {
  const root = temp();
  writeFileSync(join(root, 'x.js'), 'one\n');
  applyOpsToDisk([{ kind: 'write', path: 'x.js', content: 'one\n' }], { root });
  appendFileSync(join(journalDir(root), 'journal.jsonl'), '{"txn": broken\n');
  const dry = applyOpsToDisk([replace('x.js', 'one', 'two')], { root, dryRun: true });
  assert.equal(dry.blocked, true);
  assert.match(dry.errors.join('\n'), /could not be read/);
});
