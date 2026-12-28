// Symlink read/replay/recovery paths: the journal hashes a link as
// sha1("symlink:" + target), never the target's bytes. Recovery must restore
// the link itself, not dereference and replace it with a regular file.

import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import {
  mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync,
  symlinkSync, lstatSync, readlinkSync, existsSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  applyOpsToDisk, replayJournal, recoverLast, restorePreImages, journalEntries,
} from '../src/apply.js';
import { appendJournal } from '../src/journal.js';
import type { Op } from '../src/types.js';

const sha1 = (value: string | Buffer) => createHash('sha1').update(value).digest('hex');
const temp = () => mkdtempSync(join(tmpdir(), 'thaum-symlink-'));
const replace = (path: string, from: string, to: string): Op => ({
  kind: 'update', path,
  hunks: [{ header: null, startOld: 1, startNew: 1, changes: [
    { type: 'del', text: from }, { type: 'add', text: to },
  ] }],
} as Op);

test('replayJournal verifies a symlink row by its stored link hash and does not report drift', () => {
  const root = temp();
  try {
    mkdirSync(join(root, 'realdir'));
    writeFileSync(join(root, 'realdir', 'inside.txt'), 'ok\n');
    const link = join(root, 'link');
    // Junctions work on Windows without the symlink privilege; POSIX uses a
    // plain directory symlink. Both satisfy lstat().isSymbolicLink().
    if (process.platform === 'win32') symlinkSync(join(root, 'realdir'), link, 'junction');
    else symlinkSync('realdir', link);
    const target = readlinkSync(link);
    const after = sha1(`symlink:${target}`);
    appendJournal(root, {
      txn: 'txn-symlink-ok', at: new Date().toISOString(), op: 'symlink',
      path: 'link', after, outputHash: after, symlink: target,
    }, '');
    const report = replayJournal(root);
    assert.equal(report.chain, true);
    assert.equal(report.rows.length, 1);
    assert.equal(report.rows[0]!.ok, true, report.rows[0]!.note || 'symlink row should verify');
    assert.equal(report.rows[0]!.replayed, after);
    assert.equal(report.checked, 1);
    assert.equal(report.drift.length, 0, JSON.stringify(report.drift));
    assert.equal(report.ok, true);

    // A stored symlink hash that disagrees with the recorded target is corrupt.
    appendJournal(root, {
      txn: 'txn-symlink-bad', at: new Date().toISOString(), op: 'symlink',
      path: 'link', after: sha1('symlink:someone-else'), outputHash: sha1('symlink:someone-else'),
      symlink: target,
    }, '');
    const bad = replayJournal(root);
    assert.equal(bad.ok, false);
    assert.ok(bad.rows.some((r) => r.txn === 'txn-symlink-bad' && r.ok === false && /symlink post-image hash/.test(r.note || '')));
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('recover rolls back an update through a symlink without dereferencing it', { skip: process.platform === 'win32' }, () => {
  const root = temp();
  try {
    const target = join(root, 'real.js');
    const link = join(root, 'link.js');
    writeFileSync(target, 'one\n');
    symlinkSync('real.js', link);
    const applied = applyOpsToDisk([replace('link.js', 'one', 'two')], { root });
    assert.deepEqual(applied.errors, []);
    assert.equal(lstatSync(link).isSymbolicLink(), true);
    assert.equal(readlinkSync(link), 'real.js');
    assert.equal(readFileSync(target, 'utf8'), 'two\n');

    const replay = replayJournal(root);
    assert.equal(replay.ok, true, JSON.stringify({ rows: replay.rows, drift: replay.drift }));
    assert.equal(replay.drift.length, 0);

    const recovered = recoverLast(root);
    assert.deepEqual(recovered.errors, []);
    assert.equal(recovered.restored, 1);
    assert.equal(lstatSync(link).isSymbolicLink(), true, 'the link must remain a symlink');
    assert.equal(readlinkSync(link), 'real.js');
    assert.equal(readFileSync(target, 'utf8'), 'one\n', 'the target bytes are restored through the link');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('a moved symlink is replay-verifiable, idempotent to retry, and rolls back as a link', { skip: process.platform === 'win32' }, () => {
  const root = temp();
  try {
    const target = join(root, 'real.js');
    const from = join(root, 'link.js');
    const to = join(root, 'link2.js');
    writeFileSync(target, 'real\n');
    symlinkSync('real.js', from);
    const ops: Op[] = [{ kind: 'move', from: 'link.js', to: 'link2.js' }];
    const first = applyOpsToDisk(ops, { root });
    assert.deepEqual(first.errors, []);
    assert.equal(lstatSync(to).isSymbolicLink(), true);
    assert.equal(readlinkSync(to), 'real.js');
    assert.equal(existsSync(from), false);
    assert.ok(journalEntries(root).some((r) => r.op === 'symlink' && r.path === 'link2.js'));

    const replay = replayJournal(root);
    assert.equal(replay.ok, true, JSON.stringify({ rows: replay.rows, drift: replay.drift }));
    assert.ok(replay.rows.filter((r) => r.op === 'symlink').every((r) => r.ok));
    assert.equal(replay.drift.length, 0);

    const rowCount = journalEntries(root).length;
    const retry = applyOpsToDisk(ops, { root });
    assert.equal(retry.idempotent, true, JSON.stringify(retry.errors));
    assert.equal(retry.applied, 0);
    assert.ok(retry.results.some((r) => r.kind === 'symlink' && r.action === 'already-applied'));
    assert.equal(journalEntries(root).length, rowCount, 'an already-applied symlink retry must not journal again');

    const recovered = recoverLast(root);
    assert.deepEqual(recovered.errors, []);
    assert.equal(lstatSync(from).isSymbolicLink(), true, 'the source link is restored as a link');
    assert.equal(readlinkSync(from), 'real.js');
    assert.equal(existsSync(to), false, 'the destination link is removed again');
    assert.equal(readFileSync(target, 'utf8'), 'real\n');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('restorePreImages restores a symlink pre-image instead of writing target bytes over it', { skip: process.platform === 'win32' }, () => {
  const root = temp();
  try {
    const target = join(root, 'real.js');
    const link = join(root, 'link.js');
    writeFileSync(target, 'real\n');
    // Simulate a commit that left a regular file where a link used to be.
    writeFileSync(link, 'wrong bytes\n');
    const unrestored = restorePreImages([
      { abs: link, rel: 'link.js', original: null, beforeSymlink: 'real.js' },
    ]);
    assert.deepEqual(unrestored, []);
    assert.equal(lstatSync(link).isSymbolicLink(), true);
    assert.equal(readlinkSync(link), 'real.js');
    assert.equal(readFileSync(target, 'utf8'), 'real\n');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
