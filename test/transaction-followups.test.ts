// Regression tests for the follow-up transactional improvements: unchanged
// writes, roll-forward / --txn recovery, lock leases, unreadable-vs-absent
// hashes, and journal scan caches.

import test from 'node:test';
import assert from 'node:assert/strict';
import {
  mkdtempSync, writeFileSync, readFileSync, rmSync, existsSync, mkdirSync, appendFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  applyOpsToDisk, recoverLast, replayJournal, journalEntries, journalDir, preImages,
  fileHash, fileHashState, currentBootId, processStartTime,
} from '../src/apply.js';
import { lookupIdem, recordIdem, readJournal, auditJournal, journalSignature, scanJournalRowsReverse } from '../src/journal.js';
import { packageRoot } from '../src/paths.js';
import type { Op } from '../src/types.js';

const temp = () => mkdtempSync(join(tmpdir(), 'thaum-follow-'));
const sha1 = (text: string) => createHash('sha1').update(text, 'utf8').digest('hex');
const write = (path: string, content: string): Op => ({ kind: 'write', path, content });
const replace = (path: string, from: string, to: string): Op => ({
  kind: 'update', path,
  hunks: [{ header: null, startOld: 1, startNew: 1, changes: [
    { type: 'del', text: from }, { type: 'add', text: to },
  ] }],
});

test('content-unchanged write is unchanged, counted 0, and not journaled', () => {
  const root = temp();
  writeFileSync(join(root, 'a.js'), 'same\n');
  const result = applyOpsToDisk([write('a.js', 'same\n')], { root });
  assert.deepEqual(result.errors, []);
  assert.equal(result.applied, 0);
  assert.equal(result.results[0]?.action, 'unchanged');
  assert.equal(journalEntries(root).length, 0);

  const dry = applyOpsToDisk([write('a.js', 'same\n')], { root, dryRun: true });
  assert.equal(dry.applied, 0);
  assert.equal(dry.results[0]?.action, 'unchanged');

  // A real content change still applies and is counted.
  const changed = applyOpsToDisk([write('a.js', 'different\n')], { root });
  assert.equal(changed.applied, 1);
  assert.equal(journalEntries(root).length, 1);
});

test('roll-forward completes a committed transaction after its files were reverted', () => {
  const root = temp();
  const file = join(root, 'a.js');
  writeFileSync(file, 'one\n');
  applyOpsToDisk([write('a.js', 'two\n')], { root });
  writeFileSync(file, 'one\n'); // simulate a rollback / crash recovery of content only

  const result = recoverLast(root, { rollForward: true });
  assert.deepEqual(result.errors, []);
  assert.equal(result.rollForward, true);
  assert.equal(result.restored, 1);
  assert.equal(result.results[0]?.action, 'forwarded');
  assert.equal(readFileSync(file, 'utf8'), 'two\n');
});

test('roll-forward completes a begun partial transaction and marks it committed', () => {
  const root = temp();
  const a = join(root, 'a.js');
  const b = join(root, 'b.js');
  writeFileSync(a, 'a1\n');
  writeFileSync(b, 'b1\n');
  applyOpsToDisk([replace('a.js', 'a1', 'a2'), replace('b.js', 'b1', 'b2')], { root });
  const txn = String(journalEntries(root)[0]!.txn);
  const stateFile = join(journalDir(root), 'txns.jsonl');

  // Simulate a crash after only the first rename: a is post, b is still pre,
  // and the transaction never reached its commit marker.
  writeFileSync(a, 'a2\n');
  writeFileSync(b, 'b1\n');
  appendFileSync(stateFile, `${JSON.stringify({ txn, state: 'begun' })}\n`);

  const result = recoverLast(root, { rollForward: true });
  assert.deepEqual(result.errors, []);
  assert.equal(readFileSync(a, 'utf8'), 'a2\n');
  assert.equal(readFileSync(b, 'utf8'), 'b2\n');
  assert.equal(replayJournal(root).ok, true, 'the transaction is now committed and replay-verifiable');
});

test('roll-forward recreates creates, deletes, and moves from the journal', () => {
  // create: remove the file that the create row records
  const rootCreate = temp();
  applyOpsToDisk([{ kind: 'add', path: 'new.js', content: 'created\n' }], { root: rootCreate });
  rmSync(join(rootCreate, 'new.js'));
  const created = recoverLast(rootCreate, { rollForward: true });
  assert.deepEqual(created.errors, []);
  assert.equal(readFileSync(join(rootCreate, 'new.js'), 'utf8'), 'created\n');

  // delete: restore the file that the delete row removed
  const rootDelete = temp();
  writeFileSync(join(rootDelete, 'old.js'), 'old\n');
  applyOpsToDisk([{ kind: 'delete', path: 'old.js' }], { root: rootDelete });
  writeFileSync(join(rootDelete, 'old.js'), 'old\n');
  const deleted = recoverLast(rootDelete, { rollForward: true });
  assert.deepEqual(deleted.errors, []);
  assert.equal(existsSync(join(rootDelete, 'old.js')), false);

  // move: restore both sides to the pre-state, then roll forward
  const rootMove = temp();
  writeFileSync(join(rootMove, 'src.js'), 'moved\n');
  applyOpsToDisk([{ kind: 'move', from: 'src.js', to: 'dst.js' }], { root: rootMove });
  writeFileSync(join(rootMove, 'src.js'), 'moved\n');
  rmSync(join(rootMove, 'dst.js'));
  const moved = recoverLast(rootMove, { rollForward: true });
  assert.deepEqual(moved.errors, []);
  assert.equal(existsSync(join(rootMove, 'src.js')), false);
  assert.equal(readFileSync(join(rootMove, 'dst.js'), 'utf8'), 'moved\n');
});

test('roll-forward refuses newer work unless forced', () => {
  const root = temp();
  const file = join(root, 'a.js');
  writeFileSync(file, 'one\n');
  applyOpsToDisk([write('a.js', 'two\n')], { root });
  writeFileSync(file, 'three\n'); // newer work

  const refused = recoverLast(root, { rollForward: true });
  assert.equal(refused.restored, 0);
  assert.match(refused.errors.join('\n'), /refusing to roll forward/);
  assert.equal(readFileSync(file, 'utf8'), 'three\n');

  const forced = recoverLast(root, { rollForward: true, force: true });
  assert.deepEqual(forced.errors, []);
  assert.equal(readFileSync(file, 'utf8'), 'two\n');
});

test('recoverLast selects an older transaction with txn', () => {
  const root = temp();
  writeFileSync(join(root, 'a.js'), 'a1\n');
  writeFileSync(join(root, 'b.js'), 'b1\n');
  applyOpsToDisk([write('a.js', 'a2\n')], { root });
  const txn1 = String(journalEntries(root)[0]!.txn);
  applyOpsToDisk([write('b.js', 'b2\n')], { root });

  const selected = recoverLast(root, { txn: txn1 });
  assert.deepEqual(selected.errors, []);
  assert.equal(selected.txn, txn1);
  assert.equal(readFileSync(join(root, 'a.js'), 'utf8'), 'a1\n');
  assert.equal(readFileSync(join(root, 'b.js'), 'utf8'), 'b2\n', 'later transaction untouched');

  const unknown = recoverLast(root, { txn: 'no-such-txn' });
  assert.equal(unknown.restored, 0);
  assert.match(unknown.errors.join('\n'), /no journal entries for transaction no-such-txn/);
});

test('CLI recover supports --txn and --roll-forward', () => {
  const cli = join(packageRoot(), 'dist', 'src', 'cli.js');
  const root = temp();
  writeFileSync(join(root, 'a.js'), 'a1\n');
  writeFileSync(join(root, 'b.js'), 'b1\n');
  applyOpsToDisk([write('a.js', 'a2\n')], { root });
  const txn1 = String(journalEntries(root)[0]!.txn);
  applyOpsToDisk([write('b.js', 'b2\n')], { root });

  const selected = spawnSync(process.execPath, [cli, 'recover', '--root', root, '--txn', txn1, '--json'], { encoding: 'utf8' });
  assert.equal(selected.status, 0, selected.stderr);
  const parsed = JSON.parse(selected.stdout);
  assert.equal(parsed.txn, txn1);
  assert.equal(readFileSync(join(root, 'a.js'), 'utf8'), 'a1\n');
  assert.equal(readFileSync(join(root, 'b.js'), 'utf8'), 'b2\n');

  const rfRoot = temp();
  const file = join(rfRoot, 'a.js');
  writeFileSync(file, 'one\n');
  applyOpsToDisk([write('a.js', 'two\n')], { root: rfRoot });
  writeFileSync(file, 'one\n');
  const forwarded = spawnSync(process.execPath, [cli, 'recover', '--root', rfRoot, '--roll-forward', '--json'], { encoding: 'utf8' });
  assert.equal(forwarded.status, 0, forwarded.stderr);
  assert.equal(JSON.parse(forwarded.stdout).rollForward, true);
  assert.equal(readFileSync(file, 'utf8'), 'two\n');
});

test('lock lease steals a reused pid whose boot id differs and holds a matching lease', () => {
  const root = temp();
  const file = join(root, 'x.js');
  writeFileSync(file, 'one\n');
  mkdirSync(join(root, '.thaum'), { recursive: true });
  const lock = join(root, '.thaum', 'lock');

  writeFileSync(lock, JSON.stringify({ pid: process.pid, bootId: 'stale-boot-id', startTime: '1' }));
  const stolen = applyOpsToDisk([write('x.js', 'two\n')], { root });
  assert.deepEqual(stolen.errors, []);
  assert.equal(readFileSync(file, 'utf8'), 'two\n');
  assert.equal(existsSync(lock), false, 'stolen lock was released after the transaction');

  writeFileSync(lock, JSON.stringify({
    pid: process.pid, bootId: currentBootId(), startTime: processStartTime(process.pid),
  }));
  assert.throws(() => applyOpsToDisk([write('x.js', 'three\n')], { root }), /another apply is running/);
  assert.equal(readFileSync(file, 'utf8'), 'two\n');
});

test('lock lease steals a pid with a different process start time when available', (t) => {
  const start = processStartTime(process.pid);
  if (!start) { t.skip('process start time is unavailable on this platform'); return; }
  const root = temp();
  writeFileSync(join(root, 'x.js'), 'one\n');
  mkdirSync(join(root, '.thaum'), { recursive: true });
  writeFileSync(join(root, '.thaum', 'lock'), JSON.stringify({
    pid: process.pid, bootId: currentBootId(), startTime: `${start}-reused`,
  }));
  const result = applyOpsToDisk([write('x.js', 'two\n')], { root });
  assert.deepEqual(result.errors, []);
  assert.equal(readFileSync(join(root, 'x.js'), 'utf8'), 'two\n');
});

test('fileHashState distinguishes absent, present, and unreadable paths', () => {
  const root = temp();
  writeFileSync(join(root, 'a.js'), 'hi\n');
  mkdirSync(join(root, 'adir'));
  assert.deepEqual(fileHashState(join(root, 'nope.js')), { status: 'absent' });
  assert.deepEqual(fileHashState(join(root, 'a.js')), { status: 'present', hash: sha1('hi\n') });
  const dirState = fileHashState(join(root, 'adir'));
  assert.equal(dirState.status, 'unreadable');
  assert.equal(fileHash(join(root, 'nope.js')), null);
  assert.equal(fileHash(join(root, 'a.js')), sha1('hi\n'));
  assert.throws(() => fileHash(join(root, 'adir')), /cannot read/);
});

test('expectHashes refuses an unreadable target instead of treating it as absent', () => {
  const root = temp();
  writeFileSync(join(root, 'x.js'), 'one\n');
  mkdirSync(join(root, 'adir'));
  const result = applyOpsToDisk([write('x.js', 'two\n')], { root, expectHashes: { adir: 'absent' } });
  assert.equal(result.blocked, true);
  assert.equal(result.applied, 0);
  assert.equal(result.conflicts?.[0]?.reason, 'unreadable');
  assert.ok(result.errors.some((e) => /cannot read adir/.test(e)));
  assert.equal(result.errors.some((e) => /found \(absent\)/.test(e)), false);
  assert.equal(readFileSync(join(root, 'x.js'), 'utf8'), 'one\n');
});

test('preImages cache respects limit, invalidates on writes, and validates backups', () => {
  const root = temp();
  writeFileSync(join(root, 'p.js'), 'one\n');
  writeFileSync(join(root, 'q.js'), 'q0\n');
  applyOpsToDisk([write('p.js', 'two\n'), write('q.js', 'q1\n')], { root });
  assert.equal(preImages(root).get('p.js'), 'one\n');
  assert.equal(preImages(root).get('p.js'), 'one\n', 'cached read');
  assert.equal(preImages(root, { limit: 1 }).size, 1);
  assert.equal(preImages(root, { limit: 16 }).size, 2, 'a wider limit rescans instead of reusing a narrower snapshot');

  applyOpsToDisk([write('p.js', 'three\n')], { root });
  assert.equal(preImages(root).get('p.js'), 'two\n', 'cache invalidates when a transaction appends');

  // Populate the cache, then tamper with the newest backup: the cached copy
  // must not hide the content-address mismatch.
  const cached = preImages(root);
  assert.equal(cached.get('p.js'), 'two\n');
  const newest = journalEntries(root).at(-1)!;
  writeFileSync(join(journalDir(root), 'backups', String(newest.backup)), 'tampered\n');
  assert.equal(preImages(root).has('p.js'), false);
});

test('idempotency lookup caches by index signature and invalidates on append', () => {
  const root = temp();
  recordIdem(root, 'idem-a', 'txn-a');
  assert.deepEqual(lookupIdem(root, 'idem-a'), { txn: 'txn-a', seq: 0 });
  recordIdem(root, 'idem-b', 'txn-b');
  assert.deepEqual(lookupIdem(root, 'idem-a'), { txn: 'txn-a', seq: 0 });
  assert.deepEqual(lookupIdem(root, 'idem-b'), { txn: 'txn-b', seq: 1 });
  appendFileSync(join(journalDir(root), 'idem.jsonl'), `${JSON.stringify({ idem: 'idem-c', txn: 'txn-c' })}\n`);
  assert.deepEqual(lookupIdem(root, 'idem-c'), { txn: 'txn-c', seq: 2 });
});

test('scanJournalRowsReverse yields newest rows first and stops when asked', () => {
  const root = temp();
  writeFileSync(join(root, 'a.js'), '1\n');
  applyOpsToDisk([write('a.js', '2\n')], { root });
  const firstTxn = String(journalEntries(root)[0]!.txn);
  applyOpsToDisk([write('a.js', '3\n')], { root });
  const seen: string[] = [];
  scanJournalRowsReverse(root, (row) => {
    seen.push(String(row.txn));
    return seen.length < 1 ? undefined : false;
  });
  assert.equal(seen.length, 1);
  assert.notEqual(seen[0], firstTxn, 'starts with the newest transaction');
  const all: string[] = [];
  scanJournalRowsReverse(root, (row) => { all.push(String(row.txn)); });
  assert.equal(all.length, 2);
  assert.notEqual(all[0], firstTxn);
  assert.equal(all[1], firstTxn);
});

test('readJournal cache invalidates when journal files are appended or replaced', () => {
  const root = temp();
  writeFileSync(join(root, 'a.js'), 'a\n');
  applyOpsToDisk([write('a.js', 'b\n')], { root });
  const first = readJournal(root);
  assert.equal(first.entries.length, 1);
  const sig1 = journalSignature(root);
  assert.equal(readJournal(root).entries.length, 1);
  assert.equal(auditJournal(root, first).ok, true, 'audit can reuse an already-read journal');

  applyOpsToDisk([write('a.js', 'c\n')], { root });
  const sig2 = journalSignature(root);
  assert.notEqual(sig2, sig1);
  assert.equal(readJournal(root).entries.length, 2, 'signature change forces a fresh scan');
});

