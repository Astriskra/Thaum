// Behavior-store persistence: bounded snapshot cache, O(1) durable appends for
// healthy logs, torn-tail repair, and batched multi-event updates.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, rmSync, appendFileSync, writeFileSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  loadBehavior, recordBehaviorEvent, recordBehaviorEvents, saveBehavior,
} from '../src/behavior-store.js';
import { ClassicalConditioning, OperantConditioning } from '../src/behavior.js';
import { auditLearning, readLearning } from '../src/learn-store.js';

const tempRoot = () => mkdtempSync(join(tmpdir(), 'thaum-beh-persist-'));

test('sequential behavior events append durably and the cache invalidates on external changes', () => {
  const root = tempRoot();
  try {
    for (let i = 0; i < 25; i += 1) {
      const res = recordBehaviorEvent(root, {
        context: 'edit:not_found', response: 'reread', kind: 'reinforcement', magnitude: 1,
      });
      assert.equal(res.ok, true, res.error);
    }
    assert.equal(auditLearning(root).ok, true);
    assert.equal(auditLearning(root).entries, 25);
    const lines = readFileSync(join(root, '.thaum', 'learning.jsonl'), 'utf8').trim().split('\n');
    assert.equal(lines.length, 25);
    assert.equal(loadBehavior(root).operant.get('edit:not_found', 'reread')!.reinforcements, 25);

    // An external write that changes the file must be seen immediately even if
    // a snapshot was cached from the previous load.
    assert.equal(loadBehavior(root).ok, true);
    writeFileSync(join(root, '.thaum', 'learning.jsonl'), '{"not":"a sealed row"}\n');
    const bad = loadBehavior(root);
    assert.equal(bad.ok, false);
    assert.match(bad.error || '', /learning store/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('a crash-torn final line is tolerated on read and repaired by the next append', () => {
  const root = tempRoot();
  try {
    const first = recordBehaviorEvent(root, {
      context: 'ctx', response: 'act', kind: 'reinforcement', magnitude: '1/2',
    });
    assert.equal(first.ok, true);
    appendFileSync(join(root, '.thaum', 'learning.jsonl'), '{"torn":');
    assert.equal(auditLearning(root).ok, true);
    assert.equal(readLearning(root).length, 1);

    const second = recordBehaviorEvent(root, {
      context: 'ctx', response: 'act', kind: 'reinforcement', magnitude: '1/2',
    });
    assert.equal(second.ok, true, second.error);
    assert.equal(auditLearning(root).ok, true);
    assert.equal(auditLearning(root).entries, 2, 'the torn tail was dropped, not chained');
    const text = readFileSync(join(root, '.thaum', 'learning.jsonl'), 'utf8');
    assert.equal(text.includes('{"torn":'), false);
    assert.equal(text.endsWith('\n'), true);
    assert.equal(loadBehavior(root).operant.get('ctx', 'act')!.reinforcements, 2);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('batched behavior events equal sequential events and persist as incremental event rows', () => {
  const seqRoot = tempRoot();
  const batchRoot = tempRoot();
  try {
    const events = [
      { context: 'ctx', response: 'a', kind: 'reinforcement' as const, magnitude: 1 },
      { context: 'ctx', response: 'a', kind: 'reinforcement' as const, magnitude: '1/2' },
      { context: 'ctx', response: 'b', kind: 'punishment' as const, magnitude: 1 },
    ];
    for (const ev of events) assert.equal(recordBehaviorEvent(seqRoot, ev).ok, true);
    const batch = recordBehaviorEvents(batchRoot, events);
    assert.equal(batch.ok, true, batch.error);
    assert.equal(batch.events, 3);
    assert.equal(batch.results.length, 3);
    assert.equal(auditLearning(seqRoot).entries, 3);
    assert.equal(auditLearning(batchRoot).entries, 3);
    const rows = readLearning(batchRoot);
    assert.equal(rows.filter((r) => r.collection === 'behavior-event').length, 3);
    assert.equal(rows.filter((r) => r.collection === 'behavior' && r.id === 'policy').length, 0);
    const seqState = loadBehavior(seqRoot);
    const batchState = loadBehavior(batchRoot);
    assert.deepEqual(batchState.classical.snapshot(), seqState.classical.snapshot());
    assert.deepEqual(batchState.operant.snapshot(), seqState.operant.snapshot());
    assert.deepEqual(recordBehaviorEvents(batchRoot, []), { ok: true, events: 0, results: [] });

    // A corrupt snapshot still fails closed for batch writes.
    const broken = tempRoot();
    try {
      mkdirSync(join(broken, '.thaum'), { recursive: true });
      writeFileSync(join(broken, '.thaum', 'learning.jsonl'), 'broken\n');
      const failed = recordBehaviorEvents(broken, events);
      assert.equal(failed.ok, false);
      assert.equal(failed.events, 0);
    } finally {
      rmSync(broken, { recursive: true, force: true });
    }
  } finally {
    rmSync(seqRoot, { recursive: true, force: true });
    rmSync(batchRoot, { recursive: true, force: true });
  }
});

test('behavior cache returns independent snapshots rather than shared mutable models', () => {
  const root = tempRoot();
  try {
    assert.equal(saveBehavior(root, new ClassicalConditioning(), new OperantConditioning(), {}, { events: 1 }).ok, true);
    const first = loadBehavior(root);
    first.operant.reinforce('c', 'r', 1);
    const second = loadBehavior(root);
    assert.equal(second.operant.get('c', 'r'), undefined);
    assert.equal(second.ok, true);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
