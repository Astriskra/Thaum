// Conformance tests for the architectural rewrites from the review rounds.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';

import {
  FileState, fileStateAfterImage, detectEolProfile, normalizeTextForProfile, denormalizeTextForProfile,
  TxnProtocol, TxnPhaseMachine, txnRecoveryDecision, legalTxnTransition, applyOpsToDisk,
} from '../src/apply.js';
import { calcExpression } from '../src/calc.js';
import { emptyBehaviorState, loadBehavior, recordBehaviorEvent, recordBehaviorEvents } from '../src/behavior-store.js';
import { transitionRecovery, FEEDBACK_GATES } from '../src/feedback.js';
import { SnapshotCache } from '../src/snapshot-cache.js';
import { loadTurnContext, JOURNAL_VIEW_LIMIT } from '../src/ledger-view.js';
import { transitionDiffPhase, parseAny } from '../src/diff-parser.js';
import { buildCertificates } from '../src/certificate.js';
import { internFocal, keyOf, focused, decide } from '../src/belief.js';
import { rat } from '../src/posterior.js';
import { infer, type BayesModel } from '../src/bayes.js';
import { readLearning } from '../src/learn-store.js';
import { EditChain } from '../src/api-impact.js';
import { readHead } from '../src/journal.js';
import type { Op } from '../src/types.js';

const temp = (): string => mkdtempSync(join(tmpdir(), 'thaum-arch-'));

test('FileState exposes an explicit pending-change lifecycle over an immutable before image', () => {
  const absent = FileState.absent('x.txt');
  assert.equal(absent.before.kind, 'absent');
  assert.equal(absent.pending.kind, 'unchanged');
  absent.applyWrite('hello', 0o644);
  assert.equal(String(absent.pending.kind), 'write');
  assert.equal(absent.original, null);
  assert.equal(absent.mode, 0o644);
  const after = fileStateAfterImage(absent, Buffer.from('hello'));
  assert.equal(after.kind, 'file');
  absent.applyChmod(0o600);
  assert.equal(absent.mode, 0o600);
  absent.applyDelete();
  assert.equal(String(absent.pending.kind), 'delete');
  assert.equal(absent.deleted, true);
  assert.equal(fileStateAfterImage(absent, null).kind, 'absent');

  const file = new FileState('y.txt', {
    kind: 'file', abs: 'y.txt', bytes: Buffer.from('a\n'), text: 'a\n',
    mode: 0o644, bom: false, eol: '\n', binary: false, invalidUtf8: false,
  });
  const dest = FileState.absent('z.txt');
  dest.applyCopyFrom(file);
  assert.equal(dest.pending.kind, 'write');
  assert.equal(dest.text, 'a\n');
  assert.equal(dest.original, null);
});

test('EOL profiles normalize and round-trip LF, CRLF and lone-CR text', () => {
  assert.equal(detectEolProfile('a\r\nb\r\n').kind, 'crlf');
  assert.equal(detectEolProfile('a\rb\r').kind, 'cr');
  assert.equal(detectEolProfile('a\nb\n').kind, 'lf');
  for (const text of ['a\nb\n', 'a\r\nb\r\n', 'a\rb\r']) {
    const profile = detectEolProfile(text);
    const normalized = normalizeTextForProfile(text, profile);
    assert.equal(normalized, 'a\nb\n');
    assert.equal(denormalizeTextForProfile(normalized, profile), text);
  }
});

test('CalcShape and BehaviorState are discriminated unions with explicit kinds', () => {
  const expr = calcExpression('2 + 2')!;
  assert.equal(expr.kind, 'expr');
  const eq = calcExpression('2 + 2 = 4')!;
  assert.equal(eq.kind, 'equation');
  const bad = calcExpression('2 + 2 = other')!;
  assert.equal(bad.kind, 'bad-equation');
  assert.equal(emptyBehaviorState().kind, 'ready');
  assert.equal(emptyBehaviorState(false, 'bad').kind, 'corrupt');
  assert.equal(emptyBehaviorState(false, 'expired', true).kind, 'expired');
});

test('feedback recovery gates run in declared order from a classified state', () => {
  assert.deepEqual([...FEEDBACK_GATES], ['attempted', 'canRead', 'canAsk']);
  const classified = { reason: 'not_found', action: 'reread' as const, rationale: 'read it', count: null, suggestedPath: null, tried: false };
  const blocked = transitionRecovery(classified, { canRead: false });
  assert.equal(blocked.phase, 'blocked');
  assert.equal(blocked.action, 'none');
  assert.equal(blocked.blockedBy, 'canRead');
  const unknownCapability = transitionRecovery(classified, {});
  assert.equal(unknownCapability.phase, 'blocked');
  assert.equal(unknownCapability.blockedBy, 'canRead');
  const retried = transitionRecovery(classified, { canRead: true, attempted: true });
  assert.equal(retried.phase, 'blocked');
  assert.equal(retried.tried, true);
  assert.equal(retried.blockedBy, 'attempted');
  const ready = transitionRecovery(classified, { canRead: true });
  assert.equal(ready.phase, 'ready');
  assert.equal(ready.action, 'reread');
});

test('SnapshotCache checks signatures, invalidates explicitly and bounds bytes', () => {
  const cache = new SnapshotCache<{ n: number }>({ limit: 2, maxBytes: 100 });
  cache.set('a', { sig: '1', value: { n: 1 }, at: 't', bytes: 10 });
  assert.equal(cache.get('a', '1')?.value.n, 1);
  assert.equal(cache.get('a', '2'), null);
  assert.equal(cache.invalidateMismatch('a', '2'), true);
  assert.equal(cache.size(), 0);
  cache.set('a', { sig: '1', value: { n: 1 }, at: 't', bytes: 80 });
  cache.set('b', { sig: '1', value: { n: 2 }, at: 't', bytes: 30 });
  assert.equal(cache.size(), 1);
});

test('diff parser phases reject illegal jumps and parsing remains intact', () => {
  const state = { phase: 'outside' as const, line: 1 };
  assert.throws(() => transitionDiffPhase(state, 'search-new', 2), /illegal diff parser phase transition outside -> search-new/);
  const parsed = parseAny('*** Begin Patch\n*** Add File: a.txt\n+hi\n*** End Patch');
  assert.equal(parsed.ops.length, 1);
  assert.equal(parsed.ops[0]!.kind, 'add');
});

test('anchor proofs expose the canonical AnchorState union', () => {
  const op = {
    kind: 'update', path: 'a.ts',
    hunks: [{
      header: '@@ -1,1 +1,1 @@', startOld: 1, startNew: 1,
      changes: [{ type: 'del', text: 'a' }, { type: 'add', text: 'b' }],
      receipt: { tier: 'exact', unique: true, pad: 0, anchorSha: 'sha' },
    }],
  } as unknown as Op;
  const cert = buildCertificates([op])[0]!;
  assert.equal(cert.hunks[0]!.anchor?.state.kind, 'found');
  assert.equal(cert.hunks[0]!.anchor?.unique, true);
});

test('belief uses an interned focal registry while preserving decision math', () => {
  const a = internFocal(keyOf(['b', 'a']));
  const b = internFocal(keyOf(['a', 'b']));
  assert.equal(a, b);
  assert.equal(a.id, b.id);
  const d = decide(focused(['p1'], rat(4n, 5n)), { minBelief: rat(3n, 4n), maxConflict: rat(1n, 8n) });
  assert.equal(d.claim.status, 'proven');
  assert.equal(`${d.intervalWidth.num}/${d.intervalWidth.den}`, '1/5');
});

test('bayes inference reuses a compiled model and stays deterministic', () => {
  const model: BayesModel = {
    variables: [{ name: 'A', values: ['y', 'n'] }, { name: 'B', values: ['y', 'n'] }],
    factors: [
      { id: 'a', scope: ['A'], table: { y: '1/2', n: '1/2' } },
      { id: 'b', scope: ['A', 'B'], table: { 'y\u001fy': '4/5', 'y\u001fn': '1/5', 'n\u001fy': '1/2', 'n\u001fn': '1/2' } },
    ],
  };
  const one = infer(model, 'B');
  const two = infer(model, 'B');
  if (!one.ok || !two.ok || !one.distribution || !two.distribution || !one.partition || !two.partition) {
    assert.fail(`expected successful inference: ${one.ok ? '' : one.reason}`);
  }
  const shape = (r: typeof one): Record<string, string> => Object.fromEntries(
    Object.entries(r.distribution!).map(([k, v]) => [k, `${v.p.num}/${v.p.den}`]),
  );
  assert.deepEqual(shape(one), shape(two));
  assert.equal(`${one.partition!.num}/${one.partition!.den}`, `${two.partition!.num}/${two.partition!.den}`);
});

test('behavior store appends event rows, checkpoints periodically and TurnContext snapshots journal head', () => {
  const root = temp();
  try {
    const first = recordBehaviorEvent(root, { context: 'ctx', response: 'act', kind: 'reinforcement', magnitude: 1 });
    assert.equal(first.ok, true);
    const rows1 = readLearning(root);
    assert.equal(rows1.filter((r) => r.collection === 'behavior-event').length, 1);
    assert.equal(rows1.filter((r) => r.collection === 'behavior' && r.id === 'policy').length, 0);
    const events = Array.from({ length: 32 }, () => ({ context: 'ctx', response: 'act', kind: 'reinforcement' as const, magnitude: 1 }));
    const batch = recordBehaviorEvents(root, events);
    assert.equal(batch.ok, true);
    const rows2 = readLearning(root);
    assert.equal(rows2.filter((r) => r.collection === 'behavior-event').length, 33);
    assert.ok(rows2.some((r) => r.collection === 'behavior' && r.id === 'policy' && (r.value as { checkpoint?: boolean }).checkpoint === true));
    const loaded = loadBehavior(root);
    assert.equal(loaded.kind, 'ready');
    assert.equal(loaded.operant.get('ctx', 'act')!.reinforcements, 33);

    const applied = applyOpsToDisk([{ kind: 'add', path: 'a.txt', content: 'x\n' }], { root });
    assert.equal(applied.errors.length, 0);
    const ctx = loadTurnContext(root);
    assert.equal(ctx.journalTotal, 1);
    assert.equal(ctx.journalRows?.length, 1);
    assert.equal(ctx.journalHead, readHead(root)?.hash);
    assert.equal(applyOpsToDisk([{ kind: 'add', path: 'a.txt', content: 'x\n' }], { root }).idempotent, true);
    assert.ok(JOURNAL_VIEW_LIMIT >= 1);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('TxnProtocol owns durable transitions and recovery decisions', () => {
  const root = temp();
  try {
    const p = new TxnProtocol(root, 'txn-1');
    p.transition('locked');
    p.transition('checked');
    p.transition('prepared');
    p.transition('begun');
    p.record('begun');
    assert.equal(p.recoveryDecision(), 'rollback-or-rollforward');
    p.transition('staging');
    p.transition('staged');
    p.transition('journaled');
    p.transition('committing');
    p.transition('verifying');
    p.transition('committed');
    p.record('committed');
    assert.equal(p.recoveryDecision(), 'already-committed');
    assert.equal(txnRecoveryDecision('aborted'), 'aborted');
    assert.equal(txnRecoveryDecision(undefined), 'already-committed');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('EditChain maps later same-file ranges back to original coordinates', () => {
  const chain = new EditChain();
  chain.append([{ start: 2, end: 2, delta: 2 }]);
  chain.append([{ start: 5, end: 5, delta: -1 }]);
  const ranges = chain.oldRanges;
  assert.equal(ranges.length, 2);
  assert.equal(ranges[0]!.start, 2);
  assert.equal(ranges[1]!.start, 3);
});

test('TxnPhaseMachine rejects illegal phase jumps', () => {
  assert.equal(legalTxnTransition('idle', 'locked'), true);
  const m = new TxnPhaseMachine();
  m.transition('locked');
  m.transition('checked');
  assert.throws(() => m.transition('committed'), /illegal transaction phase transition/);
});
