// Regression coverage for the second core audit: inverse witnesses, crash
// recovery drift, lock ownership, fail-closed validation, behavior TTL, belief
// dominance/source tagging, calc exactness, cache identity and post-commit checks.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, readFileSync, existsSync, rmSync, symlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { applyOpsToDisk, recoverLast, journalDir, replayJournal } from '../src/apply.js';
import { invertOp } from '../src/calculus.js';
import { ClassicalConditioning, OperantConditioning } from '../src/behavior.js';
import {
  appendLearning, readLearning,
} from '../src/learn-store.js';
import {
  behaviorSummary, loadBehavior, recordBehaviorEvent,
} from '../src/behavior-store.js';
import {
  focused, combine, decide, decisionJson,
} from '../src/belief.js';
import { cptFactor } from '../src/bayes.js';
import { calcExpression, evaluateArithmeticExpr, looksLikeCalc } from '../src/calc.js';
import { canonicalKey } from '../src/cache.js';
import { rat } from '../src/posterior.js';
import { compiledGlob, nfaAccepts } from '../src/automata.js';
import type { Hunk, Op } from '../src/types.js';

const tempDir = (): string => mkdtempSync(join(tmpdir(), 'thaum-audit2-'));
const frac = (r: { num: bigint; den: bigint }): string => `${r.num}/${r.den}`;
const hunkOf = (oldText: string, newText: string): Hunk => ({
  header: null, startOld: null, startNew: null,
  changes: [{ type: 'del', text: oldText }, { type: 'add', text: newText }],
});
const updateOp = (path: string, oldText: string, newText: string): Op => ({
  kind: 'update', path, hunks: [hunkOf(oldText, newText)],
});

test('audit2 C1: invertOp refuses a forward-valid inverse whose new text is ambiguous in post-image', () => {
  const op = updateOp('a.txt', 'x', 'ab');
  const inv = invertOp(op, { files: { 'a.txt': 'x ab y' } });
  assert.equal(inv.claim.status, 'unknown');
  assert.equal(inv.inverse, null);
  assert.match(inv.claim.reason || '', /post-image|ambiguous/);
  const good = invertOp(updateOp('a.txt', 'old', 'new'), { files: { 'a.txt': 'old\n' } });
  assert.equal(good.claim.status, 'proven');
});

test('audit2 C2: begun recovery refuses post-crash edits matching neither pre nor post', () => {
  const dir = tempDir();
  try {
    const applied = applyOpsToDisk([{ kind: 'add', path: 'a.txt', content: 'x\n' }], { root: dir });
    assert.equal(applied.errors.length, 0);
    const txns = join(journalDir(dir), 'txns.jsonl');
    writeFileSync(txns, readFileSync(txns, 'utf8').replace(/"state":"committed"/g, '"state":"begun"'));
    writeFileSync(join(dir, 'a.txt'), 'human edit\n');
    const rec = recoverLast(dir);
    assert.ok(rec.errors.some((e) => /interrupted transaction/.test(e)), JSON.stringify(rec.errors));
    assert.equal(readFileSync(join(dir, 'a.txt'), 'utf8'), 'human edit\n');
    // With force the rollback is allowed to proceed.
    const forced = recoverLast(dir, { force: true });
    assert.equal(forced.errors.length, 0, JSON.stringify(forced.errors));
    assert.equal(existsSync(join(dir, 'a.txt')), false);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('audit2 C4/C5: every op is shape-validated and invalid modes fail closed', () => {
  const dir = tempDir();
  try {
    const missing = applyOpsToDisk([{ kind: 'add', path: 'missing.txt' } as unknown as Op], { root: dir });
    assert.ok(missing.errors.some((e) => /has no content/.test(e)), JSON.stringify(missing.errors));
    assert.ok(missing.failures?.some((f) => f.code === 'invalid-op'), JSON.stringify(missing.failures));
    assert.equal(existsSync(join(dir, 'missing.txt')), false);

    writeFileSync(join(dir, 'm.txt'), 'old\n');
    const badMode = applyOpsToDisk([{
      ...updateOp('m.txt', 'old', 'new'),
      modeChange: { old: '0644', new: '9' },
    } as Op], { root: dir });
    assert.ok(badMode.errors.some((e) => /invalid file mode/.test(e)), JSON.stringify(badMode.errors));
    assert.ok(badMode.failures?.some((f) => f.code === 'invalid-mode'), JSON.stringify(badMode.failures));
    assert.equal(readFileSync(join(dir, 'm.txt'), 'utf8'), 'old\n');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('audit2 C5/U6: successful applies record post-commit read-back verification', () => {
  const dir = tempDir();
  try {
    const res = applyOpsToDisk([{ kind: 'add', path: 'ok.txt', content: 'ok\n' }], { root: dir });
    assert.equal(res.errors.length, 0);
    assert.equal(res.verified, true);
    assert.deepEqual(res.verification, { checked: 1, mismatches: 0 });
    assert.equal(replayJournal(dir).ok, true);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('audit2 H1/H2: cptFactor throws on missing conditionals and occurrence counting sees overlaps', () => {
  assert.throws(
    () => cptFactor('S', ['yes', 'no'], [], {}, () => ({ yes: '1/2' })),
    /missing probability/,
  );
  const inv = invertOp(updateOp('a.txt', 'aa', 'b'), { files: { 'a.txt': 'aaa' } });
  assert.equal(inv.claim.status, 'unknown');
  assert.match(inv.claim.reason || '', /occurs 2 times/);
});

test('audit2 H3: delete replay treats a dangling symlink as occupied', { skip: process.platform === 'win32' }, () => {
  const dir = tempDir();
  try {
    writeFileSync(join(dir, 'keep.txt'), 'x\n');
    assert.equal(applyOpsToDisk([{ kind: 'delete', path: 'keep.txt' }], { root: dir }).errors.length, 0);
    symlinkSync('no-such-target', join(dir, 'keep.txt'));
    const again = applyOpsToDisk([{ kind: 'delete', path: 'keep.txt' }], { root: dir });
    assert.ok(again.errors.length > 0 || !again.idempotent, 'dangling link is not already-deleted');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('audit2 H4: explicit alpha/beta options override stored association rates', () => {
  const model = new ClassicalConditioning();
  model.condition(['A'], 'US', { alpha: '1/2', beta: '1/1', lambda: '1/1' }, 1);
  assert.equal(frac(model.get('A', 'US')!.strength), '1/2');
  model.condition(['A'], 'US', { alpha: '1/1', beta: '1/1', lambda: '1/1' }, 1);
  assert.equal(frac(model.get('A', 'US')!.strength), '1/1');
});

test('audit2 H5: expired behavior policy blocks use but allows learning to resume', () => {
  const dir = tempDir();
  try {
    const classical = new ClassicalConditioning();
    classical.condition(['tone'], 'food');
    const operant = new OperantConditioning();
    operant.consequence('ctx', 'act', 'reinforcement', '1');
    appendLearning(dir, {
      collection: 'behavior',
      id: 'policy',
      value: { version: 1, classical: classical.snapshot(), operant: operant.snapshot() },
      ttlMs: 1,
      at: '2000-01-01T00:00:00.000Z',
    });
    const summary = behaviorSummary(dir);
    assert.equal(summary.ok, true);
    assert.equal(summary.expired, true);
    const before = loadBehavior(dir);
    assert.equal(before.ok, false);
    assert.equal(before.expired, true);

    const learned = recordBehaviorEvent(dir, {
      context: 'ctx', response: 'act', kind: 'reinforcement', magnitude: 1,
    });
    assert.equal(learned.ok, true, learned.error);
    assert.equal(learned.expired, true);
    const rows = readLearning(dir).filter((r) => r.collection === 'behavior' && r.id === 'policy');
    assert.match(rows[rows.length - 1]!.reason || '', /learning resumed after TTL expiry/);
    const after = loadBehavior(dir);
    assert.equal(after.ok, true);
    assert.equal(after.operant.get('ctx', 'act')!.reinforcements, 1);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('audit2 M1/U1: decision enforces dominance, strict boundaries and interval width', () => {
  const m = focused(['p1'], rat(4n, 5n));
  const d = decide(m, { minBelief: rat(3n, 4n), maxConflict: rat(1n, 8n) });
  assert.equal(d.claim.status, 'proven');
  assert.equal(frac(d.intervalWidth), '1/5');
  assert.equal(d.claim.evidence[0]!.kind, 'belief');
  // Equality with maxVacuity is allowed ("above" semantics).
  const eq = decide(focused(['p1'], rat(1n, 2n)), {
    minBelief: rat(1n, 2n), maxConflict: rat(1n, 1n), maxVacuity: rat(1n, 2n),
  });
  assert.equal(eq.claim.status, 'proven');
  assert.throws(() => decide(m, { minBelief: rat(3n, 2n), maxConflict: rat(1n, 2n) }), /\[0, 1\]/);

  const split = focused(['p1', 'p2'], rat(1n, 1n));
  const refused = decide(split, { minBelief: rat(0n, 1n), maxConflict: rat(1n, 1n) });
  assert.equal(refused.claim.status, 'unknown');
  assert.match(refused.claim.reason || '', /not dominant/);
  const noDom = decide(split, { minBelief: rat(0n, 1n), maxConflict: rat(1n, 1n), requireDominance: false });
  assert.equal(noDom.claim.status, 'proven');
});

test('audit2 U2: combined masses carry sources and warn when evidence is counted twice', () => {
  const bothSame = combine(focused(['p1'], rat(4n, 5n), 'journal'), focused(['p1'], rat(3n, 4n), 'journal'));
  assert.deepEqual(bothSame.mass.sources, ['journal']);
  assert.match(bothSame.mass.warning || '', /evidence counted twice: journal/);
  const decision = decide(bothSame.mass, { minBelief: rat(1n, 2n), maxConflict: rat(1n, 2n) });
  const json = decisionJson(decision);
  assert.match(String(json.warning), /evidence counted twice: journal/);

  const distinct = combine(focused(['p1'], rat(4n, 5n), 'a'), focused(['p1'], rat(3n, 4n), 'b'));
  assert.equal(distinct.mass.warning, undefined);
  assert.deepEqual(distinct.mass.sources, ['a', 'b']);
});

test('audit2 M2/U4: fullwidth equations, date refusal and exact equation difference', () => {
  const shape = calcExpression('2+3＝?');
  assert.ok(shape);
  assert.equal(shape.expr, '2+3');
  const res = evaluateArithmeticExpr(shape);
  assert.equal(res.ok, true);
  assert.match(res.text, /5/);
  assert.equal(calcExpression('2024-01-15+3'), null);
  assert.equal(looksLikeCalc('2024-01-15+3'), false);

  const eqShape = calcExpression('1/3 = 0.3333333333');
  assert.ok(eqShape);
  const mismatch = evaluateArithmeticExpr(eqShape);
  assert.equal(mismatch.ok, false);
  assert.match(mismatch.text, /exact difference lhs − rhs = 1\/30000000000/);
  assert.match(mismatch.text, /\|difference\| = 1\/30000000000/);
});

test('audit2 M3/M6: canonicalKey distinguishes identical-source closures/symbols and glob cache keeps hot entries', () => {
  const make = () => () => 1;
  assert.notEqual(canonicalKey(make()), canonicalKey(make()));
  const a = Symbol('x');
  const b = Symbol('x');
  assert.notEqual(canonicalKey(a), canonicalKey(b));
  assert.equal(canonicalKey(a), canonicalKey(a));
  const hot = compiledGlob('src/**');
  assert.equal(nfaAccepts(hot, 'src/a.ts'), true);
  assert.equal(compiledGlob('src/**'), hot);
});

test('audit2 U3: stale hunk uses journal pre-image for deterministic three-way repair', () => {
  const dir = tempDir();
  try {
    writeFileSync(join(dir, 's.txt'), 'one\ntwo\nthree\n');
    assert.equal(applyOpsToDisk([updateOp('s.txt', 'three', 'THREE')], { root: dir }).errors.length, 0);
    writeFileSync(join(dir, 's.txt'), 'one\ntwo\nTHREE\n');
    const stale = applyOpsToDisk([{
      kind: 'update', path: 's.txt',
      hunks: [{ header: null, startOld: null, startNew: null, changes: [
        { type: 'del', text: 'one\ntwo' }, { type: 'add', text: 'new' },
      ] }],
    }], { root: dir });
    assert.equal(stale.errors.length, 0, JSON.stringify(stale.errors));
    assert.equal(readFileSync(join(dir, 's.txt'), 'utf8'), 'new\nTHREE\n');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
