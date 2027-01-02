import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createLru } from '../src/cache.js';
import { mergeThetaSketches, estimateThetaSketch, thetaSketch } from '../src/cardinality.js';
import { internFocal, keyOf, THETA, vacuous, focused, combine, plausibility } from '../src/belief.js';
import { inferJoint } from '../src/bayes.js';
import { parseAny } from '../src/diff-parser.js';
import { analyzeFailure } from '../src/feedback.js';
import { geminiToChat } from '../src/gemini.js';
import { reduceGroupoidPlan } from '../src/groupoid.js';
import { clopperPearsonInterval } from '../src/clopper.js';
import { exactBinomialTest } from '../src/exact-stats.js';
import { bestSplit } from '../src/growth.js';
import { rat, formatRational } from '../src/posterior.js';
import { appendDialogueEvent, dialogueState, resetDialogue } from '../src/dialogue.js';
import { parseSemantic } from '../src/semantic.js';
import { applyOpsToDisk } from '../src/apply.js';

test('D1: theta stays universal after focal registry eviction', () => {
  for (let i = 0; i < 8300; i += 1) internFocal(keyOf([`id-${i}`]));
  const t = internFocal(THETA);
  assert.equal(t.ids.length, 0);
  assert.equal(t.key, THETA);
  const combined = combine(focused(['x'], rat(1n, 2n)), vacuous());
  assert.equal(combined.conflict.num, 0n);
  assert.equal(plausibility(combined.mass, 'x').num, 1n);
});

test('D2: inferJoint refuses factor-less query expansion over the budget', () => {
  const variables = [{ name: 'anchor', values: ['a', 'b'] }];
  for (let i = 0; i < 20; i += 1) variables.push({ name: `q${i}`, values: ['0', '1'] });
  const model = {
    variables,
    factors: [{ scope: ['anchor'], table: { a: '1/2', b: '1/2' } }],
  };
  const query = variables.slice(1).map((v) => v.name);
  const out = inferJoint(model, query, {}, { budget: 1024n });
  assert.equal(out.ok, false);
  assert.match(out.reason || '', /bounded exact inference refused/);
});

test('F2: TinyLFU does not freeze after hot traffic', () => {
  const lru = createLru<number>(8);
  for (let i = 0; i < 16; i += 1) lru.set(`hot${i}`, i);
  for (let round = 0; round < 1000; round += 1) {
    for (let i = 0; i < 16; i += 1) lru.get(`hot${i}`);
  }
  let admitted = 0;
  for (let i = 0; i < 100; i += 1) {
    lru.set(`new${i}`, i);
    if (lru.get(`new${i}`) === i) admitted += 1;
  }
  assert.ok(admitted > 0, 'at least one novel key must be admitted');
});

test('F3: merging a full KMV sketch never resurrects exact', () => {
  const items = Array.from({ length: 1000 }, (_, i) => `item-${i}`);
  const full = thetaSketch(items, 4, 'seed');
  const merged = mergeThetaSketches(full, thetaSketch([], 4, 'seed'), 4);
  assert.ok(merged);
  const est = estimateThetaSketch(merged!);
  assert.equal(est.exact, false);
  assert.ok(est.estimateNumber >= 4);
});

test('F5: update and its reverse cancel in the free groupoid', () => {
  const update = {
    kind: 'update' as const,
    path: 'src/a.ts',
    hunks: [{ changes: [{ type: 'del' as const, text: 'a' }, { type: 'add' as const, text: 'b' }], header: null, startOld: null, startNew: null }],
  };
  const reverse = {
    kind: 'update' as const,
    path: 'src/a.ts',
    hunks: [{ changes: [{ type: 'add' as const, text: 'a' }, { type: 'del' as const, text: 'b' }], header: null, startOld: null, startNew: null }],
  };
  const reduced = reduceGroupoidPlan([update, reverse]);
  assert.equal(reduced.ops.length, 0);
  assert.equal(reduced.cancelled, 1);
});

test('F7: add-file content containing @@ does not crash parsing', () => {
  const parsed = parseAny('*** Begin Patch\n*** Add File: fixture.txt\n+@@ -1 +1 @@\n*** End Patch\n');
  assert.equal(parsed.ops.length, 1);
  assert.equal(parsed.ops[0]!.kind, 'add');
});

test('F8: unknown read capability fails closed', () => {
  const action = analyzeFailure({ reason: 'not_found', content: 'Error: oldString not found in file' });
  assert.equal(action.action, 'none');
  assert.equal(action.tried, false);
  assert.match(action.rationale, /did not declare a usable read capability/);
});

test('F9: Gemini response ids bind to matching calls and orphans get a separate namespace', () => {
  const chat = geminiToChat({
    contents: [
      { role: 'model', parts: [
        { functionCall: { name: 'read', args: { path: 'a' } } },
        { functionCall: { name: 'read', args: { path: 'b' } } },
      ] },
      { role: 'user', parts: [
        { functionResponse: { name: 'read', id: 'gemini_call_1', response: { output: 'B' } } },
        { functionResponse: { name: 'read', id: 'gemini_call_0', response: { output: 'A' } } },
      ] },
    ],
  });
  const toolMessages = chat.messages.filter((m: { role?: string; content?: unknown }) => m.role === 'tool');
  assert.equal(toolMessages.find((m: { content?: unknown }) => m.content === 'A')?.tool_call_id, 'gemini_call_0');
  assert.equal(toolMessages.find((m: { content?: unknown }) => m.content === 'B')?.tool_call_id, 'gemini_call_1');
  const orphan = geminiToChat({
    contents: [{ role: 'user', parts: [{ functionResponse: { name: 'read', response: { output: 'X' } } }] }],
  });
  assert.match(orphan.messages[0].tool_call_id, /^gemini_orphan_/);
});

test('F11/F15/F16/F17: dialogue turns survive truncation, alpha is strict, gains and p-values stay exact', () => {
  resetDialogue();
  const frame = parseSemantic('read a.ts');
  for (let i = 0; i < 70; i += 1) {
    appendDialogueEvent('s', {
      input: `read ${i}`, frame,
      decision: { mode: 'tools', format: 'read', intent: 'read-file', ops: 1, targets: [], outcome: 'ok' },
    });
  }
  const state = dialogueState('s');
  assert.equal(state.turn, 70);
  assert.equal(state.counts['read-file'], 70);
  const interval = clopperPearsonInterval(3, 10, '1/1');
  assert.equal(formatRational(interval.alpha), '0.05');
  const bin = exactBinomialTest(9, 10, 1n, 2n);
  assert.equal(bin.ok, true);
  if (bin.ok) assert.equal(bin.pValue.text, '11/512');
  const cands = [
    { id: 'a', weight: rat(1n, 2n), window: ['x'] },
    { id: 'b', weight: rat(1n, 2n), window: ['y'] },
  ];
  const split = bestSplit(cands, 0);
  assert.equal(split.text, 'x');
  assert.equal(formatRational(split.gain), '0.5');
});

test('P4: mixed line endings are preserved through edits via the terminator vector', () => {
  const root = mkdtempSync(join(tmpdir(), 'thaum-mixed-eol-'));
  try {
    const file = join(root, 'a.txt');
    writeFileSync(file, 'one\r\ntwo\nthree\r\nfour\n');
    const out = applyOpsToDisk([{
      kind: 'update', path: 'a.txt',
      hunks: [{ changes: [{ type: 'del', text: 'two' }, { type: 'add', text: 'TWO' }], header: null, startOld: null, startNew: null }],
    }], { root });
    assert.equal(out.applied, 1);
    assert.deepEqual(out.errors, []);
    // Surviving lines and the replaced line keep their exact terminators.
    assert.equal(readFileSync(file, 'utf8'), 'one\r\nTWO\nthree\r\nfour\n');

    const edited = applyOpsToDisk([{
      kind: 'update', path: 'a.txt',
      hunks: [{ changes: [{ type: 'del', text: 'one' }, { type: 'add', text: 'ONE' }], header: null, startOld: null, startNew: null }],
    }], { root });
    assert.equal(edited.applied, 1);
    assert.equal(readFileSync(file, 'utf8'), 'ONE\r\nTWO\nthree\r\nfour\n');

    // Inserted lines use the dominant EOL (CRLF wins 2:2 tie over LF by profile
    // rule? profile picks LF on tie; assert untouched lines remain exact).
    const inserted = applyOpsToDisk([{
      kind: 'update', path: 'a.txt',
      hunks: [{ changes: [{ type: 'del', text: 'three' }, { type: 'add', text: 'THREE' }, { type: 'add', text: 'five' }], header: null, startOld: null, startNew: null }],
    }], { root });
    assert.equal(inserted.applied, 1);
    assert.equal(readFileSync(file, 'utf8'), 'ONE\r\nTWO\nTHREE\r\nfive\r\nfour\n');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
