// Regression tests for the consolidated code-review remediation pass.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, readFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';

import { canonicalJson } from '../src/canonical.js';
import { alignmentPosterior } from '../src/alignment.js';
import { combine, decide, focused } from '../src/belief.js';
import { rat, formatRational } from '../src/posterior.js';
import { unknown, verify, contradict, canTransitionClaim } from '../src/claim.js';
import { thetaSketch, mergeThetaSketches, estimateThetaSketch } from '../src/cardinality.js';
import { ClassicalConditioning } from '../src/behavior.js';
import { applyOpsToDisk } from '../src/apply.js';
import { parseAny, hunkOld } from '../src/diff-parser.js';
import { betaBinomialMarginal } from '../src/expert.js';
import { clopperPearsonInterval } from '../src/clopper.js';
import { recordLearningRule, exportLearningBundle, importLearningBundle } from '../src/adaptation.js';
import { explainDrift } from '../src/drift.js';
import { classifyFileRole } from '../src/file-role.js';
import { analyzeApiImpact } from '../src/api-impact.js';
import type { Op } from '../src/types.js';

const tmp = (prefix: string): string => mkdtempSync(join(tmpdir(), prefix));

test('alignment relative-cost posterior stays sharp when minCost exceeds the old 60 cap', () => {
  const oldLines = Array.from({ length: 30 }, (_, i) => `const value_${i} = compute(${i});`);
  const fileText = oldLines.map((line, i) => line.replace('const', 'let').replace(String(i), String(i + 100))).join('\n');
  const result = alignmentPosterior(fileText, oldLines.join('\n'), { maxStarts: 64 });
  assert.ok(result.best && result.best.cost > 60n, `expected high cost, got ${String(result.best?.cost)}`);
  const minCost = result.candidates.reduce((m, c) => (c.cost < m ? c.cost : m), result.candidates[0]!.cost);
  assert.ok(minCost > 60n);
  for (const c of result.candidates) {
    assert.equal(c.weight.num, 1n);
    assert.equal(c.weight.den, 1n << (c.cost - minCost), 'weight must use relative cost, not absolute cap');
  }
  assert.ok(result.pBest.num > 0n);
});

test('belief cumulative conflict is diagnostic only; the last combination gates decisions', () => {
  const mass = { ...focused(['p1'], rat(9n, 10n)), conflict: rat(2n, 1n), lastConflict: rat(1n, 5n) };
  const accepted = decide(mass, { minBelief: rat(1n, 2n), maxConflict: rat(1n, 2n) });
  assert.equal(accepted.claim.status, 'proven');
  assert.equal(accepted.top, 'p1');
  assert.equal(`${accepted.conflict.num}/${accepted.conflict.den}`, '2/1');
  assert.equal(`${accepted.lastConflict!.num}/${accepted.lastConflict!.den}`, '1/5');
  const blocked = decide({ ...mass, lastConflict: rat(3n, 4n) }, { minBelief: rat(1n, 2n), maxConflict: rat(1n, 2n) });
  assert.equal(blocked.claim.status, 'unknown');
  assert.equal(blocked.top, null);
  const combined = combine(focused(['a'], rat(3n, 4n)), focused(['b'], rat(3n, 4n)));
  assert.equal(`${combined.pairwiseK.num}/${combined.pairwiseK.den}`, '9/16');
  assert.equal(`${combined.mass.lastConflict!.num}/${combined.mass.lastConflict!.den}`, '9/16');
  assert.equal(`${combined.mass.conflict.num}/${combined.mass.conflict.den}`, '9/16');
});

test('claim lattice refuses to launder a contradicted claim into proven', () => {
  const base = unknown<string>('pending');
  const refuted = contradict(base, 'counterexample found');
  assert.equal(refuted.status, 'contradicted');
  const retried = verify(refuted, { ok: true, reason: 'later check passed' });
  assert.equal(retried.status, 'contradicted');
  assert.match(retried.reason || '', /promotion refused/i);
  assert.equal(canTransitionClaim('contradicted', 'proven'), false);
  assert.equal(canTransitionClaim('invalidated', 'proven'), true);
});

test('canonical JSON tags are injective against NUL-prefixed strings', () => {
  assert.notEqual(canonicalJson(5n), canonicalJson('\u0000bigint:5'));
  assert.notEqual(canonicalJson(Number.NaN), canonicalJson('\u0000nonfinite:NaN'));
  assert.equal(canonicalJson('\u0000bigint:5'), JSON.stringify('\u0000s\u0000bigint:5'));
  assert.equal(canonicalJson({ b: 1, a: 2 }), '{"a":2,"b":1}');
});

test('theta sketch merge fails closed across seeds and uses retained hashes for KMV', () => {
  const a = thetaSketch(['a', 'b', 'c'], 16, 'seed-1');
  const b = thetaSketch(['c', 'd'], 16, 'seed-2');
  assert.equal(mergeThetaSketches(a, b), null);
  const same = mergeThetaSketches(a, thetaSketch(['c', 'd'], 16, 'seed-1'), 16);
  assert.ok(same);
  const fullA = thetaSketch(Array.from({ length: 40 }, (_, i) => `a${i}`), 16, 's');
  const fullB = thetaSketch(['a0', 'a1', 'a2'], 32, 's');
  const mixed = mergeThetaSketches(fullA, fullB, 32);
  assert.ok(mixed);
  assert.equal(mixed!.hashes.length <= 32, true);
  const est = estimateThetaSketch(mixed!);
  assert.equal(est.effectiveK, Math.max(1, mixed!.hashes.length));
  if (mixed!.hashes.length <= 32) {
    // set.size <= kk means exact (no eviction occurred).
    assert.equal(est.exact, true);
  }
});

test('behavior compound predictions deduplicate CS and zero-trial prediction matches predict', () => {
  const model = new ClassicalConditioning();
  model.condition(['A'], 'US', { alpha: '1/2', beta: '1/2', lambda: '1/1' }, 1);
  const one = model.predict(['A'], 'US');
  const dup = model.predict(['A', 'A'], 'US');
  assert.equal(formatRational(dup), formatRational(one));
  const zero = model.condition(['A', 'A'], 'US', {}, 0);
  assert.equal(formatRational(zero.prediction), formatRational(model.predict(['A'], 'US')));
});

test('apply reports byte-identical add retries and journaled delete retries as already applied', () => {
  const root = tmp('thaum-review-apply-');
  try {
    const add: Op[] = [{ kind: 'add', path: 'note.txt', content: 'hello\n' }];
    const first = applyOpsToDisk(add, { root });
    assert.equal(first.errors.length, 0);
    const second = applyOpsToDisk(add, { root });
    assert.equal(second.errors.length, 0, second.errors.join('; '));
    assert.ok(second.results.some((r) => r.action === 'already-applied'));
    const del: Op[] = [{ kind: 'delete', path: 'note.txt' }];
    const third = applyOpsToDisk(del, { root });
    assert.equal(third.errors.length, 0);
    const fourth = applyOpsToDisk(del, { root });
    assert.equal(fourth.errors.length, 0, fourth.errors.join('; '));
    assert.ok(fourth.results.some((r) => r.action === 'already-applied'));
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('apply preserves lone-CR line endings', () => {
  const root = tmp('thaum-review-cr-');
  try {
    writeFileSync(join(root, 'cr.txt'), 'a\rb\r');
    const op: Op = {
      kind: 'update', path: 'cr.txt',
      hunks: [{ header: null, startOld: 1, startNew: 1, changes: [{ type: 'del', text: 'a' }, { type: 'add', text: 'x' }] }],
    };
    const result = applyOpsToDisk([op], { root });
    assert.equal(result.errors.length, 0, result.errors.join('; '));
    assert.equal(readFileSync(join(root, 'cr.txt'), 'utf8'), 'x\rb\r');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('SEARCH/REPLACE keeps bare Python/YAML ellipsis as real content', () => {
  const patch = [
    '<<<<<<< SEARCH',
    'def f():',
    '    ...',
    '=======',
    'def f():',
    '    return 1',
    '>>>>>>> REPLACE',
  ].join('\n');
  const res = parseAny(patch);
  assert.equal(res.ops.length, 1);
  assert.equal(res.ops[0]!.kind, 'update');
  if (res.ops[0]!.kind === 'update') {
    assert.equal(hunkOld(res.ops[0]!.hunks[0]!), 'def f():\n    ...');
  }
});

test('expert beta-binomial identity stays exact and over-cap experts degrade to null', () => {
  const m = betaBinomialMarginal(2, 1)!;
  assert.equal(`${m.num}/${m.den}`, '1/12');
  const z = betaBinomialMarginal(0, 0)!;
  assert.equal(`${z.num}/${z.den}`, '1/1');
  assert.equal(betaBinomialMarginal(3000, 2000), null);
});

test('dyadic Clopper-Pearson keeps certified enclosures and exact width', () => {
  const interval = clopperPearsonInterval(25, 50, rat(1n, 20n), 24);
  assert.equal(interval.exact, true);
  assert.equal(interval.lowEnclosure.lo.den <= 1n << 24n, true);
  assert.ok(interval.low < interval.high);
  assert.ok(interval.lowEnclosure.lo.num * interval.lowEnclosure.hi.den
    <= interval.lowEnclosure.hi.num * interval.lowEnclosure.lo.den);
});

test('file-role reads only a header and classifies .map as generated', () => {
  const root = tmp('thaum-review-role-');
  try {
    writeFileSync(join(root, 'app.js.map'), '{"version":3}\n');
    const role = classifyFileRole('app.js.map', { root });
    assert.equal(role.value?.role, 'generated');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('signed bundle rejects fingerprint mismatch and invalid rule actions', () => {
  const root = tmp('thaum-review-adapt-');
  const other = tmp('thaum-review-adapt2-');
  try {
    assert.throws(() => recordLearningRule(root, {
      when: { lang: 'ts' }, then: { maxContext: 1e9 }, evidence: ['ev'], reason: 'test',
    }), /maxContext/);
    const bundle = exportLearningBundle(root, {}, 1767225600000);
    const badFp = { ...bundle, fingerprint: '0000000000000000' };
    const rejected = importLearningBundle(other, badFp);
    assert.equal(rejected.ok, false);
    assert.ok(rejected.errors.some((e) => /fingerprint/.test(e)));
  } finally {
    rmSync(root, { recursive: true, force: true });
    rmSync(other, { recursive: true, force: true });
  }
});

test('drift fast path and api-impact deterministic sorting behave as contracts state', () => {
  const same = explainDrift('const a = 1;', 'const a = 1;', 'a.ts');
  assert.equal(same.ratio, 1);
  assert.deepEqual(same.edits, []);
  const root = tmp('thaum-review-api-');
  try {
    writeFileSync(join(root, 'lib.ts'), 'export function greet(name: string) {\n  return name;\n}\n');
    writeFileSync(join(root, 'app.ts'), 'import { greet } from "./lib";\ngreet("x");\n');
    const op: Op = {
      kind: 'update', path: 'lib.ts',
      hunks: [{
        header: null, startOld: 1, startNew: 1,
        changes: [{ type: 'del', text: 'export function greet(name: string) {' }, { type: 'add', text: 'export function greet(name: string, loud: boolean) {' }],
      }],
    };
    const report = analyzeApiImpact([op], { root });
    assert.ok(report.changes.length >= 1);
    assert.ok(report.changes.some((c) => c.kind === 'signature-changed'));
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
