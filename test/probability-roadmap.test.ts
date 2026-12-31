// Focused regressions for the probability/estimation roadmap: deterministic
// posteriors, calibrated feedback, information-gain ranking, noisy-channel
// alignment, VoI effort, MDL rule ranking, graph-ranked impact, LSH hints and
// TinyLFU admission.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

import {
  entropyBits, informationGainBits, wilsonInterval, wilsonLower, binomialTail,
  compressionGainBits, distributionFromCounts, rat,
} from '../src/stats.js';
import {
  estimated, isKnown, isPass, isEstimated, conjoin, verify, invalidate,
  proven,
} from '../src/claim.js';
import { reviewOps, reviewText } from '../src/review.js';
import { rankedRepairStrategies, recordCase } from '../src/cases.js';
import { candidateEntropyBits } from '../src/resolve.js';
import { alignmentPosterior, lineEmissionCost, DEFAULT_ALIGNMENT_COSTS } from '../src/alignment.js';
import { anchorOps } from '../src/anchors.js';
import { parseAny } from '../src/diff-parser.js';
import { buildCertificates, verifyCertificate } from '../src/certificate.js';
import { preflightVoi, effortBudget } from '../src/voi.js';
import { remember, resetMemory, rejectedCountFor } from '../src/memory.js';
import { mineHistoryRules, paretoFrontier } from '../src/rule-induction.js';
import { analyzeApiImpact } from '../src/api-impact.js';
import { similarityScore, lshBands } from '../src/similarity.js';
import { applyOpsToDisk } from '../src/apply.js';
import { createLru } from '../src/cache.js';
import type { Op } from '../src/types.js';

const tempRoot = () => mkdtempSync(join(tmpdir(), 'thaum-probability-'));

test('exact statistics primitives agree with their definitions', () => {
  assert.equal(entropyBits(distributionFromCounts([1, 1])), 1);
  assert.equal(entropyBits(distributionFromCounts([1, 0])), 0);
  const prior = distributionFromCounts([1, 1]);
  assert.equal(informationGainBits(prior, [[0], [1]]), 1);
  const interval = wilsonInterval(8, 10);
  assert.ok(interval.low > 0 && interval.low < 0.8 && interval.high > 0.8 && interval.high <= 1);
  assert.ok(wilsonLower(8, 10) < 0.8);
  assert.deepEqual(binomialTail(2, 2), rat(1n, 4n));
  const mdl = compressionGainBits({ trainExamples: 3, matchBytes: 6, replaceBytes: 4, patternBytes: 8 });
  assert.equal(mdl.gainBits, 3 * 48 - (8 + 4) * 8);
});

test('estimated claims carry evidence but never become known or passing', () => {
  const ev: [{ kind: string; id: string; note: string }] = [{ kind: 'ledger', id: 'feedback-1', note: '12 ok / 2 bad' }];
  const est = estimated(true, ev);
  assert.equal(est.status, 'estimated');
  assert.equal(isEstimated(est), true);
  assert.equal(isKnown(est), false);
  assert.equal(isPass(est), false);
  assert.equal(estimated(1, []).status, 'unknown');
  const combined = conjoin([proven(true, ev), est]);
  assert.equal(combined.status, 'estimated');
  assert.equal(isPass(combined), false);
  assert.equal(verify(est, { ok: true, evidence: [{ kind: 'check', id: 'recomputed' }] }).status, 'proven');
  assert.equal(invalidate(est, 'ledger changed').status, 'invalidated');
});

test('review findings calibrate from feedback rows and report P(real problem)', () => {
  const root = tempRoot();
  mkdirSync(join(root, '.thaum'), { recursive: true });
  const rows = [
    ...Array.from({ length: 2 }, (_, i) => ({ name: 'feedback', tags: { ok: 'ok', reason: 'unbalanced-brackets', seq: i } })),
    { name: 'feedback', tags: { ok: 'bad', reason: 'unbalanced-brackets' } },
  ];
  writeFileSync(join(root, '.thaum', 'metrics.jsonl'), `${rows.map((r) => JSON.stringify(r)).join('\n')}\n`);
  const op: Op = {
    kind: 'update', path: 'src/a.ts', hunks: [{
      header: null, startOld: 1, startNew: 1,
      changes: [{ type: 'del', text: 'function a() {' }, { type: 'add', text: 'function a()' }],
    }],
  };
  const report = reviewOps([op], { root });
  const issue = report.issues.find((i) => i.code === 'unbalanced-brackets');
  assert.ok(issue?.calibration);
  assert.equal(issue!.calibration!.samples, 3);
  assert.equal(issue!.calibration!.p, '3/5');
  assert.equal(issue!.calibration!.probability, 0.6);
  assert.match(reviewText(report), /P\(real problem\)=0\.60 n=3/);
});

test('repair strategies are ranked by Beta posterior from cases and ledger', () => {
  const root = tempRoot();
  recordCase(root, {
    kind: 'edit', reason: 'not_found', action: 'reread', steps: ['read-current-bytes'],
    context: { lang: 'ts' }, evidence: ['case:1'],
  });
  recordCase(root, {
    kind: 'edit', reason: 'not_found', action: 'ask', steps: ['ask'],
    context: { lang: 'ts' }, negative: true, evidence: ['case:neg'],
  });
  const ranked = rankedRepairStrategies(root, { kind: 'edit', reason: 'not_found', context: { lang: 'ts' } });
  assert.ok(ranked.length >= 2);
  assert.equal(ranked[0]!.action, 'reread');
  assert.equal(ranked[0]!.successes, 1);
  assert.match(ranked[0]!.explanation, /1 success\(es\) out of 1 trial/);
  const ask = ranked.find((r) => r.action === 'ask');
  assert.ok(ask && ask.failures === 1 && ask.probability < ranked[0]!.probability);
});

test('candidate entropy is derived from tier weights', () => {
  assert.equal(candidateEntropyBits([{ path: 'a.ts', tier: 'exact' }, { path: 'b.ts', tier: 'exact' }]), 1);
  assert.equal(candidateEntropyBits([{ path: 'a.ts', tier: 'exact' }]), 0);
  assert.ok(candidateEntropyBits([{ path: 'a.ts', tier: 'exact' }, { path: 'b.ts', tier: 'loose' }]) > 0);
});

test('noisy-channel alignment returns exact posteriors and proof metadata', () => {
  const exact = alignmentPosterior('const a = 1;\nconst b = 2;\nconst c = 3;\n', 'const b = 2;');
  assert.equal(exact.best?.start, 1);
  assert.equal(exact.unique, true);
  assert.ok(exact.probability > 0.98);
  const ambiguous = alignmentPosterior('x\na+b\na+b\n', 'a+b');
  assert.equal(ambiguous.candidates.length >= 2, true);
  assert.equal(ambiguous.unique, false);
  assert.equal(lineEmissionCost('  x', 'x', DEFAULT_ALIGNMENT_COSTS), DEFAULT_ALIGNMENT_COSTS.indent);
  assert.ok(lineEmissionCost('const foo = 1;', 'let bar = 2;') > lineEmissionCost('  x', 'x'));

  const { ops } = parseAny('--- a/x.js\n+++ b/x.js\n@@ -1,2 +1,2 @@\n const a = 1;\n-const b = 2;\n+const b = 3;\n');
  const anchored = anchorOps(ops, new Map([['x.js', ['const a = 1;\nconst b = 2;\nconst c = 3;']]]));
  const firstOp = anchored.ops[0] as Extract<Op, { kind: 'update' }>;
  const receipt = firstOp.hunks[0]!.receipt!;
  assert.match(String(receipt.probability), /^\d+\/\d+$/);
  const cert = buildCertificates(anchored.ops)[0]!;
  assert.match(String(cert.hunks[0]!.anchor?.probability), /^\d+\/\d+$/);
  assert.equal(verifyCertificate(cert).ok, true);
});

test('VoI pre-read uses path rejection counts and effort budget reads the ledger', () => {
  resetMemory();
  const session = 'voi-session';
  remember({ kind: 'note', key: 'rejected:src/a.ts', text: 'rejected', path: 'src/a.ts', session });
  remember({ kind: 'note', key: 'rejected:src/a.ts', text: 'rejected again', path: 'src/a.ts', session });
  assert.equal(rejectedCountFor(session, 'src/a.ts'), 2);
  const decision = preflightVoi('src/a.ts', session);
  assert.equal(decision.rejections, 2);
  assert.equal(decision.pFailure.num, 3n);
  assert.equal(decision.pFailure.den, 4n);
  assert.equal(decision.shouldRead, true);
  assert.equal(decision.valueOfInformation.num, 2n);
  const none = preflightVoi('src/never.ts', session);
  assert.equal(none.rejections, 0);
  assert.equal(none.shouldRead, false);

  const root = tempRoot();
  mkdirSync(join(root, '.thaum'), { recursive: true });
  writeFileSync(join(root, '.thaum', 'metrics.jsonl'), [
    { name: 'response', tags: { format: 'verify-repair' } },
    { name: 'response', tags: { format: 'verified' } },
    { name: 'anchor', tags: { tier: 'exact', outcome: 'unique' } },
  ].map((r) => JSON.stringify(r)).join('\n'));
  const budget = effortBudget(root);
  assert.equal(budget.verify.trials, 2);
  assert.equal(budget.verify.changed, 1);
  assert.equal(budget.verify.rate, 0.5);
});

test('rule induction carries MDL gain and held-out p-value and keeps a Pareto frontier', () => {
  const mined = mineHistoryRules('/nonexistent-root', {
    samples: [
      { before: 'const foo = 1;', after: 'const bar = 1;', source: 'c1' },
      { before: 'let x = foo + 2;', after: 'let x = bar + 2;', source: 'c1' },
      { before: 'return foo;', after: 'return bar;', source: 'c2' },
    ],
  });
  assert.equal(mined.candidates.length, 1);
  const comp = mined.candidates[0]!.compression!;
  assert.equal(comp.source, 'mdl');
  assert.equal(typeof comp.gainBits, 'number');
  assert.equal(comp.heldOutPValue, '1/2');
  assert.equal(comp.pValue, 0.5);
  const frontier = paretoFrontier([
    { id: 'a', compression: { gainBits: 10, pValue: 0.5 } },
    { id: 'b', compression: { gainBits: 5, pValue: 0.5 } },
    { id: 'c', compression: { gainBits: 8, pValue: 0.25 } },
  ]);
  assert.deepEqual(frontier.map((x) => x.id), ['a', 'c']);
});

test('API impact call sites carry graph ranking metadata', () => {
  const root = tempRoot();
  const files: Record<string, string> = {
    'src/util.ts': 'export function greet(name: string): string {\n  return "hi " + name;\n}\n',
    'src/app.ts': 'import { greet } from "./util";\nexport function main() {\n  return greet("world");\n}\n',
    'src/leaf.ts': 'import { greet } from "./util";\nexport function leaf() {\n  return greet("leaf");\n}\n',
    'src/top.ts': 'import { leaf } from "./leaf";\nexport function top() {\n  return leaf();\n}\n',
  };
  for (const [rel, content] of Object.entries(files)) {
    const full = join(root, rel);
    mkdirSync(dirname(full), { recursive: true });
    writeFileSync(full, content);
  }
  const diff = [
    '--- a/src/util.ts',
    '+++ b/src/util.ts',
    '@@ -1,3 +1,3 @@',
    '-export function greet(name: string): string {',
    '+export function greet(name: string, excited: boolean): string {',
    '   return "hi " + name;',
    ' }',
  ].join('\n');
  const report = analyzeApiImpact(parseAny(diff).ops, { root });
  const change = report.changes[0]!;
  assert.equal(change.callSites.length, 2);
  assert.ok(change.callSites.every((s) => typeof s.impactScore === 'number' && typeof s.rankReason === 'string'));
  assert.ok((change.callSites[0]!.impactScore ?? 0) >= (change.callSites[1]!.impactScore ?? 0));
});

test('LSH similarity is a hint only and never changes exact idempotency', () => {
  const a = 'const alpha = 1;\nconst beta = 2;\nconst gamma = 3;\n';
  const b = 'const alpha = 1;\nconst beta = 9;\nconst gamma = 3;\n';
  assert.ok(similarityScore(a, b) > 0.5);
  assert.deepEqual(lshBands(a), lshBands(a));
  const root = tempRoot();
  const first = applyOpsToDisk([{ kind: 'write', path: 'a.js', content: a }], { root });
  assert.deepEqual(first.errors, []);
  const near = applyOpsToDisk([{ kind: 'write', path: 'a.js', content: b }], { root });
  assert.deepEqual(near.errors, []);
  assert.equal(near.idempotent, undefined);
  assert.ok(Array.isArray(near.nearDuplicateHints) && near.nearDuplicateHints!.length === 1);
  assert.equal(near.nearDuplicateHints![0]!.source, 'lsh-hint');
  const exact = applyOpsToDisk([{ kind: 'write', path: 'a.js', content: b }], { root });
  assert.equal(exact.idempotent, true, 'exact replay still wins and writes nothing');
});

test('TinyLFU admission keeps hot entries and evicts cold victims', () => {
  const lru = createLru<number>(2);
  lru.set('a', 1);
  lru.set('b', 2);
  assert.equal(lru.get('a'), 1);
  assert.equal(lru.get('a'), 1);
  lru.set('c', 3);
  assert.equal(lru.get('b'), undefined);
  assert.equal(lru.get('a'), 1);
  assert.equal(lru.get('c'), 3);
  assert.equal(lru.size, 2);
});
