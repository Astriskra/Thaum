// Strengthened deterministic learning: exact expert advice, conformal/Venn-Abers
// calibration, decision-list strategy rules and their runtime/proposal wiring.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync, readFileSync, appendFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  weightedMajority, updateWeightedMajority, hedgeUpdate, betaBinomialMarginal,
  expertPosterior, posteriorMeanWeights, ExpertTracker,
} from '../src/expert.js';
import {
  conformalPValue, conformalQuantile, conformalSet, binaryFailureConformal,
  isotonicFit, vennAbers, ConformalTracker,
} from '../src/conformal.js';
import {
  learnBinaryDecisionList, learnStrategyRules, predictDecisionList,
  evaluateStrategyRules, recordStrategyRule, strategyRules,
  type LedgerExample,
} from '../src/decision-list.js';
import { rat } from '../src/posterior.js';
import { recordVerdicts, recordFeedback, reset as resetMetrics, readMetrics } from '../src/metrics.js';
import { propose, accept } from '../src/learn.js';
import { rankedRepairStrategies, resolveNegativeCase } from '../src/cases.js';
import { reviewOps } from '../src/review.js';
import { auditJournal } from '../src/apply.js';
import { readLearning, auditLearning } from '../src/learn-store.js';

const tempRoot = (): string => mkdtempSync(join(tmpdir(), 'thaum-learn-plus-'));
const frac = (r: { num: bigint; den: bigint }): string => `${r.num}/${r.den}`;

test('exact expert advice: weighted majority, Hedge, Beta-Binomial posterior and tracker', () => {
  const weights = { a: rat(1n, 1n), b: rat(1n, 1n), c: rat(1n, 1n) };
  const vote = weightedMajority(weights, { a: 1, b: 0, c: true });
  assert.equal(vote.prediction, 1);
  assert.equal(frac(vote.weightFor1), '2/1');
  assert.equal(frac(vote.weightFor0), '1/1');
  assert.equal(vote.tie, false);
  const tie = weightedMajority({ a: rat(1n, 1n), b: rat(1n, 1n) }, { a: 1, b: 0 });
  assert.equal(tie.tie, true);
  assert.equal(tie.prediction, 0);

  const updated = updateWeightedMajority(weights, { a: 1, b: 0, c: 1 }, 1, rat(1n, 2n));
  assert.equal(frac(updated.a!), '1/1');
  assert.equal(frac(updated.b!), '1/2');
  assert.equal(frac(updated.c!), '1/1');

  const hedged = hedgeUpdate({ a: rat(1n, 1n), b: rat(1n, 1n) }, { a: rat(0n, 1n), b: rat(1n, 1n) }, rat(1n, 2n));
  assert.equal(frac(hedged.a!), '1/1');
  assert.equal(frac(hedged.b!), '1/2');

  assert.equal(frac(betaBinomialMarginal(2, 0)!), '1/3');
  assert.equal(frac(betaBinomialMarginal(2, 1)!), '1/12');
  const post = expertPosterior({ A: { successes: 3, failures: 0 }, B: { successes: 1, failures: 2 } });
  assert.equal(post.length, 2);
  assert.equal(post[0]!.expert, 'A');
  assert.equal(frac(post[0]!.posterior), '3/4');
  assert.equal(frac(post[1]!.posterior), '1/4');

  const means = posteriorMeanWeights({ reread: { successes: 2, failures: 0 }, ask: { successes: 0, failures: 2 } });
  assert.equal(frac(means.rows[0]!.mean), '3/4');
  assert.equal(frac(means.rows[1]!.mean), '1/4');
  assert.equal(frac(means.weights.reread!), '3/4');
  assert.equal(frac(means.weights.ask!), '1/4');

  const tracker = new ExpertTracker(['a', 'b'], rat(1n, 2n));
  const first = tracker.observe({ a: 1, b: 0 }, 1);
  assert.equal(first.prediction, 0, 'equal initial weights tie to 0 deterministically');
  assert.equal(first.masterMistakes, 1);
  assert.equal(frac(first.weights.a!), '1/1');
  assert.equal(frac(first.weights.b!), '1/2');
  const snap = tracker.snapshot();
  const restored = ExpertTracker.fromSnapshot(JSON.parse(JSON.stringify(snap)));
  assert.deepEqual(restored.snapshot(), snap);
  const second = tracker.observe({ a: 0, b: 1 }, 1);
  assert.equal(second.prediction, 0);
  assert.equal(second.masterMistakes, 2);
  assert.equal(frac(second.weights.a!), '1/2');
  assert.equal(frac(second.weights.b!), '1/2');
});

test('exact conformal p-values, quantiles, Venn-Abers/PAVA and bounded tracker', () => {
  const cal = [rat(1n, 2n), rat(1n, 1n)];
  assert.equal(frac(conformalPValue(cal, rat(2n, 3n))), '2/3');
  assert.equal(frac(conformalPValue([], rat(1n, 2n))), '1/1');
  assert.equal(frac(conformalQuantile([rat(1n, 1n), rat(2n, 1n), rat(3n, 1n), rat(4n, 1n)], rat(1n, 4n))!), '4/1');
  assert.equal(conformalQuantile([rat(1n, 1n)], rat(1n, 20n)), null);
  assert.equal(conformalSet(cal, rat(1n, 2n), rat(1n, 5n)).included, true);
  assert.equal(frac(binaryFailureConformal(3, 1)), '2/5');

  const fit = isotonicFit([
    { x: rat(0n, 1n), y: rat(0n, 1n) },
    { x: rat(1n, 1n), y: rat(1n, 1n) },
    { x: rat(2n, 1n), y: rat(0n, 1n) },
  ]);
  // PAVA merges the last two points to 1/2.
  assert.equal(fit.blocks.length, 2);
  assert.equal(frac(fit.blocks[1]!.value), '1/2');
  assert.equal(frac(fit.predict(rat(2n, 1n))!), '1/2');

  const va = vennAbers([
    { score: rat(1n, 1n), label: 0 },
    { score: rat(1n, 1n), label: 1 },
  ], rat(1n, 1n));
  assert.equal(frac(va.lower), '1/3');
  assert.equal(frac(va.upper), '2/3');
  assert.equal(frac(va.p0), '1/3');
  assert.equal(frac(va.p1), '2/3');

  const tracker = new ConformalTracker(3);
  for (const s of [rat(1n, 1n), rat(2n, 1n), rat(3n, 1n), rat(4n, 1n)]) tracker.add(s);
  assert.equal(tracker.size, 3);
  assert.deepEqual(tracker.snapshot(), ['2/1', '3/1', '4/1']);
  assert.equal(frac(tracker.pValue(rat(2n, 1n))), '1/1');
});

test('exact decision-list learning is deterministic, bounded and fails closed', () => {
  const examples: LedgerExample[] = [
    { id: 'p1', features: { lang: 'ts', tier: 'collapsed' }, label: 'failed' },
    { id: 'p2', features: { lang: 'ts', tier: 'collapsed' }, label: 'failed' },
    { id: 'p3', features: { lang: 'ts', tier: 'collapsed' }, label: 'failed' },
    { id: 'n1', features: { lang: 'js', tier: 'collapsed' }, label: 'ok' },
    { id: 'n2', features: { lang: 'js', tier: 'collapsed' }, label: 'ok' },
    { id: 'n3', features: { lang: 'ts', tier: 'exact' }, label: 'ok' },
    { id: 'n4', features: { lang: 'ts', tier: 'exact' }, label: 'ok' },
  ];
  const learned = learnBinaryDecisionList(examples, {
    maxConditions: 2, minSupport: 2, minPrecision: rat(3n, 4n), minBayesFactor: rat(1n, 1n),
  });
  assert.equal(learned.ok, true);
  assert.equal(learned.rules.length, 1);
  const rule = learned.rules[0]!;
  assert.deepEqual(rule.when, { lang: 'ts', tier: 'collapsed' });
  assert.equal(rule.then, 'failed');
  assert.equal(frac(rule.precision), '1/1');
  assert.equal(frac(rule.bayesFactor), '343/108');
  assert.deepEqual(rule.evidence, ['p1', 'p2', 'p3']);
  assert.equal(learned.defaultLabel, 'ok');
  assert.equal(predictDecisionList(learned, { lang: 'ts', tier: 'collapsed' }), 'failed');
  assert.equal(predictDecisionList(learned, { lang: 'ts', tier: 'exact' }), 'ok');
  assert.deepEqual(learnBinaryDecisionList(examples, {
    maxConditions: 2, minSupport: 2, minPrecision: rat(3n, 4n), minBayesFactor: rat(1n, 1n),
  }), learned);
  const oneSided = learnBinaryDecisionList([
    { id: 'x', features: { lang: 'ts' }, label: 'ok' },
  ]);
  assert.equal(oneSided.ok, false);
  assert.match(oneSided.reason!, /both positive and negative/);

  // Regression: comparator must prefer the high-BF conjunction over a mixed one.
  const discriminating: LedgerExample[] = [
    ...['p1', 'p2', 'p3', 'p4'].map((id) => ({ id, features: { lang: 'ts', tier: 'collapsed' }, label: 'failed' })),
    ...['n1', 'n2', 'n3', 'n4'].map((id) => ({ id, features: { lang: 'js', tier: 'collapsed' }, label: 'ok' })),
  ];
  const picked = learnBinaryDecisionList(discriminating, {
    maxConditions: 1, minSupport: 2, minPrecision: rat(1n, 2n), minBayesFactor: rat(1n, 1n),
  });
  assert.equal(picked.rules.length, 1);
  assert.deepEqual(picked.rules[0]!.when, { lang: 'ts' });
  assert.equal(frac(picked.rules[0]!.bayesFactor), '16/5');

  // Regression: default label is the majority of *uncovered* examples, not
  // always the positive class.
  const uncovered: LedgerExample[] = [
    { id: 'u1', features: { lang: 'ts', tier: 'collapsed' }, label: 'failed' },
    { id: 'u2', features: { lang: 'ts', tier: 'collapsed' }, label: 'failed' },
    { id: 'u3', features: { lang: 'ts', tier: 'exact' }, label: 'failed' },
    ...['v1', 'v2', 'v3', 'v4'].map((id) => ({ id, features: { lang: 'js', tier: 'collapsed' }, label: 'ok' })),
    { id: 'v5', features: { lang: 'ts', tier: 'exact' }, label: 'ok' },
  ];
  const mixed = learnBinaryDecisionList(uncovered, {
    maxConditions: 1, minSupport: 2, minPrecision: rat(3n, 4n), minBayesFactor: rat(1n, 1n),
  });
  assert.equal(mixed.rules.length, 1);
  assert.equal(mixed.defaultLabel, 'ok');
  assert.equal(predictDecisionList(mixed, { lang: 'zz', tier: 'zz' }), 'ok');
});

test('strategy rules learn from strategy-tagged verdicts and rank repair strategies', () => {
  resetMetrics();
  const root = tempRoot();
  mkdirSync(join(root, 'src'), { recursive: true });
  writeFileSync(join(root, 'src', 'a.ts'), 'export const a = 1;\n');
  try {
    for (let i = 0; i < 30; i += 1) {
      recordVerdicts([{
        id: `ask_${i}`, verdict: 'ok', kind: 'edit', reason: 'not_found',
        path: `src/a${i}.ts`, lang: 'ts', tier: 'collapsed', strategy: 'ask',
      } as any], root, {}, { turn: `t_ask_${i}`, session: `s_ask_${i}` });
    }
    for (let i = 0; i < 30; i += 1) {
      recordVerdicts([{
        id: `ask_fail_${i}`, verdict: 'failed', kind: 'edit', reason: 'not_found',
        path: `src/b${i}.py`, lang: 'py', tier: 'collapsed', strategy: 'ask',
      } as any], root, {}, { turn: `t_ask_f_${i}`, session: `s_ask_f_${i}` });
    }
    for (let i = 0; i < 30; i += 1) {
      recordVerdicts([{
        id: `read_${i}`, verdict: 'failed', kind: 'edit', reason: 'not_found',
        path: `src/c${i}.ts`, lang: 'ts', tier: 'collapsed', strategy: 'reread',
      } as any], root, {}, { turn: `t_read_${i}`, session: `s_read_${i}` });
    }
    const rows = readMetrics(root);
    const learned = learnStrategyRules(rows, { minSupport: 2, maxConditions: 2, minPrecision: rat(3n, 4n), minBayesFactor: rat(1n, 1n) });
    assert.equal(learned.ok, true);
    const askRule = learned.rules.find((r) => r.action === 'ask');
    assert.ok(askRule, JSON.stringify(learned));
    assert.deepEqual(askRule!.when, { lang: 'js' });
    assert.equal(askRule!.precision, '1/1');
    assert.equal(askRule!.support, 30);
    assert.equal(askRule!.negatives, 0);

    const proposals = propose(root, { minEvidence: 2 });
    const strat = proposals.find((p) => p.kind === 'add-strategy-rule');
    assert.ok(strat, 'expected an add-strategy-rule proposal');
    assert.equal(strat!.proof.status, 'proven');
    assert.deepEqual(strat!.proof.checks.find((c) => c.name === 'strategy-precision')?.ok, true);
    assert.ok(strat!.proof.checks.some((c) => c.name === 'held-out-conformal' && c.ok));
    assert.ok(strat!.proof.checks.some((c) => c.name === 'bayes-factor'));
    assert.ok(strat!.proof.checks.some((c) => c.name === 'mdl' && c.ok));
    assert.equal(strat!.prediction.mode, 'observed');
    assert.equal(strat!.proof.checks.some((c) => c.name === 'conformal-failure-pvalue'), false);
    const signed = accept(root, strat!.id, { minEvidence: 2 });
    assert.ok(signed.txn);
    assert.equal(auditJournal(root).ok, true);
    assert.equal(auditLearning(root).ok, true);
    assert.ok(readLearning(root).some((r) => r.collection === 'strategy-rule'));
    assert.equal(strategyRules(root).some((r) => r.value.action === 'ask'), true);
    const evalHit = evaluateStrategyRules(root, { lang: 'js', tier: 'collapsed', kind: 'edit', reason: 'not_found' });
    assert.equal(evalHit.preferred?.action, 'ask');

    const ranked = rankedRepairStrategies(root, {
      kind: 'edit', reason: 'not_found', context: { lang: 'js', tier: 'collapsed' },
    });
    assert.equal(ranked[0]?.action, 'ask');
    assert.equal(ranked[0]?.strategyRuleChosen, true);
    assert.equal(ranked[0]?.strategyRule?.action, 'ask');
    assert.ok(ranked[0]?.expertWeight && ranked[0]?.conformalFailurePValue);

    const proposalCount = propose(root, { minEvidence: 2 }).filter((p) => p.kind === 'add-strategy-rule').length;
    assert.equal(proposalCount, 0, 'signed rule is not proposed again');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('review issue calibration exposes the exact conformal failure p-value', () => {
  resetMetrics();
  const root = tempRoot();
  try {
    recordFeedback('ok', 0, root, {}, { reason: 'crlf' });
    recordFeedback('bad', 0, root, {}, { reason: 'crlf' });
    recordFeedback('bad', 0, root, {}, { reason: 'crlf' });
    const report = reviewOps([{ kind: 'add', path: 'a.ts', content: 'x\r\n' }] as any, { root } as any);
    const crlf = report.issues.find((i) => i.code === 'crlf');
    assert.ok(crlf?.calibration);
    assert.equal(crlf!.calibration!.conformalFailurePValue, '3/4');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('review keeps severity ordering and scans context-bearing hunks for truncation', () => {
  const root = tempRoot();
  try {
    for (let i = 0; i < 4; i += 1) recordFeedback('ok', 0, root, {}, { reason: 'crlf' });
    recordFeedback('bad', 0, root, {}, { reason: 'crlf' });
    const report = reviewOps([
      { kind: 'add', path: 'a.ts', content: 'x\r\n' },
      { kind: 'update', path: 'b.ts', hunks: [{ header: null, startOld: 1, startNew: 1, changes: [{ type: 'add', text: 'y' }] }] },
    ] as any, { root } as any);
    const firstError = report.issues.findIndex((i) => i.level === 'error');
    const firstWarn = report.issues.findIndex((i) => i.level === 'warn');
    assert.ok(firstError >= 0 && firstWarn > firstError, 'errors sort before calibrated warnings');
    const scan = reviewOps([{
      kind: 'update', path: 'c.js', hunks: [{
        header: null, startOld: 1, startNew: 1,
        changes: [
          { type: 'ctx', text: 'const x = 1;' },
          { type: 'del', text: 'if (x) {' },
          { type: 'add', text: 'if (x)' },
        ],
      }],
    }] as any, {});
    assert.ok(scan.issues.some((i) => i.code === 'unbalanced-brackets'), 'context-bearing hunk is scanned');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('learning additions contain no RNG and stay deterministic across calls', () => {
  const root = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
  for (const name of ['expert.ts', 'conformal.ts', 'decision-list.ts']) {
    const text = readFileSync(join(root, 'src', name), 'utf8');
    assert.equal(/Math\.random/.test(text), false, `${name} must be deterministic`);
  }
  recordStrategyRuleDirectCheck();
});

function recordStrategyRuleDirectCheck(): void {
  const root = tempRoot();
  try {
    recordStrategyRule(root, {
      when: { lang: 'ts', tier: 'collapsed' }, action: 'ask', priority: 120,
      precision: '3/4', bayesFactor: '2/1', mdlGainBits: 12, support: 3, negatives: 1,
      evidence: ['e1'], reason: 'direct rule',
    });
    const one = evaluateStrategyRules(root, { lang: 'ts', tier: 'collapsed' });
    const two = evaluateStrategyRules(root, { lang: 'ts', tier: 'collapsed' });
    assert.deepEqual(one, two);
    assert.equal(one.preferred?.action, 'ask');
    // A crash-torn final line without a newline is ignored instead of bricking the store.
    appendFileSync(join(root, '.thaum', 'learning.jsonl'), '{"torn":');
    assert.equal(auditLearning(root).ok, true);
    assert.ok(readLearning(root).length >= 1);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }

  const corrupt = tempRoot();
  try {
    mkdirSync(join(corrupt, '.thaum'), { recursive: true });
    writeFileSync(join(corrupt, '.thaum', 'learning.jsonl'), '{"not":"a sealed row"}\n');
    assert.equal(resolveNegativeCase(corrupt, { kind: 'edit', reason: 'not_found' }).status, 'unknown');
    const ranked = rankedRepairStrategies(corrupt, { kind: 'edit', reason: 'not_found' });
    assert.ok(ranked.some((row) => typeof row.learningError === 'string' && row.learningError.length > 0));
  } finally {
    rmSync(corrupt, { recursive: true, force: true });
  }
}
