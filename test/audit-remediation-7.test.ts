import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { rat } from '../src/posterior.js';
import { infer, inferWithADD, type BayesModel } from '../src/bayes.js';
import { AddManager, AddBudgetError } from '../src/add.js';
import { alignmentPosterior } from '../src/alignment.js';
import { indexOf, tierIndicesOf, tierCount, keyFns } from '../src/file-index.js';
import { parseSourceFile } from '../src/code-parse.js';
import { incrementalLexStats, resetIncrementalLexStats } from '../src/code-parse.js';
import { meekRules, marginalMap, type JointTable } from '../src/causal-discovery.js';
import { SIGNAL_RULES, FEEDBACK_GATES, analyzeFailure } from '../src/feedback.js';
import { configOrigin, NUMERIC_CONFIG_SCHEMA } from '../src/config.js';
import { appendLearning, readLearning } from '../src/learn-store.js';
import { loadLedgerView } from '../src/ledger-view.js';
import {
  legalTxnTransition, TxnPhaseMachine, legalTxnStateTransition,
  applyOpsToDisk, readTxnStates,
} from '../src/apply.js';
import {
  alignmentOffloaded, inferOffloaded, offloadStats, closeOffloadPool, resetOffloadStats,
} from '../src/worker-pool.js';

function makeTemp(prefix = 'thaum-a7-'): string {
  return mkdtempSync(join(tmpdir(), prefix));
}

const norm = (value: unknown): string => JSON.stringify(value, (_key, v) =>
  typeof v === 'bigint' ? `${v}n` : v);

test('SM3/SM4: explicit feedback rules/gates and declarative numeric config schema', () => {
  assert.ok(SIGNAL_RULES.some((rule) => rule.signal === 'ambiguous'));
  assert.deepEqual([...FEEDBACK_GATES], ['attempted', 'canRead', 'canAsk']);
  const insight = analyzeFailure(
    { reason: 'failed', content: 'oldString matches 3 places' },
    { replaceAll: true, canAsk: true, canRead: true },
  );
  assert.equal(insight.action, 'replace-all');
  assert.equal(insight.count, 3);
  assert.equal(configOrigin('port'), 'default');
  assert.ok(configOrigin('SYMBOLIC_PORT') === 'default' || configOrigin('SYMBOLIC_PORT') === 'env' || configOrigin('SYMBOLIC_PORT') === 'file');
  assert.ok(NUMERIC_CONFIG_SCHEMA.some((row) => row.key === 'port' && row.min === 1 && row.max === 65535));
});

test('F22: a LedgerView snapshot isolates a turn from concurrent learning appends', () => {
  const root = makeTemp();
  try {
    appendLearning(root, { collection: 'case', id: 'a', value: { signature: 'x' }, reason: 'first' });
    const view = loadLedgerView(root, {}, 1000);
    assert.equal(view.learningRows?.length, 1);
    appendLearning(root, { collection: 'case', id: 'b', value: { signature: 'y' }, reason: 'second' });
    assert.equal(readLearning(root, { ledgerView: view }).length, 1);
    assert.equal(readLearning(root, {}).length, 2);
    assert.notEqual(view.signature, loadLedgerView(root, {}, 2000).signature);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('F17/F18: bitset rules and dense exact marginals preserve semantics', () => {
  const closed = [...meekRules(
    { A: ['B'], B: ['A', 'C'], C: ['B', 'D'], D: ['C'] },
    new Set(['A->B', 'B->C']),
  )].sort();
  assert.ok(closed.includes('A->B'));
  const joint: JointTable = {
    vars: ['X', 'Y'],
    domains: { X: ['a', 'b'], Y: ['c', 'd'] },
    p: { 'a\u001fc': rat(1n, 4n), 'a\u001fd': rat(1n, 4n), 'b\u001fc': rat(1n, 4n), 'b\u001fd': rat(1n, 4n) },
  };
  const marginal = marginalMap(joint, ['X']);
  assert.equal(marginal.get('a')!.num, 1n);
  assert.equal(marginal.get('a')!.den, 2n);
});

test('H4/F15: CSR FileIndex helps tier matching and backward DP keeps alignment exact', () => {
  const fileText = 'a\nb\nc\nb\nc\nd\n';
  const idx = indexOf(fileText);
  const tier = idx.tier('loose', keyFns().loose);
  assert.ok(tier.keyIds instanceof Uint32Array);
  assert.ok(tier.bucketStart instanceof Uint32Array);
  assert.equal(tierIndicesOf(idx, 'loose', keyFns().loose, ['b', 'c']).length, 2);
  assert.equal(tierCount(idx, 'loose', keyFns().loose, ['b', 'c'], 10), 2);
  assert.ok(tier.bucketRange(0).length >= 0);
  const exact = alignmentPosterior('x\na\nb\ny\n', 'a\nb');
  assert.equal(exact.candidates[0]?.start, 1);
  assert.equal(exact.unique, true);
});

test('H3: incremental lexer reuses unchanged prefix/suffix tokens with identical analysis', () => {
  const dir = makeTemp();
  const file = join(dir, 'sample.ts');
  try {
    const original = 'export function a(x: number) {\n  return x + 1;\n}\nexport const B = 2;\n';
    const edited = original.replace('x + 1', 'x + 2') + '\nexport const C = 3;\n';
    writeFileSync(file, original);
    resetIncrementalLexStats();
    parseSourceFile(file, original);
    const incremental = parseSourceFile(file, edited);
    const stats = incrementalLexStats();
    assert.ok(stats.incremental >= 1, `expected incremental reuse, got ${JSON.stringify(stats)}`);
    resetIncrementalLexStats();
    const fresh = parseSourceFile(file, edited);
    assert.equal(norm(incremental), norm(fresh));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('F12b: incremental code-index builds see dependency edits and preserve answers', async () => {
  const { buildCodeIndex, invalidateCodeIndexCache, answerCodeQuestion } = await import('../src/code-intel.js');
  const root = makeTemp();
  try {
    invalidateCodeIndexCache();
    writeFileSync(join(root, 'config.ts'), 'export const TIMEOUT = 60;\nexport const RETRIES = TIMEOUT / 2 + 1;\n');
    writeFileSync(join(root, 'use.ts'), 'import { TIMEOUT } from "./config";\nexport function f() { return TIMEOUT; }\n');
    const first = buildCodeIndex(root);
    assert.equal(first.fileByPath.has('config.ts'), true);
    writeFileSync(join(root, 'config.ts'), 'export const TIMEOUT = 100;\nexport const RETRIES = TIMEOUT / 2 + 1;\n');
    const second = buildCodeIndex(root);
    assert.notStrictEqual(second, first);
    const answer = answerCodeQuestion('What is the value of constant RETRIES?', { root });
    assert.equal(answer?.status, 'statically-derived');
    assert.match(answer!.text, /\b51\b/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('SM1: FileImage transactions use an explicit checked phase/state machine', () => {
  assert.equal(legalTxnTransition('idle', 'locked'), true);
  assert.equal(legalTxnTransition('committed', 'locking' as never), false);
  const machine = new TxnPhaseMachine();
  machine.transition('locked');
  machine.transition('checked');
  assert.throws(() => machine.transition('committed'));
  assert.equal(legalTxnStateTransition(undefined, 'begun'), true);
  assert.equal(legalTxnStateTransition('begun', 'committed'), true);
  assert.equal(legalTxnStateTransition('committed', 'begun'), false);
  const root = makeTemp();
  try {
    const result = applyOpsToDisk([{ kind: 'write', path: 'x.txt', content: 'hello\n' }], { root });
    assert.equal(result.errors.length, 0);
    const states = readTxnStates(root);
    assert.equal([...states.values()][0], 'committed');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('H2: exact ADD inference matches dense inference and honors the node budget', () => {
  const model: BayesModel = {
    variables: [
      { name: 'Rain', values: ['yes', 'no'] },
      { name: 'Wet', values: ['yes', 'no'] },
    ],
    factors: [
      { id: 'rain', scope: ['Rain'], table: { yes: '1/5', no: '4/5' } },
      { id: 'wet', scope: ['Rain', 'Wet'], table: { 'yes\u001fyes': '9/10', 'yes\u001fno': '1/10', 'no\u001fyes': '1/2', 'no\u001fno': '1/2' } },
    ],
  };
  const dense = infer(model, 'Wet');
  const add = inferWithADD(model, 'Wet');
  assert.equal(add.ok, true);
  assert.equal(add.compression, 'add');
  assert.equal(norm(add.distribution), norm(dense.distribution));
  assert.equal(norm(add.partition), norm(dense.partition));
  const mgr = new AddManager(['X'], new Map([['X', ['a', 'b']]]), { maxNodes: 0n });
  assert.throws(() => mgr.terminal(rat(1n, 2n)), AddBudgetError);
  const refused = inferWithADD(model, 'Wet', {}, { budget: 2n });
  assert.equal(refused.ok, false);
});

test('H1: deterministic worker offload matches synchronous results and falls back identically', async () => {
  const model: BayesModel = {
    variables: [{ name: 'X', values: ['a', 'b'] }],
    factors: [{ id: 'x', scope: ['X'], table: { a: '1/2', b: '1/2' } }],
  };
  const file = 'a\nb\nc\n';
  const syncAlign = alignmentPosterior(file, 'b');
  const syncInfer = infer(model, 'X', {}, { add: true });
  resetOffloadStats();
  try {
    const [asyncAlign, asyncInfer] = await Promise.all([
      alignmentOffloaded({ fileText: file, oldString: 'b' }, { workerOffload: true, workerThreads: 2 }),
      inferOffloaded({ model, query: 'X', add: true }, { workerOffload: true, workerThreads: 2 }),
    ]);
    assert.equal(norm(asyncAlign), norm(syncAlign));
    assert.equal(norm(asyncInfer), norm(syncInfer));
    const stats = offloadStats();
    assert.ok(stats.workerCalls >= 1 || stats.fallbackCalls >= 1);
    const syncFallback = await inferOffloaded({ model, query: 'X', add: true }, { workerOffload: false });
    assert.equal(norm(syncFallback), norm(syncInfer));
  } finally {
    await closeOffloadPool();
  }
});
