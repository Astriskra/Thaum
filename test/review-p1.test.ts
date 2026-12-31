// P1 review regressions: induced-graph cost plan, hash-join inference, bounded
// count-min cache behavior, calc date/decimal handling, expired behavior TTL
// and conflict responses carrying planned counts.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  cptFactor, eliminationPlan, infer, type BayesModel,
} from '../src/bayes.js';
import { createLru } from '../src/cache.js';
import { calcExpression, evaluateArithmeticExpr, looksLikeCalc } from '../src/calc.js';
import {
  loadBehavior, saveBehavior, emptyBehaviorState,
} from '../src/behavior-store.js';
import { ClassicalConditioning, OperantConditioning } from '../src/behavior.js';
import { appendLearning, readLearning } from '../src/learn-store.js';
import { applyOpsToDisk } from '../src/apply.js';

const frac = (p: { num: bigint; den: bigint }): string => `${p.num}/${p.den}`;
const tempRoot = () => mkdtempSync(join(tmpdir(), 'thaum-p1rev-'));

test('eliminationPlan computes induced width/min-fill over the induced graph and exposes cost', () => {
  const vars = ['A', 'B', 'C', 'D'].map((name) => ({ name, values: ['0', '1'] }));
  const factor = (a: string, b: string): { scope: string[]; table: Record<string, string> } => {
    const table: Record<string, string> = {};
    for (const x of ['0', '1']) for (const y of ['0', '1']) table[`${x}\u001f${y}`] = '1/4';
    return { scope: [a, b], table };
  };
  const cycle: BayesModel = {
    variables: vars,
    factors: [
      factor('A', 'B'), factor('B', 'C'), factor('C', 'D'), factor('D', 'A'),
    ],
  };
  const plan = eliminationPlan(cycle);
  assert.equal(plan.width, 3, '4-cycle induces a 3-clique');
  assert.equal(plan.maxBucket, 8n, 'largest binary bucket is 2^3');
  assert.equal(plan.order[0], 'A', 'deterministic fill/degree/lexicographic tie-break');
  assert.equal(plan.order.length, 4);

  const post = infer(cycle, 'A');
  assert.equal(post.ok, true);
  assert.equal(post.width, 3);
  assert.equal(post.maxBucket, '8');
  assert.equal(frac(post.distribution!['0']!.p), '1/2');
  assert.equal(frac(post.distribution!['1']!.p), '1/2');

  const model: BayesModel = {
    variables: [{ name: 'R', values: ['yes', 'no'] }, { name: 'S', values: ['yes', 'no'] }],
    factors: [
      cptFactor('R', ['yes', 'no'], [], {}, () => ({ yes: '1/10', no: '9/10' })),
      cptFactor('S', ['yes', 'no'], ['R'], { R: ['yes', 'no'] },
        (pa) => (pa.R === 'yes' ? { yes: '4/5', no: '1/5' } : { yes: '1/5', no: '4/5' })),
    ],
  };
  const exact = infer(model, 'R', { S: 'yes' });
  assert.equal(exact.ok, true);
  assert.equal(frac(exact.distribution!.yes!.p), '4/13');
  assert.equal(typeof exact.width, 'number');
  assert.equal(typeof exact.maxBucket, 'string');
});

test('count-min LRU remains bounded, refreshes hot keys and keeps recent inserts', () => {
  const lru = createLru<number>(32);
  for (let i = 0; i < 4000; i += 1) lru.set(`k${i}`, i);
  assert.equal(lru.size, 32);
  assert.equal(lru.peek?.('k3999'), 3999);
  assert.ok((lru.stats ? lru.stats().evictions : 0) > 0);
  // Many misses must not grow the cache or add unbounded frequency keys.
  for (let i = 0; i < 10000; i += 1) assert.equal(lru.get(`miss-${i}`), undefined);
  assert.equal(lru.size, 32);
  assert.equal(lru.stats ? lru.stats().misses : -1, 10000);
  const hot = createLru<string>(8);
  hot.set('hot', 'v');
  for (let i = 0; i < 1000; i += 1) {
    hot.get('hot');
    hot.set(`cold-${i}`, String(i));
  }
  assert.equal(hot.peek?.('hot'), 'v', 'hot key survives admission competition');
});

test('calc date guard and exactDecimal terminate correctly for long 2/5 factors', () => {
  assert.equal(looksLikeCalc('2024-01-15'), false);
  assert.equal(calcExpression('2024-01-15'), null);

  const shape = calcExpression('1 / 1099511627776'); // 1 / 2^40
  assert.ok(shape);
  const res = evaluateArithmeticExpr(shape!);
  assert.equal(res.ok, true);
  if (res.ok) {
    assert.match(res.text, /0\.0000000000009094947017729282379150390625/, 'exact 40-digit terminating decimal');
  }
  const third = calcExpression('1 / 3');
  assert.ok(third);
  const thirdRes = evaluateArithmeticExpr(third!);
  assert.equal(thirdRes.ok, true);
  if (thirdRes.ok) assert.doesNotMatch(thirdRes.text, /0\.333/);
});

test('expired behavior TTL fails closed with an explicit expired error', () => {
  const root = tempRoot();
  try {
    assert.equal(saveBehavior(root, new ClassicalConditioning(), new OperantConditioning(), {}, { events: 1 }).ok, true);
    const rows = readLearning(root);
    const latest = rows[rows.length - 1]!;
    appendLearning(root, {
      collection: 'behavior',
      id: 'policy',
      value: latest.value,
      ttlMs: 1,
      at: new Date(0).toISOString(),
      reason: 'expired fixture',
    });
    const loaded = loadBehavior(root, {}, Date.now() + 1_000_000);
    assert.equal(loaded.ok, false);
    assert.equal(loaded.expired, true);
    assert.match(loaded.error || '', /expired/);
    const plain = emptyBehaviorState();
    assert.equal(plain.ok, true);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('blocked conflict responses include a defined planned count', () => {
  const root = tempRoot();
  try {
    const res = applyOpsToDisk([{ kind: 'write', path: 'x.txt', content: 'new\n' }], {
      root,
      dryRun: true,
      expectHashes: { 'x.txt': 'deadbeef' },
    });
    assert.equal(res.blocked, true);
    assert.equal(Object.prototype.hasOwnProperty.call(res, 'planned'), true);
    assert.equal(res.planned, 0);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
