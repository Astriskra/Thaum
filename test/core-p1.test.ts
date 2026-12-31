// P1 regressions from the module review: response-clocked schedule naming,
// associative recovery, skip-and-count calibration, deduplicated invalid active
// questions, unchanged call sites in write ops, corrupt lock guidance and the
// null beforeSymlink rollback trap.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { ClassicalConditioning, OperantConditioning } from '../src/behavior.js';
import { calibrationReport, activeQuestions } from '../src/calibration.js';
import { analyzeApiImpact } from '../src/api-impact.js';
import { applyOpsToDisk, restorePreImages } from '../src/apply.js';
import { canonicalKey, createLru } from '../src/cache.js';
import { rat, addR } from '../src/posterior.js';

const tempDir = (): string => mkdtempSync(join(tmpdir(), 'thaum-p1-'));
const frac = (p: { num: bigint; den: bigint }): string => `${p.num}/${p.den}`;

test('S1: response-counted schedule names are explicit and legacy aliases match', () => {
  const fixed = new OperantConditioning(rat(1n, 2n));
  assert.deepEqual([1, 2, 3].map(() => fixed.respond('c', 'r', { type: 'fixed-responses', value: 2 }).delivered), [false, true, false]);
  const legacy = new OperantConditioning(rat(1n, 2n));
  assert.deepEqual([1, 2, 3].map(() => legacy.respond('c', 'r', { type: 'fixed-interval', value: 2 }).delivered), [false, true, false]);
  const variable = new OperantConditioning(rat(1n, 2n));
  assert.deepEqual([1, 2, 3].map(() => variable.respond('c', 'r', { type: 'variable-responses', pattern: [1, 2] }).delivered), [true, false, true]);
});

test('S2: spontaneous recovery compounds identically across one call and repeated single periods', () => {
  const build = (): ClassicalConditioning => {
    const m = new ClassicalConditioning();
    m.condition(['tone'], 'food', {}, 4);
    m.extinguish(['tone'], 'food', {}, 2);
    return m;
  };
  const once = build();
  const onceRecovered = once.spontaneousRecovery(['tone'], 'food', 4, rat(1n, 4n)).recovered;
  const repeated = build();
  let repeatedRecovered = rat(0n, 1n);
  for (let i = 0; i < 4; i += 1) {
    const r = repeated.spontaneousRecovery(['tone'], 'food', 1, rat(1n, 4n)).recovered;
    repeatedRecovered = addR(repeatedRecovered, r);
  }
  assert.equal(frac(onceRecovered), frac(repeatedRecovered));
  assert.equal(frac(once.get('tone', 'food')!.strength), frac(repeated.get('tone', 'food')!.strength));
});

test('S3: calibration skips invalid rows and still scores valid forecasts', () => {
  const report = calibrationReport([
    { p: '1/2', outcome: 1 },
    { p: 'not-a-probability', outcome: 0 },
    { p: '1/4', outcome: 0 },
  ]);
  assert.equal(report.ok, true);
  assert.equal(report.n, 2);
  assert.equal(report.skipped, 1);
  assert.equal(frac(report.brier), '5/32');
  assert.equal(frac(report.ece), '3/8');
});

test('S4: an invalid active question with multiple missing rows appears once', () => {
  const active = activeQuestions(
    { H1: '1/2', H2: '1/2' },
    [
      { id: 'bad', likelihood: {} },
      { id: 'ok', likelihood: { H1: { yes: '1/1', no: '0/1' }, H2: { yes: '0/1', no: '1/1' } } },
    ],
  );
  assert.equal(active.ok, true);
  assert.equal(active.questions.filter((q) => q.id === 'bad').length, 1);
  assert.equal(active.questions.find((q) => q.id === 'bad')!.valid, false);
  assert.equal(active.best?.id, 'ok');
});

test('S5: a write op keeps unchanged-line call sites in the same file visible', () => {
  const root = tempDir();
  try {
    mkdirSync(join(root, 'src'), { recursive: true });
    const oldText = [
      'export function greet(name: string): string {',
      '  return "hi " + name;',
      '}',
      '',
      'export function caller() {',
      '  return greet("world");',
      '}',
      '',
    ].join('\n');
    const newText = oldText.replace('name: string)', 'name: string, excited: boolean)');
    writeFileSync(join(root, 'src', 'util.ts'), oldText);
    const report = analyzeApiImpact([{ kind: 'write', path: 'src/util.ts', content: newText }] as any, { root });
    const change = report.changes.find((c) => c.symbol === 'greet');
    assert.ok(change, JSON.stringify(report.changes));
    assert.ok(change!.callSites.some((s) => s.file === 'src/util.ts' && s.line === 6), JSON.stringify(change!.callSites));
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('S6: an unreadable lock explains manual recovery instead of claiming a live pid', () => {
  const root = tempDir();
  try {
    mkdirSync(join(root, '.thaum'), { recursive: true });
    writeFileSync(join(root, '.thaum', 'lock'), 'not json');
    assert.throws(
      () => applyOpsToDisk([{ kind: 'add', path: 'x.ts', content: 'x\n' }] as any, { root }),
      /unreadable or corrupt.*remove that lock file manually/,
    );
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('S7: null beforeSymlink restores file bytes instead of deleting the path', () => {
  const root = tempDir();
  try {
    const abs = join(root, 'x.txt');
    writeFileSync(abs, 'after\n');
    const failed = restorePreImages([{ abs, rel: 'x.txt', original: Buffer.from('before\n'), mode: null, beforeSymlink: null }]);
    assert.deepEqual(failed, []);
    assert.equal(readFileSync(abs, 'utf8'), 'before\n');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('P2: canonicalKey distinguishes Map/Set/Date and handles cycles; LRU exposes peek/stats', () => {
  assert.notEqual(canonicalKey(new Map([['a', 1]])), canonicalKey(new Map([['a', 2]])));
  assert.notEqual(canonicalKey(new Set([1])), canonicalKey(new Set([2])));
  assert.notEqual(canonicalKey(new Date('2020-01-01T00:00:00Z')), canonicalKey(new Date('2021-01-01T00:00:00Z')));
  const cyclic: Record<string, unknown> = {};
  cyclic.self = cyclic;
  assert.match(canonicalKey(cyclic), /cycle:/);
  const lru = createLru<number>(2);
  lru.set('a', 1);
  assert.equal(lru.peek?.('a'), 1);
  assert.equal(lru.get('a'), 1);
  assert.equal(lru.get('missing'), undefined);
  assert.deepEqual(lru.stats?.(), { hits: 1, misses: 1, hitRatio: 0.5, evictions: 0, size: 1, limit: 2 });
  const large = createLru<number>(64);
  for (let i = 0; i < 80; i += 1) large.set(`k${i}`, i);
  assert.ok((large.stats?.().evictions ?? 0) > 0);
  assert.ok(large.size <= 64);
});
