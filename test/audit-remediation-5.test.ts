// Regression coverage for the Tier 1 soundness fixes.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { rat, cmpR, addR, mulR } from '../src/posterior.js';
import { lnBounds } from '../src/certified-math.js';
import {
  disjoin, proven, unknown, nonEmptyEvidence, type Claim,
} from '../src/claim.js';
import { mergeRequestConfig } from '../src/config.js';
import { contextBudget } from '../src/context.js';
import { calcExpression, evaluateArithmeticExpr } from '../src/calc.js';
import { parseAny } from '../src/diff-parser.js';
import { anchorOps } from '../src/anchors.js';
import { lineEmissionCost, DEFAULT_ALIGNMENT_COSTS } from '../src/alignment.js';
import type { Opts } from '../src/types.js';

test('F1: lnBounds bounds powers of two with LN2 multiples, including negative e', () => {
  const ln2 = lnBounds(rat(2n, 1n));
  const ln4 = lnBounds(rat(4n, 1n));
  const ln8inv = lnBounds(rat(1n, 8n));
  const lnOne = lnBounds(rat(1n, 1n));
  assert.equal(cmpR(lnOne.lo, rat(0n, 1n)), 0);
  assert.ok(cmpR(ln2.lo, ln2.hi) <= 0);
  assert.ok(cmpR(ln2.lo, rat(69n, 100n)) > 0);
  assert.ok(cmpR(ln2.hi, rat(70n, 100n)) < 0);
  assert.equal(cmpR(ln4.lo, addR(ln2.lo, ln2.lo)), 0);
  assert.equal(cmpR(ln4.hi, addR(ln2.hi, ln2.hi)), 0);
  const minus3 = rat(-3n, 1n);
  assert.equal(cmpR(ln8inv.lo, mulR(minus3, ln2.hi)), 0);
  assert.equal(cmpR(ln8inv.hi, mulR(minus3, ln2.lo)), 0);
  assert.ok(cmpR(ln8inv.hi, rat(-2n, 1n)) < 0);
});

test('F2: disjoin refuses model-dependent evidence instead of minting proven', () => {
  const check = { kind: 'check', digest: 'sha256:abc' };
  const yes = proven(true, nonEmptyEvidence([check]));
  const rankerClaim: Claim<boolean> = {
    ...unknown<boolean>('losing branch'),
    evidence: [{ kind: 'ranker', modelSha: 'a'.repeat(64), modelFree: false }],
  };
  const refused = disjoin([yes, rankerClaim]);
  assert.equal(refused.status, 'unknown');
  assert.match(refused.reason ?? '', /model-dependent evidence/);
  const clean = disjoin([yes, unknown<boolean>('other')]);
  assert.equal(clean.status, 'proven');
  assert.equal(clean.value, true);
});

test('F3: contextWindow from thaum.json is explicit and numeric headers are validated', async () => {
  const base: Opts = { contextWindow: 1000, contextWindowExplicit: false };
  const invalid = mergeRequestConfig(base, { 'x-symbolic-context-window': '-5' });
  assert.equal(invalid.contextWindow, 1000);
  assert.equal(invalid.contextWindowExplicit, false);
  const nan = mergeRequestConfig(base, { 'x-symbolic-context-window': 'not-a-number' });
  assert.equal(nan.contextWindowExplicit, false);
  const valid = mergeRequestConfig(base, { 'x-symbolic-context-window': '4096' });
  assert.equal(valid.contextWindow, 4096);
  assert.equal(valid.contextWindowExplicit, true);

  const dir = mkdtempSync(join(tmpdir(), 'thaum-config-origin-'));
  const savedConfig = process.env.SYMBOLIC_CONFIG;
  const savedWindow = process.env.SYMBOLIC_CONTEXT_WINDOW;
  try {
    const file = join(dir, 'thaum.json');
    writeFileSync(file, JSON.stringify({ contextWindow: 32768 }));
    delete process.env.SYMBOLIC_CONTEXT_WINDOW;
    process.env.SYMBOLIC_CONFIG = file;
    const url = new URL('../src/config.js', import.meta.url);
    url.searchParams.set('audit5', 'config-origin');
    const mod = await import(url.href) as { config: Opts };
    assert.equal(mod.config.contextWindow, 32768);
    assert.equal(mod.config.contextWindowExplicit, true);
    const budget = contextBudget(mod.config);
    assert.equal(budget.source, 'user-config');
    assert.equal(budget.limit, 32768);
    assert.equal(budget.configured, 32768);
  } finally {
    if (savedConfig === undefined) delete process.env.SYMBOLIC_CONFIG;
    else process.env.SYMBOLIC_CONFIG = savedConfig;
    if (savedWindow === undefined) delete process.env.SYMBOLIC_CONTEXT_WINDOW;
    else process.env.SYMBOLIC_CONTEXT_WINDOW = savedWindow;
    rmSync(dir, { recursive: true, force: true });
  }
});

test('F4: fullwidth and mixed equals-question terminators parse and evaluate', () => {
  for (const [input, terminator] of [
    ['2 + 3＝？', '＝？'],
    ['2 + 3=?', '=?'],
    ['2 + 3=？', '=？'],
    ['2 + 3＝?', '＝?'],
    ['2 + 3？', '？'],
    ['2 + 3?', '?'],
    ['2 + 3＝', '＝'],
    ['2 + 3=', '='],
  ] as const) {
    const shape = calcExpression(input);
    assert.ok(shape, `${input} should parse`);
    assert.equal(shape.terminator, terminator);
    assert.equal(shape.expr, '2 + 3');
    const result = evaluateArithmeticExpr(shape);
    assert.equal(result.ok, true, `${input} should evaluate`);
  }
  const eq = calcExpression('2+3=5');
  assert.ok(eq);
  assert.equal(eq.kind, 'equation');
  assert.equal(eq.rhs, '5');
  const bad = calcExpression('2+3==');
  assert.ok(bad);
  assert.equal(bad.kind, 'bad-equation');
});

test('F5: a deleted -- comment after exhausted hunk counts stays in the hunk', () => {
  const parsed = parseAny('--- a/x.ts\n+++ b/x.ts\n@@ -1,2 +1,2 @@\n ctx\n-old\n--- comment\n');
  assert.equal(parsed.ops.length, 1);
  const op = parsed.ops[0]!;
  assert.equal(op.kind, 'update');
  assert.equal(op.path, 'x.ts');
  const changes = op.kind === 'update' ? op.hunks[0]!.changes : [];
  assert.ok(changes.some((c) => c.type === 'del' && c.text === '-- comment'));
  const multi = parseAny([
    '--- a/x.ts', '+++ b/x.ts', '@@ -1,1 +1,1 @@', '-old', '+new',
    '--- a/y.ts', '+++ b/y.ts', '@@ -1,1 +1,1 @@', '-foo', '+bar',
  ].join('\n'));
  assert.equal(multi.ops.length, 2);
  assert.deepEqual(multi.ops.map((o) => o.path), ['x.ts', 'y.ts']);
});

test('F6: exact anchor certificate offset points at the real mid-line match', () => {
  const hunk = {
    changes: [
      { type: 'del' as const, text: 'foo' },
      { type: 'add' as const, text: 'bar' },
    ],
    header: null,
    startOld: null,
    startNew: null,
  };
  const anchored = anchorOps(
    [{ kind: 'update', path: 'a.txt', hunks: [hunk] }],
    new Map([['a.txt', ['xfoo\n']]]),
  );
  const receipt = anchored.ops[0]?.kind === 'update' ? anchored.ops[0].hunks[0]?.receipt : undefined;
  assert.equal(receipt?.offset, 1);
  assert.equal(receipt?.length, 3);
});

test('F7: formatting-only drift uses the token tier', () => {
  assert.equal(lineEmissionCost('foo(a,b)', 'foo( a , b )'), DEFAULT_ALIGNMENT_COSTS.token);
  assert.equal(lineEmissionCost('let x=1;', 'let x = 1;'), DEFAULT_ALIGNMENT_COSTS.token);
  assert.equal(lineEmissionCost('  x', 'x'), DEFAULT_ALIGNMENT_COSTS.indent);
  assert.equal(lineEmissionCost('a  b', 'a b'), DEFAULT_ALIGNMENT_COSTS.whitespace);
});

test('F9: stale drift explanation uses a bounded window instead of aborting on large files', () => {
  const lines = Array.from({ length: 500 }, (_, i) => `const unrelated${i} = ${i};`).join('\n') + '\n';
  const hunk = {
    changes: [{ type: 'del' as const, text: 'const oldThing = 1;' }],
    header: null,
    startOld: 200,
    startNew: 200,
  };
  const anchored = anchorOps(
    [{ kind: 'update', path: 'x.ts', hunks: [hunk] }],
    new Map([['x.ts', [lines]]]),
  );
  const staleWarning = anchored.warnings.find((w) => w.startsWith('stale hunk on x.ts'));
  assert.ok(staleWarning, 'expected a stale warning');
  assert.doesNotMatch(staleWarning, /drift too large/);
  assert.match(staleWarning, /The current bytes differ/);
});
