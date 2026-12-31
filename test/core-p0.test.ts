// P0 regressions from the module review: exact scientific-notation parsing,
// deletion verification, applied/planned separation, bounded glob automata and
// API-impact diagnostics for un-applicable hunks.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { OperantConditioning } from '../src/behavior.js';
import { verifyOps } from '../src/anchors.js';
import { applyOpsToDisk } from '../src/apply.js';
import { globToNfa, nfaAccepts, type Nfa } from '../src/automata.js';
import { analyzeApiImpact } from '../src/api-impact.js';
import { parseAny } from '../src/diff-parser.js';

const tempDir = (): string => mkdtempSync(join(tmpdir(), 'thaum-p0-'));
const frac = (p: { num: bigint; den: bigint }): string => `${p.num}/${p.den}`;

test('B1: parseFraction handles scientific-notation numbers exactly', () => {
  const tiny = new OperantConditioning(1e-7);
  const r = tiny.reinforce('ctx', 'act', 1);
  assert.equal(frac(r.strength), '1/10000000');
  const wide = new OperantConditioning(1e21);
  const w = wide.reinforce('ctx', 'act', 1);
  assert.equal(frac(w.strength), '1/1');
});

test('B2: delete-only hunks require proof the old block is gone', () => {
  const diff = '--- a/x.ts\n+++ b/x.ts\n@@ -1,2 +1,1 @@\n const a = 1;\n-const b = 2;\n';
  const parsed = parseAny(diff, {});
  const ops = parsed.ops;
  const landed = verifyOps(ops, new Map([['x.ts', ['const a = 1;\n']]]), {});
  assert.equal(landed.problems.length, 0);
  assert.deepEqual(landed.confirmed, ['x.ts']);
  assert.deepEqual(landed.applied, ['x.ts']);

  const stillThere = verifyOps(ops, new Map([['x.ts', ['const a = 1;\nconst b = 2;\n']]]), {});
  assert.equal(stillThere.problems.length, 1);
  assert.match(stillThere.problems[0]!.reason, /oldString still present/);
  assert.deepEqual(stillThere.confirmed, []);
});

test('B4: applied counts only landed changes; dry-run/error report planned', () => {
  const dir = tempDir();
  try {
    writeFileSync(join(dir, 'x.ts'), 'one\n');
    const preview = applyOpsToDisk([{
      kind: 'update', path: 'x.ts', hunks: [{
        header: null, startOld: 1, startNew: 1,
        changes: [{ type: 'del', text: 'one' }, { type: 'add', text: 'two' }],
      }],
    }] as any, { root: dir, dryRun: true });
    assert.equal(preview.applied, 0);
    assert.equal(preview.planned, 1);
    assert.equal(preview.dryRun, true);

    const rejected = applyOpsToDisk([{
      kind: 'update', path: 'x.ts', hunks: [{
        header: null, startOld: 1, startNew: 1,
        changes: [{ type: 'del', text: 'missing' }, { type: 'add', text: 'three' }],
      }],
    }] as any, { root: dir });
    assert.equal(rejected.applied, 0);
    assert.ok(rejected.errors.length > 0);
    assert.equal(rejected.planned, 0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('B5: glob * stays in one segment, ** crosses separators, budget returns unknown', () => {
  const star = globToNfa('src/*.ts');
  assert.equal(nfaAccepts(star, 'src/a.ts'), true);
  assert.equal(nfaAccepts(star, 'src/a/b.ts'), false);
  const deep = globToNfa('root/**');
  assert.equal(nfaAccepts(deep, 'root/a/b.ts'), true);
  assert.equal(nfaAccepts(deep, 'root/a/b/c'), true);
  assert.equal(nfaAccepts(deep, `root/${'a'.repeat(50)}`, 3), true, 'long paths do not exhaust the active-width budget');
  const branch: Nfa = {
    states: 4, start: 0, accepts: new Set([3]),
    transitions: [
      [{ ch: 'a', to: 1 }, { ch: 'a', to: 2 }],
      [{ ch: 'x', to: 3 }],
      [{ ch: 'x', to: 3 }],
      [],
    ],
  };
  assert.equal(nfaAccepts(branch, 'ax', 1), 'unknown', 'an actually too-small width budget fails closed');
});

test('B6: API impact reports un-applicable hunks instead of silently skipping', () => {
  const root = tempDir();
  try {
    mkdirSync(join(root, 'src'), { recursive: true });
    writeFileSync(join(root, 'src', 'a.ts'), 'export function oldApi() { return 1; }\n');
    const ops = parseAny('--- a/src/a.ts\n+++ b/src/a.ts\n@@ -1 +1 @@\n-missingLine\n+export function newApi() { return 2; }\n', {}).ops;
    const report = analyzeApiImpact(ops, { root });
    assert.ok(report.warnings.some((w) => /API impact skipped src\/a\.ts/.test(w)), JSON.stringify(report.warnings));
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
