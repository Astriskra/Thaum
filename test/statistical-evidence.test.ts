// Real e-value/Wilson evidence checks: exact Ville-valid e-process over actual
// per-row observations, real Wilson intervals, and proposals that can fail when
// controls dilute the evidence.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { realEValueWilson } from '../src/statistical-evidence.js';
import { rat } from '../src/posterior.js';
import { propose } from '../src/learn.js';
import { record, flush, reset as resetMetrics } from '../src/metrics.js';
import { pathHashFor } from '../src/profiles.js';

const tempRoot = () => mkdtempSync(join(tmpdir(), 'thaum-evalue-'));
const frac = (p: { num: bigint; den: bigint }): string => `${p.num}/${p.den}`;

test('real e-value is exact, depends on observations, and never passes impossible data', () => {
  const good = realEValueWilson('two target rows', [1, 1], { p0: rat(1n, 2n), p1: rat(3n, 4n) });
  assert.equal(good.ok, true);
  assert.equal(frac(good.eValue), '9/4');
  assert.equal(frac(good.threshold), '2/1');
  assert.equal(good.successes, 2);
  assert.equal(good.trials, 2);
  assert.equal(good.wilson.low > 0.3 && good.wilson.low < 0.5, true);
  assert.match(good.detail, /exact e-value 9\/4 >= 2\/1/);
  assert.match(good.detail, /Wilson 95% \[/);

  const zero = realEValueWilson('all failures', [0, 0], { p0: rat(1n, 2n), p1: rat(3n, 4n) });
  assert.equal(zero.ok, false);
  assert.equal(frac(zero.eValue), '1/4');

  const mixed = realEValueWilson('one of two', [1, 0], { p0: rat(1n, 2n), p1: rat(3n, 4n) });
  assert.equal(mixed.ok, false);
  assert.equal(frac(mixed.eValue), '3/4');

  const strict = realEValueWilson('two rows strict', [1, 1], { p0: rat(1n, 2n), p1: rat(3n, 4n), alpha: rat(1n, 20n) });
  assert.equal(strict.ok, false, 'e-value 9/4 is below 1/alpha=20');
  assert.equal(frac(strict.threshold), '20/1');

  const invalid = realEValueWilson('bad null', [1, 1], { p0: rat(1n, 1n) });
  assert.equal(invalid.ok, false);
  const empty = realEValueWilson('no rows', []);
  assert.equal(empty.ok, false);
});

test('proposal support fails when controls dilute the cited evidence', () => {
  resetMetrics();
  const root = tempRoot();
  mkdirSync(join(root, 'src'), { recursive: true });
  writeFileSync(join(root, 'src', 'a.ts'), 'const a = 1;\n');
  const hash = pathHashFor(root, 'src/a.ts');
  try {
    record('tool_verdict', { verdict: 'failed', kind: 'edit', reason: 'not_found', turn: 't_1', session: 's_1', pathHash: hash });
    record('tool_verdict', { verdict: 'failed', kind: 'edit', reason: 'not_found', turn: 't_2', session: 's_2', pathHash: hash });
    for (let i = 0; i < 8; i += 1) {
      record('tool_verdict', { verdict: 'ok', kind: 'edit', reason: 'applied', turn: `c_${i}`, session: `cs_${i}`, pathHash: hash });
    }
    flush(root);
    const proposals = propose(root, { minEvidence: 2 });
    const verify = proposals.find((p) => p.kind === 'set-config' && p.key === 'verify');
    assert.ok(verify, 'expected verify proposal');
    const stat = verify!.proof.checks.find((c) => c.name === 'statistical-support');
    assert.ok(stat, 'expected real statistical-support check');
    assert.equal(stat!.ok, false, '8 control rows dilute 2 evidence rows');
    assert.match(stat!.detail, /2\/10 observed row outcome/);
    assert.match(stat!.detail, /exact e-value/);
    assert.equal(verify!.proof.status, 'contradicted');

    const onlyEvidence = tempRoot();
    try {
      const onlyHash = pathHashFor(onlyEvidence, 'src/a.ts');
      record('tool_verdict', { verdict: 'failed', kind: 'edit', reason: 'not_found', turn: 'e_1', session: 'es_1', pathHash: onlyHash });
      record('tool_verdict', { verdict: 'failed', kind: 'edit', reason: 'not_found', turn: 'e_2', session: 'es_2', pathHash: onlyHash });
      flush(onlyEvidence);
      const good = propose(onlyEvidence, { minEvidence: 2 }).find((p) => p.kind === 'set-config' && p.key === 'verify');
      const goodStat = good?.proof.checks.find((c) => c.name === 'statistical-support');
      assert.ok(goodStat);
      assert.equal(goodStat!.ok, true);
      assert.match(goodStat!.detail, /2\/2 observed row outcome/);
      assert.equal(good?.proof.status, 'proven');
    } finally {
      rmSync(onlyEvidence, { recursive: true, force: true });
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('deterministic property: e-value follows the exact recurrence and Wilson bounds stay valid', async () => {
  const { eBet, eStep, eProcess } = await import('../src/sequential.js');
  const { wilsonInterval } = await import('../src/stats.js');
  const patterns: number[][] = [
    [], [1], [0], [1, 1], [1, 0], [0, 1], [0, 0],
    [1, 1, 0, 1], [0, 1, 1, 0, 1, 1],
    Array(10).fill(1), Array(10).fill(0),
    [1, 0, 1, 0, 1, 1, 1, 0, 1, 1],
  ];
  for (const obs of patterns) {
    const res = realEValueWilson('property', obs as Array<0 | 1>, { p0: rat(1n, 2n), p1: rat(3n, 4n) });
    let bet = eBet(rat(1n, 2n));
    for (const x of obs) bet = eStep(bet, x as 0 | 1, rat(3n, 4n));
    assert.equal(frac(res.eValue), frac(bet.wealth), `recurrence mismatch for ${obs.join('')}`);
    assert.ok(res.eValue.num >= 0n);
    assert.equal(res.successes, obs.reduce((a, b) => a + b, 0));
    assert.equal(res.trials, obs.length);
    if (obs.length > 0) {
      const direct = wilsonInterval(res.successes, res.trials);
      assert.deepEqual(res.wilson, direct);
      assert.ok(res.wilson.low >= 0 && res.wilson.high <= 1 && res.wilson.low <= res.wilson.high);
    }
    const again = eProcess(obs as Array<0 | 1>, { p0: rat(1n, 2n), p1: rat(3n, 4n) });
    assert.equal(frac(res.eValue), frac(again.bet.wealth));
  }
});
