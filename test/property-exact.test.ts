// Deterministic property tests across exact-rational cores. No RNG: every case
// is a fixed enumeration so failures are reproducible byte-for-byte.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { rat, addR, cmpR } from '../src/posterior.js';
import { expertPosterior, posteriorMeanWeights } from '../src/expert.js';
import { conformalPValue } from '../src/conformal.js';
import { ClassicalConditioning } from '../src/behavior.js';
import { fisherTwoSided } from '../src/sequential.js';
import { wilsonInterval } from '../src/stats.js';
import { appendJournal, auditJournal, chainHead } from '../src/journal.js';
import { landedCount, NO_LANDED } from '../src/apply.js';

test('property: Beta-Binomial expert posteriors sum to exactly one', () => {
  const cases = [
    { A: { successes: 0, failures: 0 } },
    { A: { successes: 3, failures: 0 }, B: { successes: 1, failures: 2 } },
    { A: { successes: 2, failures: 2 }, B: { successes: 5, failures: 1 }, C: { successes: 0, failures: 4 } },
  ];
  for (const counts of cases) {
    const post = expertPosterior(counts as any);
    const total = post.reduce((sum, p) => addR(sum, p.posterior), rat(0n, 1n));
    assert.equal(total.num, total.den, `posterior sum must be 1 for ${JSON.stringify(counts)}`);
    assert.equal(post.every((p) => cmpR(p.posterior, rat(0n, 1n)) >= 0 && cmpR(p.posterior, rat(1n, 1n)) <= 0), true);
  }
  const means = posteriorMeanWeights({
    reread: { successes: 2, failures: 0 },
    ask: { successes: 0, failures: 2 },
    verify: { successes: 1, failures: 1 },
  });
  const sum = Object.values(means.weights).reduce((a, b) => addR(a, b), rat(0n, 1n));
  assert.equal(sum.num, sum.den, 'posterior-mean weights normalize to 1');
});

test('property: conformal p-values stay in [0,1] and are nonincreasing in score', () => {
  const calibration = [rat(1n, 5n), rat(2n, 5n), rat(3n, 5n), rat(4n, 5n)];
  const scores = [rat(0n, 5n), rat(1n, 5n), rat(2n, 5n), rat(3n, 5n), rat(4n, 5n), rat(1n, 1n)];
  let prev = rat(1n, 1n);
  for (const score of scores) {
    const p = conformalPValue(calibration, score);
    assert.ok(cmpR(p, rat(0n, 1n)) > 0 && cmpR(p, rat(1n, 1n)) <= 0);
    assert.ok(cmpR(p, prev) <= 0, `p-value must not rise with score (${p.num}/${p.den} vs ${prev.num}/${prev.den})`);
    prev = p;
  }
  assert.equal(conformalPValue([], rat(1n, 2n)).num, 1n);
});

test('property: Rescorla-Wagner strengths stay bounded and extinction never increases them', () => {
  const rates = [rat(1n, 4n), rat(1n, 2n), rat(3n, 4n), rat(1n, 1n)];
  for (const alpha of rates) {
    for (const beta of rates) {
      const model = new ClassicalConditioning();
      for (let i = 0; i < 3; i += 1) {
        const r = model.condition(['tone'], 'food', { alpha: `${alpha.num}/${alpha.den}`, beta: `${beta.num}/${beta.den}` });
        for (const v of Object.values(r.strengths)) {
          assert.ok(cmpR(v, rat(0n, 1n)) >= 0 && cmpR(v, rat(1n, 1n)) <= 0);
        }
      }
      const before = model.get('tone', 'food')!.strength;
      const ext = model.extinguish(['tone'], 'food', { alpha: `${alpha.num}/${alpha.den}`, beta: `${beta.num}/${beta.den}` });
      const after = model.get('tone', 'food')!.strength;
      assert.ok(cmpR(ext.prediction, before) <= 0);
      assert.ok(cmpR(after, before) <= 0, 'extinction never increases the associative strength');
      assert.ok(cmpR(after, rat(0n, 1n)) >= 0, 'extinction keeps strength non-negative');
    }
  }
});

test('property: Fisher exact p-values are symmetric and in [0,1]', () => {
  for (let a = 0; a <= 3; a += 1) {
    for (let b = 0; b <= 3; b += 1) {
      for (let c = 0; c <= 3; c += 1) {
        const d = 2n;
        const ba = BigInt(a);
        const bb = BigInt(b);
        const bc = BigInt(c);
        const p = fisherTwoSided(ba, bb, bc, d);
        assert.ok(cmpR(p, rat(0n, 1n)) >= 0 && cmpR(p, rat(1n, 1n)) <= 0);
        assert.equal(fisherTwoSided(bc, d, ba, bb).num, p.num);
        assert.equal(fisherTwoSided(bc, d, ba, bb).den, p.den);
        assert.equal(fisherTwoSided(bb, ba, d, bc).num, p.num);
        assert.equal(fisherTwoSided(bb, ba, d, bc).den, p.den);
      }
    }
  }
});

test('property: Wilson intervals stay ordered and widen as trials shrink', () => {
  for (const trials of [1, 2, 5, 10, 50]) {
    let prevLow = -1;
    let prevCenter = rat(-1n, 1n);
    for (let successes = 0; successes <= trials; successes += 1) {
      const w = wilsonInterval(successes, trials);
      assert.ok(w.low >= 0 && w.low <= w.high && w.high <= 1);
      assert.ok(w.low >= prevLow - 1e-12);
      assert.ok(cmpR(w.center, prevCenter) >= 0);
      prevLow = w.low;
      prevCenter = w.center;
    }
  }
  const narrow = wilsonInterval(5, 10);
  const wider = wilsonInterval(10, 20);
  assert.ok(narrow.high - narrow.low > wider.high - wider.low);
});

test('property: journal append chain remains valid and linked for every deterministic step', () => {
  const root = mkdtempSync(join(tmpdir(), 'thaum-prop-journal-'));
  try {
    let prev = '';
    for (let i = 0; i < 12; i += 1) {
      const hash = appendJournal(root, { txn: `p${i}`, row: i }, prev);
      assert.equal(hash.length, 64);
      assert.equal(chainHead(root), hash);
      const audit = auditJournal(root);
      assert.equal(audit.ok, true);
      assert.equal(audit.entries, i + 1);
      assert.equal(audit.head, hash);
      prev = hash;
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('branded landed counts reject negative/fractional values and keep NO_LANDED distinct', () => {
  assert.equal(NO_LANDED, 0);
  assert.equal(landedCount(3), 3);
  assert.throws(() => landedCount(-1), /non-negative safe integer/);
  assert.throws(() => landedCount(1.5), /non-negative safe integer/);
});
