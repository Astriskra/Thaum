// Exact-math upgrade regressions: certified log/entropy bounds, best rational
// quantization, conjugate Beta-Bernoulli, compound credit, van der Corput,
// beta-binomial e-values with null expectation 1, and Manski bounds.

import test from 'node:test';
import assert from 'node:assert/strict';

import { rat, addR, mulR, divR } from '../src/posterior.js';
import { entropyBounds, log2Bounds } from '../src/stats.js';
import {
  BetaBernoulli, betaBernoulli, compoundCredit, vanDerCorput, betaBinomialEValue,
} from '../src/sequential.js';
import { bestRational } from '../src/posterior.js';
import { infer, cptFactor, type BayesModel } from '../src/bayes.js';
import { averageTreatmentEffect, manskiBounds, type Scm } from '../src/causal.js';

const ONE = rat(1n, 1n);
const ZERO = rat(0n, 1n);
const frac = (p: { num: bigint; den: bigint }): string => `${p.num}/${p.den}`;
const K = (...parts: string[]): string => parts.join('\u001f');

test('certified log2/entropy bounds enclose exact values and are tight', () => {
  const log8 = log2Bounds(rat(1n, 8n));
  assert.equal(frac(log8.lo), '-3/1');
  assert.equal(frac(log8.hi), '-3/1');
  const half = entropyBounds([rat(1n, 2n), rat(1n, 2n)]);
  assert.equal(frac(half.lo), '1/1');
  assert.equal(frac(half.hi), '1/1');
  const uniform3 = entropyBounds([rat(1n, 3n), rat(1n, 3n), rat(1n, 3n)]);
  const diff = uniform3.hi.num * uniform3.lo.den - uniform3.lo.num * uniform3.hi.den;
  assert.ok(diff > 0n);
  assert.ok(diff * 1000n < uniform3.lo.den * uniform3.hi.den, 'certified non-dyadic entropy width is tiny');
  const uniform4 = entropyBounds([rat(1n, 4n), rat(1n, 4n), rat(1n, 4n), rat(1n, 4n)]);
  const two = rat(2n, 1n);
  assert.ok(two.num * uniform4.lo.den >= uniform4.lo.num * two.den);
  assert.ok(two.num * uniform4.hi.den <= uniform4.hi.num * two.den);
  assert.deepEqual(entropyBounds([]), { lo: ZERO, hi: ZERO });
  assert.deepEqual(entropyBounds([ONE]), { lo: ZERO, hi: ZERO });

  const model: BayesModel = {
    variables: [{ name: 'R', values: ['yes', 'no'] }],
    factors: [cptFactor('R', ['yes', 'no'], [], {}, () => ({ yes: '1/2', no: '1/2' }))],
  };
  const post = infer(model, 'R');
  assert.equal(post.ok, true);
  assert.ok(post.entropyBounds);
  assert.ok(ONE.num * post.entropyBounds!.lo.den >= post.entropyBounds!.lo.num * ONE.den);
  assert.ok(ONE.num * post.entropyBounds!.hi.den <= post.entropyBounds!.hi.num * ONE.den);
});

test('bestRational continued fractions return the best bounded-denominator approximation', () => {
  assert.equal(frac(bestRational(rat(355n, 113n), 100n)), '22/7');
  assert.equal(frac(bestRational(rat(355n, 113n), 113n)), '355/113');
  assert.equal(frac(bestRational(rat(1n, 3n), 10n)), '1/3');
  assert.equal(frac(bestRational(rat(0n, 1n), 1n)), '0/1');
  assert.equal(frac(bestRational(rat(-355n, 113n), 100n)), '-22/7');
});

test('exact conjugate Beta-Bernoulli and compound credit stay rational', () => {
  const model = new BetaBernoulli(1n, 1n).observe(2n, 1n);
  assert.equal(frac(model.alpha), '3/1');
  assert.equal(frac(model.beta), '2/1');
  assert.equal(frac(model.mean()), '3/5');
  assert.equal(frac(model.predict()), '3/5');
  assert.equal(frac(model.marginal()), '1/12');
  const helper = betaBernoulli(2, 1);
  assert.equal(frac(helper.marginal), '1/12');
  assert.equal(frac(helper.predictive), '3/5');
  assert.equal(frac(new BetaBernoulli().update(true).mean()), '2/3');
  assert.equal(frac(new BetaBernoulli().update(false).mean()), '1/3');

  const credit = compoundCredit([rat(1n, 2n), { q: rat(1n, 2n), weight: rat(2n, 1n) }]);
  assert.equal(frac(credit.credit), '1/2');
  assert.equal(frac(credit.linear), '3/2');
  assert.equal(credit.count, 2);
  assert.equal(frac(compoundCredit([]).credit), '1/1');
  assert.throws(() => compoundCredit([rat(3n, 2n)]));
});

test('van der Corput radical inverse is exact and deterministic', () => {
  assert.equal(frac(vanDerCorput(0n)), '0/1');
  assert.equal(frac(vanDerCorput(1n)), '1/2');
  assert.equal(frac(vanDerCorput(2n)), '1/4');
  assert.equal(frac(vanDerCorput(3n)), '3/4');
  assert.equal(frac(vanDerCorput(4n)), '1/8');
  assert.equal(frac(vanDerCorput(1n, 3n)), '1/3');
  assert.equal(frac(vanDerCorput(2n, 3n)), '2/3');
  assert.equal(frac(vanDerCorput(3n, 3n)), '1/9');
});

test('betaBinomialEValue is exact, has null expectation 1 and fails closed', () => {
  const e = betaBinomialEValue(1n, 1n, { p1: '3/4' });
  assert.equal(e.ok, true);
  assert.equal(frac(e.eValue), frac(e));
  // Beta(1,1) sequence null: P0(s,f) = s! f! / (n+1)!; E0[p1^s(1-p1)^f/P0] = 1.
  const p1 = rat(3n, 4n);
  const q = rat(1n, 4n);
  // n=2: sequences: ss, sf, fs, ff.
  const nullSeq = (s: bigint, f: bigint): bigint => {
    const fact = (n: bigint): bigint => (n <= 1n ? 1n : n * fact(n - 1n));
    return fact(s) * fact(f);
  };
  // P0 per ordered sequence = full denominator fact(n+1) = 6 for n=2.
  const denom = 6n;
  let expectation = ZERO;
  for (const [s, f] of [[2n, 0n], [1n, 1n], [0n, 2n]] as const) {
    const count = s === 1n ? 2n : 1n;
    const p0 = rat(nullSeq(s, f), denom);
    const alt = mulR(rat(p1.num ** s, p1.den ** s), rat(q.num ** f, q.den ** f));
    const ratio = divR(alt, p0);
    expectation = addR(expectation, mulR(rat(count, 1n), mulR(p0, ratio)));
  }
  assert.equal(frac(expectation), '1/1');
  const strict = betaBinomialEValue(1n, 1n, { p1: '3/4', alphaLevel: '1/2' });
  assert.equal(strict.ok, true);
  assert.equal(strict.threshold ? frac(strict.threshold) : '', '2/1');
  assert.equal(typeof strict.sufficient, 'boolean');
  assert.equal(betaBinomialEValue(1n, 1n, { p1: '1' }).ok, false);
  assert.equal(betaBinomialEValue(1n, 1n, { alpha: '0' }).ok, false);
});

test('Manski bounds have width 1 for binary treatment/outcome and agree with SCM observations', () => {
  const obs = manskiBounds('3/4', '1/4', '1/2');
  assert.equal(obs.ok, true);
  assert.equal(frac(obs.lower!), '-1/4');
  assert.equal(frac(obs.upper!), '3/4');
  assert.equal(frac(obs.width!), '1/1');
  const share = manskiBounds({ p1: '3/4', p0: '1/4', treatmentShare: '1/2' });
  assert.equal(frac(share.lower!), '-1/4');

  const confounder: Scm = {
    name: 'confounder',
    variables: [
      { name: 'C', values: ['0', '1'] },
      { name: 'X', values: ['0', '1'] },
      { name: 'Y', values: ['0', '1'] },
    ],
    noises: [
      { name: 'uC', values: ['0', '1'], mass: { '0': '1/2', '1': '1/2' } },
      { name: 'uX', values: ['0', '1'], mass: { '0': '1/2', '1': '1/2' } },
    ],
    equations: [
      { variable: 'C', parents: [], noise: 'uC', table: { [K('0')]: '0', [K('1')]: '1' } },
      {
        variable: 'X', parents: ['C'], noise: 'uX',
        table: { [K('0', '0')]: '0', [K('0', '1')]: '1', [K('1', '0')]: '1', [K('1', '1')]: '1' },
      },
      {
        variable: 'Y', parents: ['X', 'C'],
        table: { [K('0', '0')]: '0', [K('0', '1')]: '0', [K('1', '0')]: '1', [K('1', '1')]: '0' },
      },
    ],
  };
  const bounds = manskiBounds(confounder, 'X', 'Y');
  assert.equal(bounds.ok, true);
  assert.equal(frac(bounds.width!), '1/1');
  assert.ok(bounds.lower && bounds.upper);
  const truth = averageTreatmentEffect(confounder, 'X', 'Y');
  assert.equal(truth.ok, true);
  assert.ok(truth.effect!.num * bounds.lower!.den >= bounds.lower!.num * truth.effect!.den,
    'true ATE lies inside no-assumption Manski bounds');
  assert.ok(truth.effect!.num * bounds.upper!.den <= bounds.upper!.num * truth.effect!.den);
});
