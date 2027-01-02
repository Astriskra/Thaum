// P0 review regressions: scientific-notation probabilities, query fixed by
// evidence, Dempster conflict bookkeeping, and verified character intervals.

import test from 'node:test';
import assert from 'node:assert/strict';

import { parseProb, infer, inferJoint, cptFactor, type BayesModel } from '../src/bayes.js';
import { combine, decide, belief, vacuity, THETA, type Mass } from '../src/belief.js';
import { rat } from '../src/posterior.js';
import { commutes } from '../src/calculus.js';
import type { Op } from '../src/types.js';

const frac = (p: { num: bigint; den: bigint }): string => `${p.num}/${p.den}`;

test('P0-1: parseProb parses scientific notation exactly and fails closed on bad exponents', () => {
  assert.equal(frac(parseProb(1e-7)!), '1/10000000');
  assert.equal(frac(parseProb('1e-7')!), '1/10000000');
  assert.equal(frac(parseProb('1.5e2')!), '150/1');
  assert.equal(frac(parseProb('0.1')!), '1/10');
  assert.equal(parseProb('1e9999'), null);
  assert.equal(parseProb('not-a-probability'), null);
  assert.equal(parseProb(Number.NaN), null);
});

test('P0-2: infer and inferJoint reject a query fixed by evidence instead of returning uniform mass', () => {
  const vars = [
    { name: 'R', values: ['yes', 'no'] },
    { name: 'S', values: ['yes', 'no'] },
  ];
  const f1 = cptFactor('R', ['yes', 'no'], [], {}, () => ({ yes: '1/10', no: '9/10' }));
  const f2 = cptFactor('S', ['yes', 'no'], ['R'], { R: ['yes', 'no'] },
    (pa) => (pa.R === 'yes' ? { yes: '4/5', no: '1/5' } : { yes: '1/5', no: '4/5' }));
  const model: BayesModel = { variables: vars, factors: [f1, f2] };
  const post = infer(model, 'R', { R: 'yes' });
  assert.equal(post.ok, false);
  assert.match(post.reason || '', /fixed by the evidence/);
  assert.deepEqual(post.distribution, undefined);
  const joint = inferJoint(model, ['R'], { R: 'yes' });
  assert.equal(joint.ok, false);
  assert.match(joint.reason || '', /fixed by the evidence/);
  // Free queries still work.
  assert.equal(infer(model, 'S', { R: 'yes' }).ok, true);
});

test('P0-3: combine normalizes by this combination K only, not cumulative input conflict', () => {
  const a: Mass = { m: new Map([['p1', rat(1n, 2n)], [THETA, rat(1n, 2n)]]), conflict: rat(1n, 2n) };
  const b: Mass = { m: new Map([['p1', rat(1n, 2n)], [THETA, rat(1n, 2n)]]), conflict: rat(1n, 2n) };
  const combined = combine(a, b);
  assert.equal(frac(combined.conflict), '0/1');
  assert.equal(frac(combined.mass.lastConflict!), '0/1');
  assert.equal(frac(combined.mass.conflict), '1/1', 'cumulative conflict remains diagnostic');
  assert.equal(frac(belief(combined.mass, 'p1')), '3/4');
  assert.equal(frac(vacuity(combined.mass)), '1/4');
  const decision = decide(combined.mass, { minBelief: rat(1n, 2n), maxConflict: rat(1n, 4n) });
  assert.equal(decision.claim.status, 'proven', 'diagnostic cumulative conflict does not veto a clean last combination');
  assert.equal(decision.top, 'p1', 'a proven decision exposes its top placement');
  assert.equal(decision.candidate, 'p1');
  assert.equal(frac(decision.conflict), '1/1');
  assert.equal(frac(decision.lastConflict!), '0/1');
});

test('P0-4: commutes refuses same-line updates and verifies real content intervals', () => {
  const line = `alpha ${'x'.repeat(40)} beta\n`;
  const update = (path: string, oldText: string, newText: string): Op => ({
    kind: 'update',
    path,
    hunks: [{
      header: null,
      startOld: null,
      startNew: null,
      changes: [{ type: 'del', text: oldText }, { type: 'add', text: newText }],
    }],
  });
  const sameLine = commutes(
    update('a.txt', 'alpha', 'ALPHA'),
    update('a.txt', 'beta', 'BETA'),
    { files: { 'a.txt': line } },
  );
  assert.notEqual(sameLine.status, 'proven');
  assert.equal(sameLine.status, 'unknown');

  const separated = commutes(
    update('b.txt', 'alpha', 'ALPHA'),
    update('b.txt', 'beta', 'BETA'),
    { files: { 'b.txt': 'alpha\nmiddle\nbeta\n' } },
  );
  assert.equal(separated.status, 'proven');
  assert.ok(separated.evidence?.some((e) => e.kind === 'disjoint-ranges'));
});
