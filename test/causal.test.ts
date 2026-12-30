// Exact causal inference tests: confounder, front-door, counterfactual,
// do-calculus and exact constraint-based discovery.

import test from 'node:test';
import assert from 'node:assert/strict';
import {
  compileScm,
  observe,
  interventional,
  backdoorAdjustment,
  backdoorSets,
  frontDoorAdjustment,
  identifyEffect,
  counterfactual,
  doCalculusRule,
  averageTreatmentEffect,
  type Scm,
} from '../src/causal.js';
import { discoverFromModel } from '../src/causal-discovery.js';

const frac = (p: { num: bigint; den: bigint }): string => `${p.num}/${p.den}`;
const K = (...parts: string[]): string => parts.join('\u001f');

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
      variable: 'X',
      parents: ['C'],
      noise: 'uX',
      table: { [K('0', '0')]: '0', [K('0', '1')]: '1', [K('1', '0')]: '1', [K('1', '1')]: '1' },
    },
    {
      variable: 'Y',
      parents: ['X', 'C'],
      table: { [K('0', '0')]: '0', [K('0', '1')]: '0', [K('1', '0')]: '1', [K('1', '1')]: '0' },
    },
  ],
};

test('association is not intervention on a confounder', () => {
  const obs = observe(confounder, 'Y', { X: '1' });
  assert.equal(obs.ok, true);
  assert.equal(frac(obs.distribution!['1']!.p), '1/3');
  const cut = interventional(confounder, { X: '1' }, 'Y');
  assert.equal(cut.ok, true);
  assert.equal(frac(cut.distribution!['1']!.p), '1/2');
  const bd = backdoorAdjustment(confounder, 'X', 'Y', ['C'], '1');
  assert.equal(bd.ok, true);
  assert.equal(frac(bd.distribution!['1']!.p), '1/2');
});

test('the backdoor search finds the confounder and refuses a descendant', () => {
  const sets = backdoorSets(confounder, 'X', 'Y');
  assert.equal(sets.ok, true);
  assert.deepEqual(sets.sets, [['C']]);
});

test('front-door adjustment recovers the interventional distribution', () => {
  const frontDoor: Scm = {
    name: 'front-door',
    variables: [
      { name: 'U', values: ['0', '1'] },
      { name: 'X', values: ['0', '1'] },
      { name: 'M', values: ['0', '1'] },
      { name: 'Y', values: ['0', '1'] },
    ],
    noises: [
      { name: 'uU', values: ['0', '1'], mass: { '0': '1/2', '1': '1/2' } },
      { name: 'uX', values: ['0', '1'], mass: { '0': '1/2', '1': '1/2' } },
    ],
    equations: [
      { variable: 'U', parents: [], noise: 'uU', table: { [K('0')]: '0', [K('1')]: '1' } },
      {
        variable: 'X',
        parents: ['U'],
        noise: 'uX',
        table: { [K('0', '0')]: '0', [K('0', '1')]: '1', [K('1', '0')]: '1', [K('1', '1')]: '1' },
      },
      { variable: 'M', parents: ['X'], table: { [K('0')]: '0', [K('1')]: '1' } },
      {
        variable: 'Y',
        parents: ['M', 'U'],
        table: { [K('0', '0')]: '0', [K('0', '1')]: '0', [K('1', '0')]: '0', [K('1', '1')]: '1' },
      },
    ],
  };
  const obs = observe(frontDoor, 'Y', { X: '1' });
  assert.equal(frac(obs.distribution!['1']!.p), '2/3');
  const truth = interventional(frontDoor, { X: '1' }, 'Y');
  assert.equal(frac(truth.distribution!['1']!.p), '1/2');
  const fd = frontDoorAdjustment(frontDoor, 'X', 'Y', ['M'], '1');
  assert.equal(fd.ok, true);
  assert.equal(frac(fd.distribution!['1']!.p), '1/2');
  const identified = identifyEffect(frontDoor, 'X', 'Y', '1', { observed: ['X', 'M', 'Y'] });
  assert.equal(identified.ok, true);
  assert.equal(identified.method, 'front-door');
  assert.equal(frac(identified.distribution!['1']!.p), '1/2');
});

test('a counterfactual is the exact weighted sum over exogenous worlds', () => {
  const cf: Scm = {
    name: 'counterfactual',
    variables: [
      { name: 'U', values: ['0', '1'] },
      { name: 'X', values: ['0', '1'] },
      { name: 'Y', values: ['0', '1'] },
    ],
    noises: [
      { name: 'uU', values: ['0', '1'], mass: { '0': '1/2', '1': '1/2' } },
      { name: 'uY', values: ['0', '1'], mass: { '0': '1/2', '1': '1/2' } },
    ],
    equations: [
      { variable: 'U', parents: [], noise: 'uU', table: { [K('0')]: '0', [K('1')]: '1' } },
      { variable: 'X', parents: ['U'], table: { [K('0')]: '0', [K('1')]: '1' } },
      {
        variable: 'Y',
        parents: ['X'],
        noise: 'uY',
        table: { [K('0', '0')]: '0', [K('0', '1')]: '1', [K('1', '0')]: '1', [K('1', '1')]: '1' },
      },
    ],
  };
  const res = counterfactual(cf, { query: 'Y', evidence: { Y: '1' }, do: { X: '0' } });
  assert.equal(res.ok, true);
  assert.equal(frac(res.distribution!['0']!.p), '1/3');
  assert.equal(frac(res.distribution!['1']!.p), '2/3');
  assert.equal(res.consistency!.ok, true);
  assert.equal(res.worlds!.length, 3);
});

test('do-calculus rules are checked in the mutilated graph', () => {
  const rule1 = doCalculusRule(confounder, 1, ['X'], ['Y'], ['C'], []);
  assert.equal(rule1.applies, false);
  const rule2 = doCalculusRule(confounder, 2, ['X'], ['Y'], ['C'], []);
  assert.equal(rule2.applies, true);
  // Rule 3 deletes arrows into Z(W), not out of it; C still causes Y directly,
  // so removing do(C) would change Y and the rule must refuse.
  const rule3Confounder = doCalculusRule(confounder, 3, ['X'], ['Y'], ['C'], []);
  assert.equal(rule3Confounder.applies, false);

  // A simple chain C -> X -> Y has no residual Z -> Y path after do(X);
  // deleting arrows into X leaves (Y ⟂ C | X), so rule 3 applies.
  const chainScm: Scm = {
    name: 'rule3-chain',
    variables: [
      { name: 'C', values: ['0', '1'] },
      { name: 'X', values: ['0', '1'] },
      { name: 'Y', values: ['0', '1'] },
    ],
    noises: [],
    equations: [
      { variable: 'C', parents: [], table: {} },
      { variable: 'X', parents: ['C'], table: {} },
      { variable: 'Y', parents: ['X'], table: {} },
    ],
  };
  const rule3 = doCalculusRule(chainScm, 3, ['X'], ['Y'], ['C'], []);
  assert.equal(rule3.applies, true);
});

test('the ATE is a difference of two interventional means', () => {
  const ate = averageTreatmentEffect(confounder, 'X', 'Y');
  assert.equal(ate.ok, true);
  assert.equal(frac(ate.effect!), '1/2');
});

test('discovery recovers a chain skeleton and orients a collider', () => {
  const chain: Scm = {
    name: 'chain',
    variables: [
      { name: 'A', values: ['0', '1'] },
      { name: 'B', values: ['0', '1'] },
      { name: 'C', values: ['0', '1'] },
    ],
    noises: [
      { name: 'uA', values: ['0', '1'], mass: { '0': '1/2', '1': '1/2' } },
      { name: 'uB', values: ['0', '1'], mass: { '0': '1/2', '1': '1/2' } },
      { name: 'uC', values: ['0', '1'], mass: { '0': '1/2', '1': '1/2' } },
    ],
    equations: [
      { variable: 'A', parents: [], noise: 'uA', table: { [K('0')]: '0', [K('1')]: '1' } },
      {
        variable: 'B',
        parents: ['A'],
        noise: 'uB',
        table: { [K('0', '0')]: '0', [K('0', '1')]: '1', [K('1', '0')]: '1', [K('1', '1')]: '1' },
      },
      {
        variable: 'C',
        parents: ['B'],
        noise: 'uC',
        table: { [K('0', '0')]: '0', [K('0', '1')]: '1', [K('1', '0')]: '1', [K('1', '1')]: '1' },
      },
    ],
  };
  const compiled = compileScm(chain);
  assert.equal(compiled.ok, true);
  const disc = discoverFromModel(compiled.model);
  assert.equal(disc.ok, true);
  assert.deepEqual(disc.skeleton, { A: ['B'], B: ['A', 'C'], C: ['B'] });
  assert.deepEqual(disc.directed, []);
  const collider: Scm = {
    name: 'collider',
    variables: [
      { name: 'A', values: ['0', '1'] },
      { name: 'B', values: ['0', '1'] },
      { name: 'C', values: ['0', '1'] },
    ],
    noises: [
      { name: 'uA', values: ['0', '1'], mass: { '0': '1/2', '1': '1/2' } },
      { name: 'uB', values: ['0', '1'], mass: { '0': '1/2', '1': '1/2' } },
    ],
    equations: [
      { variable: 'A', parents: [], noise: 'uA', table: { [K('0')]: '0', [K('1')]: '1' } },
      { variable: 'B', parents: [], noise: 'uB', table: { [K('0')]: '0', [K('1')]: '1' } },
      {
        variable: 'C',
        parents: ['A', 'B'],
        table: { [K('0', '0')]: '0', [K('0', '1')]: '1', [K('1', '0')]: '1', [K('1', '1')]: '1' },
      },
    ],
  };
  const cc = compileScm(collider);
  assert.ok(cc.ok);
  const cd = discoverFromModel(cc.model);
  assert.equal(cd.ok, true);
  assert.deepEqual(cd.skeleton, { A: ['C'], B: ['C'], C: ['A', 'B'] });
  assert.ok(cd.directed!.includes('A->C'));
  assert.ok(cd.directed!.includes('B->C'));
});
