import test from 'node:test';
import assert from 'node:assert/strict';
import {
  infer, inferWithADD, inferJoint, cptFactor, parseProb,
  ASSIGN_SEP, type BayesModel,
} from '../src/bayes.js';
import { mulR, addR, divR, rat, type Rational } from '../src/posterior.js';
import { hmmForward, hmmSmooth, validateHmm, type HmmModel } from '../src/hmm.js';
import { globContains, globEquivalent } from '../src/automata.js';
import { calcExpression } from '../src/calc.js';
import { contextWindow } from '../src/context.js';

const frac = (p: Rational): string => `${p.num}/${p.den}`;

function bruteForce(model: BayesModel, evidence: Record<string, string>): Array<{ assignment: Record<string, string>; weight: Rational }> {
  const values = model.variables.map((v) => v.values);
  const names = model.variables.map((v) => v.name);
  const out: Array<{ assignment: Record<string, string>; weight: Rational }> = [];
  const walk = (i: number, assignment: Record<string, string>): void => {
    if (i === names.length) {
      let w = rat(1n, 1n);
      for (const f of model.factors) {
        const key = f.scope.length ? f.scope.map((s) => assignment[s]!).join(ASSIGN_SEP) : '';
        const p = parseProb(f.table[key]!);
        if (!p) throw new Error(`bad test probability at ${key}`);
        w = mulR(w, p);
      }
      out.push({ assignment: { ...assignment }, weight: w });
      return;
    }
    const name = names[i]!;
    if (name in evidence) {
      walk(i + 1, { ...assignment, [name]: evidence[name]! });
      return;
    }
    for (const value of values[i]!) walk(i + 1, { ...assignment, [name]: value });
  };
  walk(0, {});
  return out;
}

const model: BayesModel = {
  name: 'mixed-radix-differential',
  variables: [
    { name: 'A', values: ['a0', 'a1'] },
    { name: 'B', values: ['b0', 'b1', 'b2'] },
    { name: 'C', values: ['c0', 'c1'] },
  ],
  factors: [
    cptFactor('A', ['a0', 'a1'], [], {}, () => ({ a0: '1/3', a1: '2/3' })),
    cptFactor('B', ['b0', 'b1', 'b2'], ['A'], { A: ['a0', 'a1'] }, (pa) => (
      pa.A === 'a0'
        ? { b0: '1/2', b1: '1/3', b2: '1/6' }
        : { b0: '1/5', b1: '1/5', b2: '3/5' }
    )),
    cptFactor('C', ['c0', 'c1'], ['B'], { B: ['b0', 'b1', 'b2'] }, (pa) => {
      if (pa.B === 'b0') return { c0: '3/4', c1: '1/4' };
      if (pa.B === 'b1') return { c0: '1/2', c1: '1/2' };
      return { c0: '1/4', c1: '3/4' };
    }),
    { scope: [], table: { '': '2/3' } },
  ],
};

test('B1: dense mixed-radix inference matches brute-force and ADD implementations', () => {
  const evidenceCases: Array<Record<string, string>> = [{}, { B: 'b1' }, { A: 'a0', C: 'c1' }];
  for (const evidence of evidenceCases) {
    const rows = bruteForce(model, evidence);
    let total = rat(0n, 1n);
    for (const row of rows) total = addR(total, row.weight);
    for (const query of ['A', 'B', 'C']) {
      const dense = infer(model, query, evidence);
      const add = inferWithADD(model, query, evidence);
      if (query in evidence) {
        assert.equal(dense.ok, false);
        assert.equal(add.ok, false);
        assert.match(dense.reason || '', /fixed by the evidence/);
        continue;
      }
      assert.equal(dense.ok, true);
      assert.equal(add.ok, true);
      assert.equal(frac(dense.partition!), frac(total), `partition ${query} ${JSON.stringify(evidence)}`);
      assert.equal(frac(add.partition!), frac(dense.partition!));
      for (const value of model.variables.find((v) => v.name === query)!.values) {
        let weight = rat(0n, 1n);
        for (const row of rows) if (row.assignment[query] === value) weight = addR(weight, row.weight);
        const expected = divR(weight, total);
        assert.equal(frac(dense.distribution![value]!.p), frac(expected), `${query}=${value}`);
        assert.equal(frac(add.distribution![value]!.p), frac(expected), `ADD ${query}=${value}`);
      }
    }
  }
});

test('B2: dense inferJoint matches brute-force assignment weights and expansions', () => {
  const evidence = { B: 'b1' };
  const rows = bruteForce(model, evidence);
  let total = rat(0n, 1n);
  for (const row of rows) total = addR(total, row.weight);
  const joint = inferJoint(model, ['A', 'C'], evidence);
  assert.equal(joint.ok, true);
  assert.equal(frac(joint.partition!), frac(total));
  assert.equal(frac(joint.expandedPartition!), frac(total));
  assert.equal(joint.assignments!.length, 4);
  for (const item of joint.assignments!) {
    let weight = rat(0n, 1n);
    for (const row of rows) {
      if (row.assignment.A === item.assignment.A && row.assignment.C === item.assignment.C) {
        weight = addR(weight, row.weight);
      }
    }
    assert.equal(frac(item.p), frac(divR(weight, total)));
  }
});

test('B3: compiled HMM cache stays exact across calls and distinguishes model objects', () => {
  const a: HmmModel = {
    states: ['S0', 'S1'], observations: ['o0', 'o1'],
    initial: { S0: '3/4', S1: '1/4' },
    transition: { S0: { S0: '4/5', S1: '1/5' }, S1: { S0: '1/2', S1: '1/2' } },
    emission: { S0: { o0: '3/4', o1: '1/4' }, S1: { o0: '1/4', o1: '3/4' } },
  };
  const b: HmmModel = { ...a, initial: { S0: '1/4', S1: '3/4' } };
  assert.equal(validateHmm(a).ok, true);
  assert.equal(validateHmm(b).ok, true);
  const fa = hmmForward(a, ['o0', 'o1']);
  const fb = hmmForward(b, ['o0', 'o1']);
  assert.equal(fa.ok, true);
  assert.equal(fb.ok, true);
  assert.notEqual(frac(fa.sequenceProbability!), frac(fb.sequenceProbability!));
  const smooth = hmmSmooth(a, ['o0', 'o1']);
  assert.equal(smooth.ok, true);
  assert.equal(frac(smooth.sequenceProbability!), frac(fa.sequenceProbability!));
  assert.match(hmmForward(a, ['missing']).reason || '', /not in the HMM emission vocabulary/);
});

test('B4: antichain containment preserves exact glob language verdicts', () => {
  assert.equal(globEquivalent('src/*.ts', 'src/*.js'), false);
  assert.equal(globContains('src/*.ts', 'src/**'), false);
  assert.equal(globContains('src/**', 'src/*.ts'), true);
  assert.equal(globEquivalent('a/*/c', 'a/*/c'), true);
  assert.equal(globContains('a/**', 'a/*'), true);
  assert.equal(globContains('a/*', 'a/**'), false);
  assert.equal(globContains('a/**/b/*.ts', 'a/**/*.ts', 1), 'unknown');
});

test('B5: legacy CalcShape.equation and context source labels are removed', () => {
  for (const input of ['2 + 2', '2 + 2 = 4', '2 + 2 = other']) {
    const shape = calcExpression(input);
    assert.ok(shape);
    assert.equal('equation' in shape, false);
  }
  assert.equal(calcExpression('2 + 2 = 4')!.kind, 'equation');
  assert.equal(calcExpression('2 + 2 = other')!.kind, 'bad-equation');
  assert.equal(contextWindow({}).source, 'fallback');
  assert.equal(contextWindow({ contextWindow: 128000, contextWindowExplicit: true }).source, 'user-config');
  assert.equal(contextWindow({ contextWindow: 128000 }).source, 'fallback');
  assert.equal(contextWindow({ advertisedContext: 64000 }).source, 'provider-metadata');
});
