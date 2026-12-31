// P2 review regressions: MAP ties, inhibitory pruning, joint partition
// provenance, and automata cache/prefix containment.

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  cptFactor, inferJoint, mapQuery, type BayesModel,
} from '../src/bayes.js';
import { ClassicalConditioning } from '../src/behavior.js';
import { compiledGlob, pathContainmentVerdict } from '../src/automata.js';

const frac = (p: { num: bigint; den: bigint }): string => `${p.num}/${p.den}`;

test('mapQuery reports all tied argmax assignments', () => {
  const model: BayesModel = {
    variables: [{ name: 'R', values: ['yes', 'no'] }],
    factors: [cptFactor('R', ['yes', 'no'], [], {}, () => ({ yes: '1/2', no: '1/2' }))],
  };
  const map = mapQuery(model, ['R']);
  assert.equal(map.ok, true);
  assert.equal(map.tie, true);
  assert.equal(map.assignment?.R, 'no', 'deterministic sort tie-break still picks one best');
  assert.equal(map.ties?.length, 2);
  assert.equal(map.tiedAssignments?.length, 2);
  assert.deepEqual(map.ties?.map((t) => t.assignment.R).sort(), ['no', 'yes']);
  assert.equal(frac(map.ties![0]!.p), '1/2');
});

test('ClassicalConditioning.prune ranks by absolute strength and preserves strong inhibition', () => {
  const model = new ClassicalConditioning();
  model.condition(['strong'], 'us', { lambda: '-1/1', alpha: '1/1', beta: '1/1' });
  model.condition(['weak'], 'us', { lambda: '1/1', alpha: '1/4', beta: '1/4' });
  model.condition(['mid'], 'us', { lambda: '1/1', alpha: '1/2', beta: '1/2' });
  assert.ok(model.get('strong', 'us')!.strength.num < 0n);
  model.prune(1);
  assert.ok(model.get('strong', 'us'), 'strong inhibitory association survives');
  assert.equal(model.get('weak', 'us'), undefined);
  assert.equal(model.get('mid', 'us'), undefined);
});

test('inferJoint reports evidence partition separately from expanded partition', () => {
  const model: BayesModel = {
    variables: [
      { name: 'R', values: ['yes', 'no'] },
      { name: 'U', values: ['a', 'b'] },
    ],
    factors: [cptFactor('R', ['yes', 'no'], [], {}, () => ({ yes: '1/2', no: '1/2' }))],
  };
  const joint = inferJoint(model, ['U']);
  assert.equal(joint.ok, true);
  assert.equal(frac(joint.partition!), '1/1', 'evidence weight before uniform expansion');
  assert.equal(frac(joint.expandedPartition!), '2/1', 'expanded total includes the free variable domain');
  assert.equal(joint.assignments?.length, 2);
  assert.equal(frac(joint.assignments![0]!.p), '1/2');
});

test('automata cache compiled globs and use the provable root prefix fast path', () => {
  const a = compiledGlob('root/**');
  const b = compiledGlob('root/**');
  assert.equal(a, b, 'same pattern shares the compiled NFA');
  const root = process.cwd();
  const inside = pathContainmentVerdict('src/index.ts', root);
  assert.equal(inside.verdict, 'inside');
  assert.match(inside.reason, /prefix/);
  assert.equal(pathContainmentVerdict('../outside.ts', root).verdict, 'outside');
  assert.equal(pathContainmentVerdict('src/$FILE', root).verdict, 'unknown');
  assert.equal(pathContainmentVerdict('src/a.ts\0', root).verdict, 'unknown');
});
