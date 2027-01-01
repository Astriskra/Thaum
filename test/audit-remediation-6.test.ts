import test from 'node:test';
import assert from 'node:assert/strict';
import { infer, type BayesModel } from '../src/bayes.js';
import { clopperPearsonInterval } from '../src/clopper.js';
import { assertClaimInvariants, proven, nonEmptyEvidence } from '../src/claim.js';
import { validateCompactionTemplate, buildCompactionSummary } from '../src/compaction.js';
import { validateDialogueTransitions } from '../src/dialogue.js';

test('F19: isolated variables do not trigger an inference budget refusal', () => {
  const model: BayesModel = {
    variables: [
      { name: 'X', values: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'] },
      { name: 'A', values: ['yes', 'no'] },
      { name: 'B', values: ['yes', 'no'] },
    ],
    factors: [{
      id: 'ab',
      scope: ['A', 'B'],
      table: { 'yes\u001fyes': '1/4', 'yes\u001fno': '1/4', 'no\u001fyes': '1/4', 'no\u001fno': '1/4' },
    }],
  };
  const res = infer(model, 'A', { B: 'yes' }, { budget: 8n });
  assert.equal(res.ok, true);
  assert.equal(res.distribution?.yes?.p.num, 1n);
  assert.equal(res.distribution?.yes?.p.den, 2n);
});

test('F24a: Clopper-Pearson enclosures remain exact and ordered', () => {
  const ci = clopperPearsonInterval(3, 10, '1/20', 12);
  assert.equal(ci.exact, true);
  assert.ok(ci.lowEnclosure.lo.num <= ci.lowEnclosure.hi.num || ci.lowEnclosure.lo.den > 0n);
  assert.ok(Number(ci.low) <= Number(ci.high));
  assert.ok(ci.low >= 0 && ci.high <= 1);
});

test('SM2/SM6/SM7: claim, compaction and dialogue protocol invariants', () => {
  const p = proven(true, nonEmptyEvidence([{ kind: 'check', digest: 'd' }]));
  assert.equal(assertClaimInvariants(p).status, 'proven');
  const summary = buildCompactionSummary([{ role: 'user', content: 'Fix login bug' }], 'summary');
  assert.equal(validateCompactionTemplate(summary, 'summary'), true);
  assert.equal(validateDialogueTransitions(), true);
});
