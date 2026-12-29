// Exact probabilistic intelligence layer: discrete BN inference, HMM dialogue
// tracking, calibration/information-gain active questioning, diagnostic
// feedback integration and probability-ranked code impact/resolution.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

import {
  cptFactor, infer, inferJoint, mapQuery, validateModel,
  type BayesModel,
} from '../src/bayes.js';
import {
  hmmForward, hmmSmooth, hmmViterbi, hmmPredictNext, hmmStep, validateHmm,
  type HmmModel,
} from '../src/hmm.js';
import {
  DIALOGUE_HMM, appendDialogueEvent, dialogueBelief, dialogueState,
  discourseContext, resetDialogue, DIALOGUE_STATES,
} from '../src/dialogue.js';
import {
  calibrationReport, activeQuestions, chooseBestQuestion, bayesUpdate,
  type QuestionModel,
} from '../src/calibration.js';
import { diagnoseFailure } from '../src/diagnosis.js';
import { analyzeFailure } from '../src/feedback.js';
import { candidatePosterior } from '../src/resolve.js';
import { analyzeApiImpact } from '../src/api-impact.js';
import { parseAny } from '../src/diff-parser.js';
import { parseSemantic } from '../src/semantic.js';

const frac = (p: { num: bigint; den: bigint }): string => `${p.num}/${p.den}`;

test('exact Bayes net: variable elimination, MAP and joint posterior are rational', () => {
  const vars = [
    { name: 'R', values: ['yes', 'no'] },
    { name: 'S', values: ['yes', 'no'] },
  ];
  const f1 = cptFactor('R', ['yes', 'no'], [], {}, () => ({ yes: '1/10', no: '9/10' }));
  const f2 = cptFactor('S', ['yes', 'no'], ['R'], { R: ['yes', 'no'] },
    (pa) => (pa.R === 'yes' ? { yes: '4/5', no: '1/5' } : { yes: '1/5', no: '4/5' }));
  const model: BayesModel = { variables: vars, factors: [f1, f2] };
  assert.equal(validateModel(model).ok, true);
  const post = infer(model, 'R', { S: 'yes' });
  assert.equal(post.ok, true);
  assert.equal(frac(post.distribution!.yes!.p), '4/13');
  assert.equal(frac(post.distribution!.no!.p), '9/13');
  assert.equal(frac(post.partition!), '13/50');
  const map = mapQuery(model, ['R'], { S: 'yes' });
  assert.equal(map.ok, true);
  assert.equal(map.assignment!.R, 'no');
  assert.equal(frac(map.p!), '9/13');
  const joint = inferJoint(model, ['R', 'S']);
  assert.equal(joint.ok, true);
  assert.equal(joint.assignments!.length, 4);
  const yesYes = joint.assignments!.find((a) => a.assignment.R === 'yes' && a.assignment.S === 'yes')!;
  assert.equal(frac(yesYes.p), '2/25');
  assert.ok(post.explanation && post.order && post.explanation.length >= 2);
});

test('exact HMM forward-backward, Viterbi, predictive and online filtering', () => {
  const model: HmmModel = {
    name: 'toy',
    states: ['A', 'B'],
    observations: ['x', 'y'],
    initial: { A: '3/4', B: '1/4' },
    transition: { A: { A: '4/5', B: '1/5' }, B: { A: '1/2', B: '1/2' } },
    emission: { A: { x: '3/4', y: '1/4' }, B: { x: '1/4', y: '3/4' } },
  };
  assert.equal(validateHmm(model).ok, true);
  const fwd = hmmForward(model, ['x']);
  assert.equal(fwd.ok, true);
  assert.equal(frac(fwd.distribution!.A!.p), '9/10');
  assert.equal(frac(fwd.distribution!.B!.p), '1/10');
  assert.equal(frac(fwd.sequenceProbability!), '5/8');

  const smooth = hmmSmooth(model, ['x', 'y']);
  assert.equal(smooth.ok, true);
  assert.equal(smooth.smoothed!.length, 2);
  for (const step of smooth.smoothed!) {
    const sum = step.distribution.A!.p.den * step.distribution.B!.p.den;
    const num = step.distribution.A!.p.num * step.distribution.B!.p.den
      + step.distribution.B!.p.num * step.distribution.A!.p.den;
    assert.equal(num, sum, 'smoothed distribution normalises to 1');
  }

  const vit = hmmViterbi(model, ['x', 'x']);
  assert.equal(vit.ok, true);
  assert.equal(vit.path!.length, 2);
  assert.ok(vit.path!.every((s) => s === 'A' || s === 'B'));

  const step = hmmStep(model, { A: '1/2', B: '1/2' }, 'x');
  assert.equal(step.ok, true);
  assert.equal(frac(step.distribution!.A!.p), '39/46');
  assert.equal(frac(step.distribution!.B!.p), '7/46');

  const next = hmmPredictNext(model, ['x']);
  assert.equal(next.ok, true);
  assert.ok(next.nextState === 'A' || next.nextState === 'B');
  assert.ok(next.nextObservation && next.stateDistribution);
  const obsSum = Object.values(next.nextObservation).reduce((a, b) => a + b.probability, 0);
  assert.ok(Math.abs(obsSum - 1) < 1e-5);

  // Invalid row sums fail closed.
  const bad = { ...model, initial: { A: '1/2', B: '1/2' }, emission: { ...model.emission, A: { x: '1/2', y: '1/2' } } };
  const vb = validateHmm({ ...bad, emission: { ...bad.emission, A: { x: '1/2', y: '1/4' } } });
  assert.equal(vb.ok, false);
});

test('dialogue HMM belief is deterministic and attached to discourse context', () => {
  resetDialogue();
  const session = 'prob-dialogue';
  appendDialogueEvent(session, {
    input: 'where is foo defined?',
    frame: parseSemantic('where is foo defined?'),
    decision: { mode: 'text', format: 'code', intent: 'code-fact', ops: 0, targets: [], outcome: 'ok' },
  });
  appendDialogueEvent(session, {
    input: 'read src/a.ts',
    frame: parseSemantic('read src/a.ts'),
    decision: { mode: 'tools', format: 'read', intent: 'read-file', ops: 1, targets: ['src/a.ts'], outcome: 'ok' },
  });
  const b1 = dialogueBelief(session);
  const b2 = dialogueBelief(session);
  assert.deepEqual(b1, b2);
  assert.equal(b1.ok, true);
  assert.deepEqual(b1.observations, ['question', 'edit']);
  assert.ok(b1.distribution && DIALOGUE_STATES.length === 5);
  assert.ok(Object.keys(b1.distribution).sort().join(',') === DIALOGUE_HMM.states.slice().sort().join(','));
  assert.ok(b1.viterbiPath && b1.viterbiPath.length === 2);
  assert.ok(b1.nextState);
  const ctx = discourseContext(session);
  assert.equal(ctx.belief?.ok, true);
  assert.equal(dialogueState(session).turn, 2);
  assert.equal(dialogueState(session).lastIntent, 'read-file');
});

test('exact proper scores, calibration bins and active information-gain question choice', () => {
  const report = calibrationReport([
    { p: '1/2', outcome: 1 },
    { p: '1/4', outcome: 0 },
  ]);
  assert.equal(report.ok, true);
  assert.equal(frac(report.brier), '5/32');
  assert.equal(frac(report.ece), '3/8');
  assert.equal(report.bins.length, 10);
  assert.ok(report.logLossBits && report.logLossBits.lo.den > 0n);
  assert.ok(report.logLossBits.hi.num * report.logLossBits.lo.den >= report.logLossBits.lo.num * report.logLossBits.hi.den);

  const prior = { H1: '1/2', H2: '1/2' };
  const questions: QuestionModel[] = [
    {
      id: 'perfect',
      likelihood: {
        H1: { yes: '1', no: '0' },
        H2: { yes: '0', no: '1' },
      },
    },
    {
      id: 'noise',
      likelihood: {
        H1: { yes: '1/2', no: '1/2' },
        H2: { yes: '1/2', no: '1/2' },
      },
    },
  ];
  const active = activeQuestions(prior, questions);
  assert.equal(active.ok, true);
  assert.equal(active.best?.id, 'perfect');
  assert.equal(active.best!.answers.length, 2);
  assert.equal(active.best!.answers[0]!.probability.num, 1n);
  assert.equal(frac(active.best!.answers[0]!.probability), '1/2');
  assert.ok(active.best!.midpoint.num > 0n);
  const chosen = chooseBestQuestion(prior, [...questions].reverse());
  assert.equal(chosen.best?.id, 'perfect');
  assert.deepEqual(activeQuestions(prior, questions), active);

  const upd = bayesUpdate({ H1: '1/2', H2: '1/2' }, { H1: '3/4', H2: '1/4' });
  assert.equal(upd.ok, true);
  assert.equal(frac(upd.posterior!.H1!.p), '3/4');
  assert.equal(frac(upd.evidenceProbability!), '1/2');
});

test('Bayesian failure diagnosis and active question selection are wired into feedback without changing actions', () => {
  const insight = analyzeFailure(
    { reason: 'ambiguous', content: 'Error: oldString appears 3 times in the file', path: 'src/a.ts' },
    { canAsk: true, canRead: true },
  );
  assert.equal(insight.action, 'ask');
  assert.equal(insight.probabilistic?.ok, true);
  assert.equal(insight.probabilistic?.topCause, 'ambiguous');
  assert.ok(insight.probabilistic?.bestQuestion?.id);
  assert.ok((insight.probabilistic?.questionResult?.questions.length ?? 0) >= 3);
  const again = analyzeFailure(
    { reason: 'ambiguous', content: 'Error: oldString appears 3 times in the file', path: 'src/a.ts' },
    { canAsk: true, canRead: true },
  );
  assert.deepEqual(again, insight, 'diagnosis and active choice are deterministic');

  const direct = diagnoseFailure({ reason: 'stale', guidance: 'File has been modified since read', tried: false });
  assert.equal(direct.ok, true);
  assert.equal(direct.topCause, 'stale');
  assert.ok(direct.causePosterior && direct.bestQuestion);
});

test('resolution candidate posterior and API impact probabilities stay exact and advisory', () => {
  const cands = [
    { path: 'src/a.ts', tier: 'exact', count: 1 },
    { path: 'src/b.ts', tier: 'loose', count: 1 },
  ];
  const post = candidatePosterior(cands);
  assert.equal(post.ok, true);
  assert.equal(post.top?.path, 'src/a.ts');
  assert.equal(frac(post.top!.p), '2/3');
  assert.equal(frac(post.rows[1]!.p), '1/3');
  assert.ok(post.entropyBits > 0 && post.entropyBits < 1.1);
  assert.match(post.explanation, /src\/a\.ts/);

  const root = mkdtempSync(join(tmpdir(), 'thaum-prob-api-'));
  const write = (rel: string, content: string): void => {
    const full = join(root, rel);
    mkdirSync(dirname(full), { recursive: true });
    writeFileSync(full, content);
  };
  write('src/util.ts', 'export function greet(name: string): string {\n  return "hi " + name;\n}\n');
  write('src/app.ts', 'import { greet } from "./util";\nexport function main() {\n  return greet("world");\n}\n');
  const diff = [
    '--- a/src/util.ts',
    '+++ b/src/util.ts',
    '@@ -1,3 +1,3 @@',
    '-export function greet(name: string): string {',
    '+export function greet(name: string, excited: boolean): string {',
    '   return "hi " + name;',
    ' }',
  ].join('\n');
  const report = analyzeApiImpact(parseAny(diff).ops, { root });
  assert.equal(report.indexReady, true);
  const site = report.changes[0]!.callSites[0]!;
  assert.match(String(site.impactProbability), /^\d+\/\d+$/);
  assert.ok(Number(site.impactProbabilityDecimal) > 0 && Number(site.impactProbabilityDecimal) < 1);
  assert.match(String(site.probabilityReason), /direct .*transitive/);
  assert.equal(site.file, 'src/app.ts');
});
