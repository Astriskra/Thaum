// Exact rational behaviorism: Rescorla-Wagner classical conditioning (blocking,
// extinction, spontaneous recovery, habituation, generalization), deterministic
// operant schedules/shaping/token economy, persistent hash-chained state and
// feedback/repair integration.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  ClassicalConditioning, OperantConditioning, abcRecord,
} from '../src/behavior.js';
import {
  loadBehavior, recordBehaviorEvent, saveBehavior, behaviorSummary, behaviorText,
  recommendBehavior, behaviorShapingAdvice, rebuildBehaviorFromMetrics,
} from '../src/behavior-store.js';
import { auditLearning } from '../src/learn-store.js';
import { rat } from '../src/posterior.js';
import { analyzeFailure } from '../src/feedback.js';
import { rankedRepairStrategies } from '../src/cases.js';

const frac = (p: { num: bigint; den: bigint }): string => `${p.num}/${p.den}`;
const tempRoot = (): string => mkdtempSync(join(tmpdir(), 'thaum-beh-'));

test('Rescorla-Wagner acquisition, compound blocking, extinction and spontaneous recovery are exact rationals', () => {
  const model = new ClassicalConditioning();
  const r = model.condition(['tone'], 'food', {}, 4);
  assert.equal(frac(model.get('tone', 'food')!.strength), '175/256');
  assert.equal(model.get('tone', 'food')!.trials, 4);
  assert.match(r.explanation, /R-W P=37\/64 λ=1\/1/);

  // Blocking: pretrain A to asymptote, then pair compound A+B with the same US.
  const block = new ClassicalConditioning();
  block.condition(['A'], 'food', {}, 20);
  block.condition(['A', 'B'], 'food', {}, 1);
  const bStrength = block.get('B', 'food')!.strength;
  assert.equal(bStrength.num > 0n, true);
  assert.equal(Number(bStrength.num) / Number(bStrength.den) < 0.001, true);
  assert.equal(block.get('A', 'food')!.trials, 21);

  // Extinction loses strength and spontaneous recovery restores a quarter of it.
  const ext = new ClassicalConditioning();
  ext.condition(['tone'], 'food', {}, 4);
  ext.extinguish(['tone'], 'food', {}, 2);
  assert.equal(frac(ext.get('tone', 'food')!.strength), '1575/4096');
  assert.equal(frac(ext.get('tone', 'food')!.extinctLost), '1225/4096');
  const recovery = ext.spontaneousRecovery(['tone'], 'food', 1, rat(1n, 4n));
  assert.equal(frac(recovery.recovered), '1225/16384');
  assert.equal(frac(ext.get('tone', 'food')!.strength), '7525/16384');
  assert.equal(frac(ext.get('tone', 'food')!.extinctLost), '3675/16384');

  // Habituation decays, dishabituation restores the baseline.
  const h1 = ext.habituate('noise', 2, rat(3n, 4n));
  assert.equal(frac(h1.intensity), '9/16');
  assert.equal(frac(ext.dishabituate('noise').intensity), '1/1');

  // Generalization gradient and discrimination training.
  const general = new ClassicalConditioning();
  general.condition(['tone'], 'food', {}, 4);
  assert.equal(frac(general.generalizedResponse('food', { tone: rat(1n, 2n) })), '175/512');
  const disc = general.discrimination(['tone'], 'food', ['bell'], 'food', 2);
  assert.equal(disc.plus.length, 2);
  assert.equal(disc.minus.length, 2);
  assert.match(disc.explanation, /discrimination 2 trial/);
});

test('operant reinforcement, punishment, extinction, schedules, token economy and shaping are deterministic', () => {
  const model = new OperantConditioning(rat(1n, 2n));
  model.consequence('ctx', 'reread', 'reinforcement', 1);
  assert.equal(frac(model.get('ctx', 'reread')!.strength), '1/2');
  model.consequence('ctx', 'reread', 'reinforcement', 1);
  assert.equal(frac(model.get('ctx', 'reread')!.strength), '3/4');
  model.consequence('ctx', 'reread', 'punishment', 1);
  assert.equal(frac(model.get('ctx', 'reread')!.strength), '3/8');
  model.consequence('ctx', 'reread', 'extinction', 0);
  assert.equal(frac(model.get('ctx', 'reread')!.strength), '3/16');
  assert.equal(model.choose('ctx', ['ask', 'reread']).action, 'reread');

  // Fixed ratio 3 and variable ratio [2,3].
  const fr = new OperantConditioning(rat(1n, 2n));
  const frDelivered = [1, 2, 3, 4, 5, 6].map(() => fr.respond('c', 'r', { type: 'fixed-ratio', value: 3 }).delivered);
  assert.deepEqual(frDelivered, [false, false, true, false, false, true]);
  const vr = new OperantConditioning(rat(1n, 2n));
  const vrDelivered = [1, 2, 3, 4, 5].map(() => vr.respond('c', 'r', { type: 'variable-ratio', pattern: [2, 3] }).delivered);
  assert.deepEqual(vrDelivered, [false, true, false, false, true]);
  // Fixed interval 2 and variable interval [1,3].
  const fi = new OperantConditioning(rat(1n, 2n));
  const fiDelivered = [1, 2, 3, 4].map(() => fi.respond('c', 'r', { type: 'fixed-interval', value: 2 }).delivered);
  assert.deepEqual(fiDelivered, [false, true, false, true]);
  const vi = new OperantConditioning(rat(1n, 2n));
  const viDelivered = [1, 2, 3, 4].map(() => vi.respond('c', 'r', { type: 'variable-interval', pattern: [1, 3] }).delivered);
  assert.deepEqual(viDelivered, [true, false, false, true]);

  // Token economy and response cost.
  const tokens = new OperantConditioning(rat(1n, 2n));
  tokens.reinforce('c', 'a', 1);
  assert.equal(frac(tokens.get('c', 'a')!.tokens), '1/1');
  assert.equal(frac(tokens.get('c', 'a')!.strength), '1/2');
  const cost = tokens.spendTokens('c', 'a', 1);
  assert.equal(frac(cost.spent), '1/1');
  assert.equal(frac(tokens.get('c', 'a')!.tokens), '0/1');
  assert.equal(frac(tokens.get('c', 'a')!.strength), '1/4');
  assert.match(cost.explanation, /response cost 1\/1\/1\/1/);

  // Shaping: successive approximations advance only after threshold is met.
  const shape = new OperantConditioning(rat(1n, 2n));
  const chain = ['a', 'b'];
  assert.equal(shape.shapingPlan('c', chain, { threshold: rat(1n, 2n) }).nextResponse, 'a');
  const step1 = shape.trainShapingStep('c', chain, { threshold: rat(1n, 2n) }, 1);
  assert.equal(step1.reinforced, 'a');
  assert.equal(step1.plan.nextResponse, 'b');
  assert.equal(frac(shape.get('c', 'a')!.strength), '1/2');
  shape.trainShapingStep('c', chain, { threshold: rat(1n, 2n) }, 1);
  const done = shape.shapingPlan('c', chain, { threshold: rat(1n, 2n) });
  assert.equal(done.ready, true);
  assert.equal(done.nextResponse, null);

  const abc = abcRecord('not_found', 'reread', 'rejection', 'punishment');
  assert.match(abc.effect, /less likely/);
});

test('persistent behavior store is hash-chained, superseding, fail-closed and deterministic', () => {
  const root = tempRoot();
  assert.equal(loadBehavior(root).loaded, false);
  const ev = recordBehaviorEvent(root, {
    context: 'edit:not_found', response: 'reread', kind: 'reinforcement', magnitude: 1,
  });
  assert.equal(ev.ok, true);
  assert.equal(frac(ev.strength!), '1/2');
  const loaded = loadBehavior(root);
  assert.equal(loaded.ok, true);
  assert.equal(loaded.loaded, true);
  assert.equal(frac(loaded.operant.get('edit:not_found', 'reread')!.strength), '1/2');
  assert.equal(frac(loaded.classical.get('edit:not_found', 'success')!.strength), '1/4');
  assert.equal(auditLearning(root).ok, true);
  assert.equal(auditLearning(root).entries, 1);

  const summary = behaviorSummary(root);
  assert.equal(summary.ok, true);
  assert.equal(summary.loaded, true);
  assert.equal(summary.classical.associations.length, 1);
  assert.equal(summary.strongest?.response, 'reread');
  assert.match(behaviorText(summary), /strongest response edit:not_found\/reread/);
  const rec = recommendBehavior(root, { context: 'edit:not_found', candidates: ['ask', 'reread'] });
  assert.equal(rec.ok, true);
  assert.equal(rec.action, 'reread');
  assert.equal(rec.source, 'operant-behaviorist');
  assert.equal(rec.strength, '1/2');
  const shape = behaviorShapingAdvice(root, 'edit:not_found', ['reread', 'verify'], { threshold: rat(1n, 2n) });
  assert.equal(shape.ok, true);
  assert.equal(shape.plan?.nextResponse, 'verify');

  // A second event appends a superseding row; snapshots remain JSON-safe.
  const ev2 = recordBehaviorEvent(root, {
    context: 'edit:not_found', response: 'reread', kind: 'reinforcement', magnitude: 1,
  });
  assert.equal(ev2.ok, true);
  assert.equal(frac(loadBehavior(root).operant.get('edit:not_found', 'reread')!.strength), '3/4');
  assert.equal(auditLearning(root).entries, 2);
  const saved = saveBehavior(root, new ClassicalConditioning(), new OperantConditioning(), {}, { now: 0 });
  assert.equal(saved.ok, true);
  const summary2 = behaviorSummary(root);
  assert.equal(Object.keys(summary2.operant.contexts).length, 0);
  // Deterministic repeated summary.
  assert.deepEqual(behaviorSummary(root), behaviorSummary(root));

  // Ledger rebuild is idempotent and deterministic on an empty ledger.
  const rebuilt = rebuildBehaviorFromMetrics(root);
  assert.equal(rebuilt.ok, true);
  assert.equal(rebuilt.events, 0);
  const rebuilt2 = rebuildBehaviorFromMetrics(root);
  assert.equal(rebuilt2.ok, true);
  assert.equal(rebuilt2.events, 0);
  assert.deepEqual(rebuilt.summary?.operant, rebuilt2.summary?.operant);

  // Corrupt store fails closed with an explicit error.
  const broken = tempRoot();
  mkdirSync(join(broken, '.thaum'), { recursive: true });
  writeFileSync(join(broken, '.thaum', 'learning.jsonl'), 'not-json\n');
  const bad = loadBehavior(broken);
  assert.equal(bad.ok, false);
  assert.match(bad.error || '', /not JSON|learning store/);
  assert.equal(behaviorSummary(broken).ok, false);
  assert.equal(recordBehaviorEvent(broken, { context: 'c', response: 'r', kind: 'reinforcement' }).ok, false);
});

test('behaviorism integrates with failure ABC, operant advice and repair strategy ranking', () => {
  const insight = analyzeFailure({ reason: 'not_found', content: 'oldString not found' }, { canRead: true });
  assert.equal(insight.abc?.valence, 'reinforcement');
  assert.equal(insight.abc?.behavior, insight.action);
  assert.match(insight.abc?.effect || '', /more likely/);

  const model = new OperantConditioning(rat(1n, 2n));
  model.reinforce('not_found', 'reread', 1);
  const advised = analyzeFailure(
    { reason: 'not_found', content: 'oldString not found' },
    { behaviorModel: model, behaviorContext: 'not_found', canRead: true },
  );
  assert.equal(advised.behavioral?.suggestedAction, 'reread');
  assert.equal(advised.behavioral?.strength, '1/2');
  assert.equal(advised.behavioral?.source, 'operant-behaviorist');

  const root = tempRoot();
  // Reinforce `ask` for edit:not_found; behavior ordering should promote it.
  recordBehaviorEvent(root, { context: 'edit:not_found', response: 'ask', kind: 'reinforcement', magnitude: 1 });
  recordBehaviorEvent(root, { context: 'edit:not_found', response: 'ask', kind: 'reinforcement', magnitude: 1 });
  recordBehaviorEvent(root, { context: 'edit:not_found', response: 'reread', kind: 'reinforcement', magnitude: 1 });
  const ranked = rankedRepairStrategies(root, { kind: 'edit', reason: 'not_found', context: {} });
  assert.equal(ranked[0]?.action, 'ask');
  assert.equal(ranked[0]?.behaviorChosen, true);
  assert.equal(typeof ranked[0]?.behaviorStrength, 'string');
  const allBehavior = ranked.map((r) => r.behaviorStrength);
  assert.equal(allBehavior.every((s) => typeof s === 'string'), true);
});

test('behaviorist code is RNG-free, round-trips deterministically and bounds state', () => {
  const root = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
  for (const name of ['behavior.ts', 'behavior-store.ts', 'feedback.ts', 'cases.ts', 'respond.ts', 'cli.ts']) {
    const text = readFileSync(join(root, 'src', name), 'utf8');
    assert.equal(/Math\.random/.test(text), false, `${name} must not use Math.random`);
  }
  const c = new ClassicalConditioning();
  c.condition(['tone'], 'food', {}, 3);
  c.habituate('noise', 2);
  const c2 = ClassicalConditioning.fromSnapshot(JSON.parse(JSON.stringify(c.snapshot())));
  assert.deepEqual(c2.snapshot(), c.snapshot());
  const o = new OperantConditioning(rat(1n, 2n));
  o.reinforce('ctx', 'reread', 1);
  o.respond('ctx', 'ask', { type: 'fixed-ratio', value: 2 });
  const o2 = OperantConditioning.fromSnapshot(JSON.parse(JSON.stringify(o.snapshot())));
  assert.deepEqual(o2.snapshot(), o.snapshot());

  const bounded = new OperantConditioning(rat(1n, 2n));
  for (let i = 0; i < 20; i += 1) {
    bounded.reinforce('ctx', `r${String(i).padStart(2, '0')}`, rat(BigInt(i + 1), 1n));
  }
  assert.equal(bounded.prune(5), 15);
  assert.equal(bounded.snapshot().records.length, 5);
  const pruned = bounded.snapshot().records.map((r) => r.response);
  assert.deepEqual(pruned, ['r15', 'r16', 'r17', 'r18', 'r19']);
  const cb = new ClassicalConditioning();
  for (let i = 0; i < 8; i += 1) cb.condition([`cs${i}`], 'us', {}, 1);
  assert.equal(cb.prune(3), 5);
  assert.equal(cb.snapshot().associations.length, 3);
});
