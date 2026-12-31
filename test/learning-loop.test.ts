import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  reset as resetMetrics, record, flush, readMetrics, recordOutcome, recordFeedback,
} from '../src/metrics.js';
import { propose, accept, readConfig } from '../src/learn.js';
import { foldExperience } from '../src/experience.js';
import {
  auditLearning, readLearning,
} from '../src/learn-store.js';
import {
  learnedPathPolicy, pathHashFor, profileForPath, recordPathProfile,
} from '../src/profiles.js';
import { activeCases, recordCase, resolveCase } from '../src/cases.js';
import {
  activeRepoFacts, describeRepoFacts, rememberRepoFact, repoFacts, resetMemory,
} from '../src/memory.js';
import { decide } from '../src/respond.js';
import { resetPending } from '../src/pending.js';
import { resetDialogue } from '../src/dialogue.js';
import { auditJournal, recoverLast } from '../src/apply.js';
import { readJournal } from '../src/journal.js';
import { normalizeText } from '../src/normalize.js';

const tempRoot = () => mkdtempSync(join(tmpdir(), 'thaum-learning-'));

const EDIT_TOOL = {
  type: 'function',
  function: {
    name: 'edit',
    parameters: {
      type: 'object',
      properties: { path: {}, oldString: {}, newString: {} },
      required: ['path', 'oldString', 'newString'],
    },
  },
};
const READ_TOOL = {
  type: 'function',
  function: {
    name: 'read',
    parameters: { type: 'object', properties: { path: {} }, required: ['path'] },
  },
};
const DIFF = '--- a/src/app.js\n+++ b/src/app.js\n@@ -1,2 +1,2 @@\n const a = 1;\n-const b = 2;\n+const b = 3;\n';

test('turn id joins response, verdict, outcome and feedback across tool-result turns', () => {
  resetMetrics();
  resetPending();
  resetDialogue();
  const root = tempRoot();
  const plan = decide({
    model: 'symbolic-edit',
    messages: [{ role: 'user', content: DIFF }],
    tools: [EDIT_TOOL],
  }, { sessionId: 'session-alpha' });
  assert.equal(plan.mode, 'tools');
  const turnId = String(plan.meta.turnId || '');
  assert.match(turnId, /^t_[0-9a-f]{24}$/);
  recordOutcome(plan, { root, sessionId: 'session-alpha', dialect: 'test' });

  const call = plan.toolCalls[0]!;
  const messages = [
    { role: 'user', content: DIFF },
    {
      role: 'assistant',
      content: null,
      tool_calls: [{
        id: call.id,
        type: 'function',
        function: { name: call.name, arguments: JSON.stringify(call.args) },
      }],
    },
    { role: 'tool', tool_call_id: call.id, content: 'Edit succeeded.' },
  ];
  const done = decide({ model: 'symbolic-edit', messages, tools: [EDIT_TOOL] }, { sessionId: 'session-alpha' });
  assert.equal(done.meta.turnId, turnId, 'planning and tool-result requests share one user-turn id');
  recordOutcome(done, { root, sessionId: 'session-alpha', dialect: 'test' });
  recordFeedback('ok', 0, root, {}, { turn: turnId, sessionId: 'session-alpha' });

  const rows = readMetrics(root);
  const response = rows.find((r) => r.name === 'response' && r.tags.turn === turnId);
  assert.ok(response);
  const verdict = rows.find((r) => r.name === 'tool_verdict' && r.tags.turn === turnId);
  assert.ok(verdict, 'verdict carries the same turn id');
  assert.equal(verdict?.tags.verdict, 'ok');
  assert.ok(verdict?.tags.pathHash, 'verdict records only a salted path hash');
  const outcome = rows.find((r) => r.name === 'outcome' && r.tags.turn === turnId);
  assert.equal(outcome?.tags.state, 'applied');
  const feedback = rows.find((r) => r.name === 'feedback' && r.tags.turn === turnId);
  assert.equal(feedback?.tags.ok, 'ok');

  const experience = foldExperience(rows);
  assert.equal(experience.length, 1);
  assert.equal(experience[0]!.turn, turnId);
  assert.ok(experience[0]!.verdicts.length >= 1);
  assert.ok(experience[0]!.outcomes.length >= 1);
  assert.ok(experience[0]!.feedback.length >= 1);
  assert.ok(experience[0]!.evidence.length >= 4);
});

test('learning ledger never stores raw paths, session ids or content', () => {
  resetMetrics();
  resetPending();
  resetDialogue();
  const root = tempRoot();
  const plan = decide({
    model: 'symbolic-edit',
    messages: [{ role: 'user', content: DIFF }],
    tools: [EDIT_TOOL],
  }, { sessionId: 'private-session-token', turnId: 't_privacy_case' });
  recordOutcome(plan, { root, sessionId: 'private-session-token', dialect: 'test' });
  const call = plan.toolCalls[0]!;
  const done = decide({
    model: 'symbolic-edit',
    tools: [EDIT_TOOL],
    messages: [
      { role: 'user', content: DIFF },
      {
        role: 'assistant',
        content: null,
        tool_calls: [{
          id: call.id,
          type: 'function',
          function: { name: call.name, arguments: JSON.stringify(call.args) },
        }],
      },
      { role: 'tool', tool_call_id: call.id, content: 'Edit succeeded.' },
    ],
  }, { sessionId: 'private-session-token', turnId: 't_privacy_case' });
  recordOutcome(done, { root, sessionId: 'private-session-token', dialect: 'test' });
  flush(root);
  const raw = readFileSync(join(root, '.thaum', 'metrics.jsonl'), 'utf8');
  assert.doesNotMatch(raw, /private-session-token/);
  assert.doesNotMatch(raw, /src\/app\.js/);
  assert.doesNotMatch(raw, /const b = 2/);
  assert.match(raw, /"pathHash":"[0-9a-f]{12}"/);
  assert.match(raw, /"session":"[0-9a-f]{12}"/);
  assert.match(raw, /"state":"applied"/);
});

test('quorum, proof and counterfactual replay gate proposals; accept is journaled and reversible', () => {
  resetMetrics();
  const root = tempRoot();
  mkdirSync(join(root, 'src'), { recursive: true });
  writeFileSync(join(root, 'src', 'a.ts'), 'const a = 1;\n');
  const hash = pathHashFor(root, 'src/a.ts');
  record('tool_verdict', { verdict: 'failed', kind: 'edit', reason: 'not_found', turn: 't_one', session: 's_one', pathHash: hash });
  record('tool_verdict', { verdict: 'failed', kind: 'edit', reason: 'not_found', turn: 't_two', session: 's_two', pathHash: hash });
  flush(root);

  const proposals = propose(root, { minEvidence: 2 });
  const kinds = new Set(proposals.map((p) => p.kind));
  assert.ok(kinds.has('add-precondition'));
  assert.ok(kinds.has('add-case'));
  assert.ok(kinds.has('set-config'));
  for (const p of proposals) {
    assert.equal(p.proof.status, 'proven', `${p.kind} ${p.key}`);
    assert.equal(p.applicable, true);
    assert.equal(p.quorum.ok, true);
    assert.ok(p.turns.length >= 2);
    assert.ok(p.evidenceIds.length >= 2);
    assert.ok(p.prediction.delta >= 0);
    assert.ok(p.proof.checks.length >= 3);
  }

  // A single-session echo is not a quorum: artefact proposals stay withheld.
  resetMetrics();
  const weak = tempRoot();
  const weakHash = pathHashFor(weak, 'src/a.ts');
  record('tool_verdict', { verdict: 'failed', kind: 'edit', reason: 'not_found', turn: 't_a', session: 'same_session', pathHash: weakHash });
  record('tool_verdict', { verdict: 'failed', kind: 'edit', reason: 'not_found', turn: 't_b', session: 'same_session', pathHash: weakHash });
  flush(weak);
  const weakProposals = propose(weak, { minEvidence: 2 });
  assert.ok(weakProposals.some((p) => p.kind === 'add-case' && p.proof.status === 'unknown' && p.applicable === false));
  assert.ok(weakProposals.some((p) => p.kind === 'add-precondition' && p.proof.status === 'unknown' && p.applicable === false));
  assert.ok(weakProposals.some((p) => p.kind === 'set-config' && p.proof.status === 'unknown' && p.applicable === false));
  for (const p of weakProposals.filter((p) => p.kind !== 'add-rewrite-rule')) {
    assert.equal(p.applicable, false, `${p.kind} must not be signable without quorum`);
  }

  const caseProp = proposals.find((p) => p.kind === 'add-case')!;
  const signedCase = accept(root, caseProp.id);
  assert.ok(signedCase.txn);
  assert.ok(signedCase.inverse && signedCase.inverse.length >= 1);
  assert.equal(auditJournal(root).ok, true);
  const rows = readJournal(root).entries;
  const learnRow = rows.find((e) => e.txn === signedCase.txn)!;
  assert.equal(learnRow.actor, 'learn');
  assert.deepEqual(learnRow.parents, caseProp.evidenceIds);
  assert.match(String(learnRow.request), /learn accept/);
  const active = activeCases(root);
  assert.ok(active.some((c) => c.value.signature === 'edit:not_found'));

  const recovered = recoverLast(root);
  assert.deepEqual(recovered.errors, []);
  assert.ok(recovered.restored >= 1);
  assert.equal(existsSync(join(root, '.thaum', 'learning.jsonl')), false, 'recover rolls the learning transaction back');
  assert.equal(activeCases(root).length, 0);

  const verifyProp = proposals.find((p) => p.kind === 'set-config' && p.key === 'verify')!;
  const signedCfg = accept(root, verifyProp.id);
  assert.equal(readConfig(root).verify, true);
  assert.ok(signedCfg.file.endsWith('thaum.json'));
  assert.equal(auditJournal(root).ok, true);
  const cfgRow = readJournal(root).entries.find((e) => e.txn === signedCfg.txn)!;
  assert.equal(cfgRow.actor, 'learn');
  assert.deepEqual(cfgRow.parents, verifyProp.evidenceIds);
  const rolledBack = recoverLast(root);
  assert.deepEqual(rolledBack.errors, []);
  assert.equal(existsSync(join(root, 'thaum.json')), false);
});

test('learn refuses an unproven proposal and a rewrite candidate must prove idempotence', () => {
  resetMetrics();
  const root = tempRoot();
  record('tool_verdict', { verdict: 'failed', kind: 'edit', reason: 'not_found', turn: 't_a', session: 'same', pathHash: pathHashFor(root, 'src/a.ts') });
  record('tool_verdict', { verdict: 'failed', kind: 'edit', reason: 'not_found', turn: 't_b', session: 'same', pathHash: pathHashFor(root, 'src/a.ts') });
  flush(root);
  const unproven = propose(root, { minEvidence: 2 }).find((p) => p.kind === 'add-case');
  assert.ok(unproven && unproven.proof.status === 'unknown');
  assert.throws(() => accept(root, unproven!.id), /proof obligation/);

  resetMetrics();
  const goodRoot = tempRoot();
  const goodOpts = {
    rewriteCandidates: [{ name: 'strip-foo', match: '^foo:', replace: '', samples: ['foo: bar', 'foo: baz'] }],
    minEvidence: 2,
  };
  const good = propose(goodRoot, goodOpts).find((p) => p.kind === 'add-rewrite-rule')!;
  assert.equal(good.proof.status, 'proven');
  const checkNames = good.proof.checks.map((c) => c.name);
  assert.ok(checkNames.includes('idempotent'));
  assert.ok(checkNames.includes('fixed-point'));
  assert.ok(checkNames.includes('clean-diff-noop'));
  const signed = accept(goodRoot, good.id, goodOpts);
  assert.ok(signed.txn);
  const cfg = readConfig(goodRoot) as any;
  assert.ok(Array.isArray(cfg.rules) && cfg.rules.some((r: any) => r.name === 'strip-foo'));
  const normalized = normalizeText('foo: bar', { rules: cfg.rules });
  assert.ok(normalized.stats.rewrites.some((r) => r.rule === 'strip-foo'));

  const badRoot = tempRoot();
  const badOpts = {
    rewriteCandidates: [{ name: 'grows', match: '^x', replace: 'xx', samples: ['x'] }],
    minEvidence: 2,
  };
  const bad = propose(badRoot, badOpts).find((p) => p.kind === 'add-rewrite-rule')!;
  assert.equal(bad.proof.status, 'contradicted');
  assert.equal(bad.applicable, false);
  assert.throws(() => accept(badRoot, bad.id, badOpts), /proof obligation/);
});

test('path profiles apply while current, become stale on drift, and learned readFirst drives preflight', () => {
  resetPending();
  resetDialogue();
  const root = tempRoot();
  mkdirSync(join(root, 'src'), { recursive: true });
  writeFileSync(join(root, 'src', 'app.js'), 'const a = 1;\nconst b = 2;\n');
  const recorded = recordPathProfile(root, {
    path: 'src/app.js',
    maxContext: 12,
    readFirst: true,
    evidence: ['t_profile'],
    reason: 'test profile',
  });
  assert.equal(recorded.status, 'active');
  assert.equal(profileForPath(root, 'src/app.js').status, 'active');
  let policy = learnedPathPolicy(root, ['src/app.js']);
  assert.equal(policy.maxContext, 12);
  assert.deepEqual(policy.readFirstPaths, ['src/app.js']);

  const planned = decide({
    model: 'symbolic-edit',
    messages: [{ role: 'user', content: DIFF }],
    tools: [READ_TOOL, EDIT_TOOL],
  }, { root, sessionId: 'profile-session' });
  assert.equal(planned.mode, 'tools');
  assert.equal(planned.toolCalls[0]?.name, 'read', 'learned readFirst forces a preflight read');
  assert.ok((planned.meta.learnedProfiles as any[])?.some((p) => p.readFirst === true));

  writeFileSync(join(root, 'src', 'app.js'), 'const a = 1;\nconst b = 3;\n');
  assert.equal(profileForPath(root, 'src/app.js').status, 'stale');
  policy = learnedPathPolicy(root, ['src/app.js']);
  assert.equal(policy.maxContext, undefined, 'stale profile is not applied');
  assert.equal(policy.stale.length, 1);
  const staleDecision = decide({
    model: 'symbolic-edit',
    messages: [{ role: 'user', content: DIFF }],
    tools: [READ_TOOL, EDIT_TOOL],
  }, { root, sessionId: 'profile-session' });
  assert.ok(staleDecision.meta.warnings.some((w: string) => /stale/.test(w)));
});

test('cases are re-proved against current bytes and repo facts supersede, expire and drift', () => {
  const root = tempRoot();
  mkdirSync(join(root, 'src'), { recursive: true });
  writeFileSync(join(root, 'src', 'a.ts'), 'const a = 1;\n');
  recordCase(root, { kind: 'edit', reason: 'not_found', path: 'src/a.ts', evidence: ['t_1'] });
  assert.equal(resolveCase(root, { kind: 'edit', reason: 'not_found', path: 'src/a.ts' }).status, 'active');
  writeFileSync(join(root, 'src', 'a.ts'), 'const a = 2;\n');
  assert.equal(resolveCase(root, { kind: 'edit', reason: 'not_found', path: 'src/a.ts' }).status, 'stale');

  rememberRepoFact(root, { id: 'layout', text: 'this is a monorepo', evidence: ['t_1'] });
  rememberRepoFact(root, { id: 'layout', text: 'this is a pnpm monorepo', evidence: ['t_2'] });
  const facts = repoFacts(root);
  assert.equal(facts.filter((f) => f.id === 'layout' && f.status === 'active').length, 1);
  assert.match(describeRepoFacts(root), /pnpm monorepo/);
  assert.equal(facts.some((f) => f.status === 'superseded'), true);

  rememberRepoFact(root, { id: 'old', text: 'temporary fact', ttlMs: 10, evidence: ['t_3'] }, {}, '2000-01-01T00:00:00.000Z');
  assert.equal(activeRepoFacts(root).some((f) => f.id === 'old'), false);
  assert.equal(repoFacts(root).some((f) => f.id === 'old' && f.status === 'expired'), true);

  rememberRepoFact(root, { id: 'pinned', text: 'file has one line', path: 'src/a.ts', evidence: ['t_4'] });
  assert.equal(activeRepoFacts(root).some((f) => f.id === 'pinned'), true);
  writeFileSync(join(root, 'src', 'a.ts'), 'const a = 3;\n');
  assert.equal(repoFacts(root).some((f) => f.id === 'pinned' && f.status === 'stale'), true);
  assert.equal(activeRepoFacts(root).some((f) => f.id === 'pinned'), false);
  resetMemory();
});

test('claim calibration signs config and learning row together and rolls back together', () => {
  resetMetrics();
  const root = tempRoot();
  record('anchor', { tier: 'exact', outcome: 'unique', turn: 't_c1', session: 's_c1' });
  record('outcome', { state: 'failed', turn: 't_c1', session: 's_c1', format: 'terminal' });
  record('anchor', { tier: 'exact', outcome: 'unique', turn: 't_c2', session: 's_c2' });
  record('outcome', { state: 'failed', turn: 't_c2', session: 's_c2', format: 'terminal' });
  flush(root);
  const proposals = propose(root, { minEvidence: 2 });
  const calib = proposals.find((p) => p.kind === 'calibrate-claim');
  assert.ok(calib, 'two exact anchors with failed outcomes propose a calibration');
  assert.equal(calib!.proof.status, 'proven');
  assert.ok(calib!.proof.checks.some((c) => c.name === 'counter-evidence-reported'));
  const signed = accept(root, calib!.id);
  assert.ok(signed.txn);
  assert.equal(readConfig(root).verify, true);
  const active = readLearning(root).filter((r) => r.collection === 'calibration');
  assert.equal(active.length, 1);
  assert.equal(auditJournal(root).ok, true);
  const reset = recoverLast(root);
  assert.deepEqual(reset.errors, []);
  assert.equal(existsSync(join(root, 'thaum.json')), false);
  assert.equal(existsSync(join(root, '.thaum', 'learning.jsonl')), false);
  assert.equal(propose(root, { minEvidence: 2 }).some((p) => p.kind === 'calibrate-claim'), true);
});

test('a corrupt learning store fails closed for runtime helpers and audit', () => {
  const root = tempRoot();
  mkdirSync(join(root, '.thaum'), { recursive: true });
  writeFileSync(join(root, '.thaum', 'learning.jsonl'), '{"not":"a sealed row"}\n');
  assert.equal(auditLearning(root).ok, false);
  assert.throws(() => readLearning(root), /learning store/);
  assert.equal(readLearning.length > 0, true);
  const profile = profileForPath(root, 'src/a.ts');
  assert.equal(profile.status, 'unreadable');
  const policy = learnedPathPolicy(root, ['src/a.ts']);
  assert.ok(policy.error);
  const resolved = resolveCase(root, { kind: 'edit', reason: 'not_found', path: 'src/a.ts' });
  assert.equal(resolved.status, 'unknown');
  // Config proposals from the separately verified metrics chain still work,
  // but artefact proposals are withheld because the learning store is corrupt.
  resetMetrics();
  record('feedback', { ok: 'bad', warnings: 0 });
  record('feedback', { ok: 'bad', warnings: 0 });
  flush(root);
  const proposals = propose(root);
  assert.ok(proposals.some((p) => p.kind === 'set-config'));
  assert.equal(proposals.some((p) => p.kind !== 'set-config'), false);
});
