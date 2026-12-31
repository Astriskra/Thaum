import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, mkdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { recordVerdicts, recordFeedback, recordOutcome, readMetrics } from '../src/metrics.js';
import { propose, accept, evaluateProposalReplay } from '../src/learn.js';
import {
  evaluateLearningRules, recordLearningRule, deriveHarnessProfile,
  exportLearningBundle, importLearningBundle,
} from '../src/adaptation.js';
import { caseSignature, recordCase, resolveCase, resolveNegativeCase } from '../src/cases.js';

function tempRoot(): string {
  return mkdtempSync(join(tmpdir(), 'thaum-adapt-'));
}

test('verdict rows carry fixed-vocabulary context and feedback attributes to reason/txn/call', () => {
  const root = tempRoot();
  try {
    mkdirSync(join(root, 'src'), { recursive: true });
    writeFileSync(join(root, 'src', 'a.ts'), 'export const a = 1;\n');
    recordVerdicts([{
      id: 'call_42', verdict: 'failed', reason: 'not_found', kind: 'edit',
      path: 'src/a.ts', rule: 'replace', shape: 'anchored', tier: 'collapsed', candidates: 2,
    }], root, {}, { turn: 'turn-1', session: 'sess-1' });
    recordFeedback('bad', 0, root, {}, {
      turn: 'turn-1', reason: 'anchor-stale', txn: 'txn_abc123', call: 'call_42',
    });
    const rows = readMetrics(root);
    const v = rows.find((r) => r.name === 'tool_verdict');
    assert.ok(v);
    assert.equal(v!.tags.lang, 'js');
    assert.equal(v!.tags.size, 'tiny');
    assert.equal(v!.tags.rule, 'replace');
    assert.equal(v!.tags.shape, 'anchored');
    assert.equal(v!.tags.tier, 'collapsed');
    assert.equal(v!.tags.transition, 'exact_reanchored');
    assert.equal(v!.tags.candidates, '2_3');
    assert.equal(v!.tags.call, 'call_42');
    const fb = rows.find((r) => r.name === 'feedback');
    assert.ok(fb);
    assert.equal(fb!.tags.ok, 'bad');
    assert.equal(fb!.tags.reason, 'anchor-stale');
    assert.equal(fb!.tags.txn, 'txn_abc123');
    assert.equal(fb!.tags.call, 'call_42');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('scoped failures yield a signed conditional rule that evaluates only in its context', () => {
  const root = tempRoot();
  try {
    for (let i = 0; i < 2; i += 1) {
      recordVerdicts([{
        id: `call_${i}`, verdict: 'failed', reason: 'not_found', kind: 'edit',
        path: `src/f${i}.ts`, rule: 'replace', shape: 'anchored', tier: 'collapsed', candidates: 2,
      }], root, {}, { turn: `turn-${i}`, session: `sess-${i}` });
    }
    const proposals = propose(root, { minEvidence: 2 });
    const ruleProposal = proposals.find((p) => p.kind === 'add-learning-rule');
    assert.ok(ruleProposal, 'expected a scoped conditional rule proposal');
    const when = (ruleProposal!.value as any).when as Record<string, string>;
    assert.equal(when.lang, 'js');
    assert.equal(when.tier, 'collapsed');
    assert.equal(ruleProposal!.proof.status, 'proven');
    assert.ok(ruleProposal!.journalReplay);
    const signed = accept(root, ruleProposal!.id, { minEvidence: 2 });
    assert.ok(signed.txn);
    const hit = evaluateLearningRules(root, when);
    assert.equal(hit.patch.preflightRead, true);
    assert.ok(hit.matched.length > 0);
    const miss = evaluateLearningRules(root, { ...when, tier: 'exact' });
    assert.equal(miss.patch.preflightRead, undefined);
    // A journal replay evaluation is always a deterministic object, even on an empty journal.
    const replay = evaluateProposalReplay(root, { kind: 'set-config', key: 'preflightRead', value: true, evidence: 2 });
    assert.equal(typeof replay.txns, 'number');
    assert.match(replay.detail, /projected/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('repo search budget warnings produce an evidence-driven per-repo budget proposal', () => {
  const root = tempRoot();
  try {
    for (let i = 0; i < 2; i += 1) {
      recordOutcome({
        mode: 'text', text: 'ok', toolCalls: [],
        meta: {
          model: 'm', source: 'user', format: 'terminal', intent: 'edit', ops: 0,
          warnings: ['repo search stopped at its budget (10 files, 4 KiB); results may be incomplete'],
          verdicts: [{ id: `v${i}`, verdict: 'failed', reason: 'not_found', kind: 'edit', path: `src/f${i}.ts` }],
          turnVerdicts: [{ id: `v${i}`, verdict: 'failed', reason: 'not_found', kind: 'edit', path: `src/f${i}.ts` }],
          inTokens: 1, outTokens: 1, turnId: `turn-${i}`,
        },
      } as any, { root, cfg: {}, sessionId: `sess-${i}`, turnId: `turn-${i}` });
    }
    const rows = readMetrics(root);
    assert.ok(rows.some((r) => r.name === 'response' && r.tags.budget === 'search'));
    const proposals = propose(root, { minEvidence: 2 });
    const budget = proposals.find((p) => p.kind === 'set-config' && p.key === 'repoSearchMaxFiles');
    assert.ok(budget, 'expected repoSearchMaxFiles proposal');
    assert.equal(budget!.value, 4000);
    assert.ok((budget!.journalReplay?.detail || '').includes('projected'));
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('case signatures include fixed context, support negative/composed cases, and reject negatives as repairs', () => {
  const root = tempRoot();
  try {
    const base = caseSignature('edit', 'not_found');
    const rich = caseSignature('edit', 'not_found', { lang: 'ts', tier: 'collapsed', rule: 'replace', shape: 'anchored' });
    assert.equal(base, 'edit:not_found');
    assert.notEqual(rich, base);
    assert.match(rich, /lang=ts\|tier=collapsed\|rule=replace\|shape=anchored/);
    recordCase(root, {
      kind: 'edit', reason: 'not_found', path: 'src/a.ts',
      context: { lang: 'ts', tier: 'collapsed', rule: 'replace', shape: 'anchored' },
      steps: ['read-current-bytes', 'rebuild-anchor', 'apply'],
      checkpoints: ['after-read', 'after-rebuild'],
    }, {});
    const rc = resolveCase(root, {
      kind: 'edit', reason: 'not_found', path: 'src/a.ts',
      context: { lang: 'ts', tier: 'collapsed', rule: 'replace', shape: 'anchored' },
    });
    assert.equal(rc.status, 'active');
    assert.deepEqual(rc.case?.checkpoints, ['after-read', 'after-rebuild']);
    recordCase(root, {
      kind: 'edit', reason: 'not_found', path: 'src/a.ts',
      context: { lang: 'ts', tier: 'collapsed', rule: 'replace', shape: 'anchored' },
      negative: true, steps: ['fuzzy-reanchor'],
    }, {});
    const neg = resolveNegativeCase(root, {
      kind: 'edit', reason: 'not_found', path: 'src/a.ts',
      context: { lang: 'ts', tier: 'collapsed', rule: 'replace', shape: 'anchored' },
    });
    assert.equal(neg.status, 'active');
    assert.equal(neg.case?.negative, true);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('signed lesson bundles export and import fail-closed and deduplicate', () => {
  const a = tempRoot();
  const b = tempRoot();
  try {
    recordLearningRule(a, { when: { lang: 'ts', tier: 'collapsed' }, then: { preflightRead: true }, evidence: ['e1'] });
    const bundle = exportLearningBundle(a);
    assert.equal(bundle.format, 'thaum-learning-bundle');
    assert.equal(bundle.entries.length, 1);
    assert.ok(bundle.signature.length > 10);
    const tampered = { ...bundle, entries: [{ ...bundle.entries[0], id: 'tampered' }] };
    const bad = importLearningBundle(b, tampered);
    assert.equal(bad.ok, false);
    assert.equal(bad.verified, false);
    const good = importLearningBundle(b, bundle);
    assert.equal(good.ok, true, good.errors.join('; '));
    assert.equal(good.accepted, 1);
    assert.ok(good.txn);
    const again = importLearningBundle(b, bundle);
    assert.equal(again.ok, true);
    assert.equal(again.accepted, 0);
    assert.equal(again.skipped, 1);
    assert.equal(evaluateLearningRules(b, { lang: 'ts', tier: 'collapsed' }).patch.preflightRead, true);
  } finally {
    rmSync(a, { recursive: true, force: true });
    rmSync(b, { recursive: true, force: true });
  }
});

test('harness profile is deterministically derived from tool schemas', () => {
  const tools = [
    { type: 'function', function: { name: 'read_file', parameters: { properties: { filePath: {}, offset: {} } } } },
    { type: 'function', function: { name: 'edit', parameters: { properties: { path: {}, oldString: {}, newString: {} } } } },
    { type: 'function', function: { name: 'bash', parameters: { properties: { command: {} } } } },
  ];
  const one = deriveHarnessProfile(tools, 'chat');
  const two = deriveHarnessProfile(tools, 'chat');
  assert.deepEqual(one, two);
  assert.equal(one.fingerprint, one.signature);
  assert.deepEqual(one.toolKinds.edit, ['edit']);
  assert.ok(one.params.edit?.includes('oldString:oldString'));
});
