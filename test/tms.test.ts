// Part B foundation: Truth Maintenance System over Claim.

import test from 'node:test';
import assert from 'node:assert/strict';
import {
  observed, derived, unknown, contradicted, isKnown, isPass,
} from '../src/claim.js';
import {
  TmsStore, ruleClaim, preferenceClaim, resolvePreference, canonicalJson,
  type ArtifactChange,
} from '../src/tms.js';

const ev = (id: string) => ({ kind: 'test', id });
const change = (key: string, kind: ArtifactChange['kind'] = 'file-hash'): ArtifactChange => ({ key, kind, digest: 'new-digest' });

test('TMS computes a transitive invalidation frontier across about/assumes edges', () => {
  const tms = new TmsStore();
  tms.addClaim('symbol', observed('foo: Function', [ev('index')], {
    about: ['symbol:foo', 'file:src/a.ts'],
  }));
  tms.addClaim('caller', derived('valid', [ev('derived-from-symbol')], {
    about: ['call:main'],
    assumes: ['symbol:foo'],
  }));
  tms.addClaim('downstream', derived('depends', [ev('derived-from-caller')], {
    about: ['summary'],
    assumes: ['claim:caller'],
  }));
  tms.addClaim('unrelated', observed('keep', [ev('index')], { about: ['symbol:bar'] }));

  const frontier = tms.frontier([change('file:src/a.ts')]);
  assert.deepEqual(frontier.directIds, ['symbol']);
  assert.deepEqual(frontier.transitiveIds, ['caller', 'downstream']);
  assert.deepEqual(frontier.affectedIds, ['caller', 'downstream', 'symbol']);
  assert.ok(!frontier.affectedIds.includes('unrelated'));
});

test('applyChanges re-derives with fresh evidence, downgrades the rest, never passes non-established', () => {
  const tms = new TmsStore();
  tms.addClaim('fresh', observed('old', [ev('old')], { about: ['file:a.ts'] }), {
    rederive: () => observed('new', [ev('re-read')], { about: ['file:a.ts'] }),
  });
  tms.addClaim('stale', derived('old-derived', [ev('old')], {
    about: ['symbol:x'], assumes: ['file:a.ts'],
  }));
  tms.addClaim('mystery', unknown('missing evidence', { about: ['file:a.ts'], assumes: [] }));
  tms.addClaim('refuted', contradicted(false, 'counterexample', ev('bad'), {
    about: ['file:a.ts'],
  }));
  const report = tms.applyChanges([change('file:a.ts')]);
  assert.deepEqual(report.rederivedIds, ['fresh']);
  assert.deepEqual(report.downgradedIds, ['mystery', 'refuted', 'stale']);
  assert.equal(tms.get('fresh')!.claim.value, 'new');
  assert.equal(tms.get('fresh')!.claim.status, 'observed');
  assert.equal(isPass(tms.get('fresh')!.claim), true);
  assert.equal(tms.get('stale')!.claim.status, 'invalidated');
  assert.equal(isPass(tms.get('stale')!.claim), false);
  assert.equal(tms.get('mystery')!.claim.status, 'unknown');
  assert.equal(isPass(tms.get('mystery')!.claim), false);
  assert.equal(tms.get('refuted')!.claim.status, 'contradicted');
  assert.equal(isPass(tms.get('refuted')!.claim), false);
  assert.ok(report.entries.every((e) => e.status !== 'proven' || e.rederived));
});

test('re-derivation runs providers before dependents and rejects evidence-free results', () => {
  const tms = new TmsStore();
  let callerSaw: unknown;
  tms.addClaim('provider', observed('v1', [ev('v1')], { about: ['file:a.ts'] }), {
    rederive: () => observed('v2', [ev('v2')], { about: ['file:a.ts'] }),
  });
  tms.addClaim('consumer', derived('check', [ev('d')], {
    about: ['call:main'], assumes: ['file:a.ts'],
  }), {
    rederive: (ctx) => {
      callerSaw = ctx.get('provider')?.claim.value;
      return observed(`saw:${String(callerSaw)}`, [ev('recheck')], { about: ['call:main'] });
    },
  });
  tms.addClaim('bad', observed('old', [ev('old')], { about: ['file:a.ts'] }), {
    // @ts-expect-error evidence-free rederive must not type-check either
    rederive: () => observed('forged', [], { about: ['file:a.ts'] }),
  });
  const report = tms.applyChanges([change('file:a.ts')]);
  assert.equal(callerSaw, 'v2');
  assert.ok(report.rederivedIds.includes('provider'));
  assert.ok(report.rederivedIds.includes('consumer'));
  assert.equal(tms.get('consumer')!.claim.value, 'saw:v2');
  // Evidence-free re-derivation must not be accepted.
  assert.ok(report.downgradedIds.includes('bad'));
  assert.equal(tms.get('bad')!.claim.status, 'invalidated');
  assert.equal(isPass(tms.get('bad')!.claim), false);
});

test('rules are versioned derived claims whose examples are assumptions; one change invalidates', () => {
  const rule = ruleClaim('rename-propagation', '1', {
    kind: 'propagation',
    when: 'signature changes',
    then: 'update call sites',
    examples: ['commit:a'],
  }, {
    evidence: [ev('example:commit:a'), ev('example:commit:b')],
    examples: ['commit:a', 'commit:b'],
    provenance: { source: 'git-history', validated: false },
  });
  assert.equal(rule.claim.status, 'derived');
  assert.deepEqual(rule.claim.assumes, ['commit:a', 'commit:b']);
  assert.ok(rule.canonical.includes('"version":"1"'));
  assert.equal(rule.canonical, canonicalJson({ id: rule.id, version: rule.version, body: rule.body, examples: ['commit:a', 'commit:b'] }));

  const tms = new TmsStore();
  tms.defineRule(rule);
  assert.equal(isPass(tms.get('rule:rename-propagation@1')!.claim), true);
  const report = tms.applyChanges([change('commit:a', 'manual')]);
  assert.ok(report.affectedIds.includes('rule:rename-propagation@1'));
  const after = tms.get('rule:rename-propagation@1')!.claim;
  assert.equal(after.status, 'invalidated');
  assert.equal(isPass(after), false);
  assert.ok(tms.snapshot().rules.some((r) => r.id === rule.id && r.version === '1'));

  // A rule with no evidence is unknown by construction, never silently trusted.
  const unproven = ruleClaim('guess', '1', { kind: 'rewrite' }, { examples: [] });
  assert.equal(unproven.claim.status, 'unknown');
  assert.equal(isPass(unproven.claim), false);
});

test('preferences are evidence-backed claims and ties stay unresolved', () => {
  const p1 = preferenceClaim('prefer-small', 'patch-style', 'minimal', {
    evidence: [ev('user-1')], alternatives: ['rewrite'],
  });
  const p2 = preferenceClaim('prefer-fast', 'patch-style', 'minimal', {
    evidence: [ev('user-2')], alternatives: ['rewrite'],
  });
  const aligned = resolvePreference([p1, p2], 'patch-style');
  assert.equal(aligned.ok, true);
  assert.equal(aligned.chosen, 'minimal');
  assert.equal(aligned.candidates.length, 2);

  const weak = preferenceClaim('weak', 'style', 'a', { evidence: [ev('w')] });
  const strong = preferenceClaim('strong', 'style', 'b', { evidence: [ev('s1'), ev('s2')] });
  const byEvidence = resolvePreference([weak, strong], 'style');
  assert.equal(byEvidence.ok, true);
  assert.equal(byEvidence.chosen, 'b');

  const tieA = preferenceClaim('tie-a', 'style', 'a', { evidence: [ev('t1')] });
  const tieB = preferenceClaim('tie-b', 'style', 'b', { evidence: [ev('t2')] });
  const tie = resolvePreference([tieA, tieB], 'style');
  assert.equal(tie.ok, false, 'a tie is not arbitrarily resolved');
  assert.match(tie.reason, /ambiguous preference/);
  assert.equal(tie.candidates.length, 2);

  const noEvidence = preferenceClaim('none', 'style', 'x', { evidence: [] });
  assert.equal(isKnown(noEvidence.claim), false);
  assert.equal(resolvePreference([noEvidence], 'style').ok, false);

  const tms = new TmsStore();
  tms.definePreference(p1);
  const changed = tms.applyChanges([change('patch-style', 'manual')]);
  assert.ok(changed.affectedIds.includes('preference:prefer-small'));
  assert.equal(isPass(tms.get('preference:prefer-small')!.claim), false);
});
