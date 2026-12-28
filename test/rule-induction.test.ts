// History-mined anti-unification rewrite-rule induction and its proof gates.

import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  antiUnifyLinePair, diffLineExamples, mineHistoryRules, mergeRewriteCandidates,
} from '../src/rule-induction.js';
import { accept, propose, readConfig } from '../src/learn.js';
import { normalizeText } from '../src/normalize.js';

const tempRoot = () => mkdtempSync(join(tmpdir(), 'thaum-rule-induction-'));
const GIT = spawnSync('git', ['--version'], { encoding: 'utf8' }).status === 0;

const SAMPLES = [
  { before: 'const foo = 1;', after: 'const bar = 1;', source: 'c1' },
  { before: 'let x = foo + 2;', after: 'let x = bar + 2;', source: 'c1' },
  { before: 'return foo;', after: 'return bar;', source: 'c2' },
];

test('anti-unification finds one literal span and rejects multi-span or formatting-only changes', () => {
  assert.deepEqual(antiUnifyLinePair('const foo = 1;', 'const bar = 1;'), { removed: 'foo', added: 'bar' });
  assert.equal(antiUnifyLinePair('console.log(x)', 'logger.info(x)'), null, 'two independent spans are not generalized');
  assert.equal(antiUnifyLinePair('a+b', 'a + b'), null, 'whitespace-only changes are not literal rules');
  assert.equal(antiUnifyLinePair('same', 'same'), null);
  const diff = diffLineExamples(
    ['const a = 1;', 'const b = foo;', 'const keep = 3;'],
    ['const a = 1;', 'const b = bar;', 'const keep = 3;'],
  );
  assert.deepEqual(diff.pairs, [['const b = foo;', 'const b = bar;']]);
  assert.deepEqual(diff.unchanged, ['const a = 1;', 'const keep = 3;']);
});

test('history mining splits train/held-out by source and reports unchanged-line counterexamples', () => {
  const clean = mineHistoryRules('/nonexistent-root', {
    samples: SAMPLES,
    negatives: ['const baz = 1;'],
  });
  assert.equal(clean.candidates.length, 1);
  const c = clean.candidates[0]!;
  assert.match(c.name, /^history-[0-9a-f]{8}$/);
  assert.equal(c.match, '\\bfoo\\b');
  assert.equal(c.replace, 'bar');
  assert.equal(c.flags, 'g');
  assert.equal(c.negativeCount, 0);
  assert.equal(c.pairs.length, 3);
  assert.equal(c.heldOut.length, 1);
  assert.equal(c.heldOut[0]!.source, 'c2');
  assert.equal(c.provenance.kind, 'history-anti-unification');
  assert.equal(c.provenance.trainExamples, 2);
  assert.equal(c.provenance.heldOutExamples, 1);

  const bad = mineHistoryRules('/nonexistent-root', {
    samples: SAMPLES,
    negatives: ['// foo stays here', 'const baz = 1;'],
  });
  assert.equal(bad.candidates.length, 1);
  assert.equal(bad.candidates[0]!.negativeCount, 1);
  assert.deepEqual(bad.candidates[0]!.negatives, ['// foo stays here']);

  // A single source cannot be cross-validated; nothing is promoted.
  const oneSource = mineHistoryRules('/nonexistent-root', {
    samples: SAMPLES.filter((s) => s.source === 'c1'),
  });
  assert.equal(oneSource.candidates.length, 0);

  // The same candidate from two paths is merged once.
  const merged = mergeRewriteCandidates([], clean.candidates);
  assert.equal(merged.length, 1);
  assert.equal(mergeRewriteCandidates(clean.candidates, clean.candidates).length, 1);
});

test('mined candidates must prove examples, held-out, negatives, idempotence and fixed point before signing', () => {
  const root = tempRoot();
  try {
    const opts = { mineHistory: { samples: SAMPLES, negatives: ['const baz = 1;'] }, minEvidence: 2 };
    const proposal = propose(root, opts).find((p) => p.kind === 'add-rewrite-rule');
    assert.ok(proposal, 'expected a mined rewrite-rule proposal');
    assert.equal(proposal!.proof.status, 'proven');
    assert.equal(proposal!.applicable, true);
    const checks = new Map(proposal!.proof.checks.map((c) => [c.name, c]));
    for (const name of ['regex-valid', 'idempotent', 'fixed-point', 'clean-diff-noop', 'maps-examples', 'held-out', 'negative-no-fire', 'provenance', 'replay-no-regression']) {
      assert.equal(checks.get(name)?.ok, true, `${name}: ${checks.get(name)?.detail}`);
    }
    const signed = accept(root, proposal!.id, opts);
    assert.ok(signed.txn);
    assert.ok(signed.inverse && signed.inverse.length > 0, 'signed rule is reversible');
    const cfg = readConfig(root) as any;
    assert.ok(Array.isArray(cfg.rules));
    assert.ok(cfg.rules.some((r: any) => String(r.name || '').startsWith('history-')));
    const out = normalizeText('const foo = 1;', { rules: cfg.rules });
    assert.match(out.text, /const bar = 1;/);
    assert.ok(out.stats.rewrites.some((r) => String(r.rule).startsWith('history-')));
  } finally {
    rmSync(root, { recursive: true, force: true });
  }

  const badRoot = tempRoot();
  try {
    const badOpts = { mineHistory: { samples: SAMPLES, negatives: ['// foo stays here'] }, minEvidence: 2 };
    const bad = propose(badRoot, badOpts).find((p) => p.kind === 'add-rewrite-rule');
    assert.ok(bad, 'counterexample should still be visible as a proposal');
    assert.equal(bad!.proof.status, 'contradicted');
    assert.equal(bad!.applicable, false);
    const neg = bad!.proof.checks.find((c) => c.name === 'negative-no-fire');
    assert.ok(neg && neg.ok === false);
    assert.match(neg!.detail, /1 unchanged line/);
    assert.throws(() => accept(badRoot, bad!.id, badOpts), /proof obligation/);
  } finally {
    rmSync(badRoot, { recursive: true, force: true });
  }
});

test('replacement templates with dollar signs are treated literally by the learned rule', () => {
  const samples = [
    { before: 'const a = cost;', after: 'const a = $price;', source: 'c1' },
    { before: 'let b = cost + 1;', after: 'let b = $price + 1;', source: 'c1' },
    { before: 'return cost;', after: 'return $price;', source: 'c2' },
  ];
  const mined = mineHistoryRules('/nonexistent-root', { samples });
  assert.equal(mined.candidates.length, 1);
  const c = mined.candidates[0]!;
  assert.match(c.replace, /\$\$price/);
  const root = tempRoot();
  try {
    const opts = { mineHistory: { samples }, minEvidence: 2 };
    const proposal = propose(root, opts).find((p) => p.kind === 'add-rewrite-rule');
    assert.ok(proposal && proposal.proof.status === 'proven');
    accept(root, proposal!.id, opts);
    const cfg = readConfig(root) as any;
    const out = normalizeText('const total = cost;', { rules: cfg.rules });
    assert.match(out.text, /const total = \$price;/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('git history mining yields a proven rule proposal from repeated commit line replacements', { skip: !GIT }, () => {
  const root = tempRoot();
  const git = (args: string[]) => spawnSync('git', ['-C', root, ...args], { encoding: 'utf8' });
  try {
    mkdirSync(join(root, 'src'), { recursive: true });
    assert.equal(git(['init', '-q']).status, 0);
    git(['config', 'user.email', 'rule@example.test']);
    git(['config', 'user.name', 'Rule Test']);
    git(['config', 'commit.gpgsign', 'false']);
    const file = join(root, 'src', 'a.ts');
    writeFileSync(file, 'export const a = foo;\nexport const b = foo;\nexport const keep = 1;\n');
    git(['add', '-A']);
    assert.equal(git(['commit', '-qm', 'rename two foo lines']).status, 0);
    writeFileSync(file, 'export const a = bar;\nexport const b = bar;\nexport const keep = 1;\n');
    git(['add', '-A']);
    assert.equal(git(['commit', '-qm', 'rename foo lines']).status, 0);
    writeFileSync(file, 'export const a = bar;\nexport const b = bar;\nexport const keep = 1;\nexport const z = foo;\n');
    writeFileSync(join(root, 'src', 'b.ts'), 'export const q = foo;\n');
    // The extra bar/z lines are committed first so the final commit is a pure
    // single-line replacement pair used as the held-out commit.
    writeFileSync(file, 'export const a = bar;\nexport const b = bar;\nexport const keep = 1;\nexport const z = foo;\n');
    git(['add', '-A']);
    assert.equal(git(['commit', '-qm', 'add untouched example file']).status, 0);
    writeFileSync(file, 'export const a = bar;\nexport const b = bar;\nexport const keep = 1;\nexport const z = bar;\n');
    git(['add', '-A']);
    assert.equal(git(['commit', '-qm', 'rename held-out foo line']).status, 0);

    const mined = mineHistoryRules(root, { maxCommits: 3, maxFiles: 4, minExamples: 2, minSources: 2 });
    const cand = mined.candidates.find((c) => c.match === '\\bfoo\\b' && c.replace === 'bar');
    assert.ok(cand, `expected history candidate, got ${JSON.stringify(mined.candidates.map((c) => [c.match, c.replace]))}; warnings=${mined.warnings.join('; ')}`);
    assert.ok(cand!.heldOut.length >= 1);
    assert.equal(cand!.negativeCount, 0);

    const proposal = propose(root, {
      mineHistory: { maxCommits: 3, maxFiles: 4, minSources: 2 },
      minEvidence: 2,
    }).find((p) => p.kind === 'add-rewrite-rule' && String(p.key).includes(cand!.name));
    assert.ok(proposal, 'expected a proposal for the history-mined rule');
    assert.equal(proposal!.proof.status, 'proven');
    assert.ok(proposal!.proof.checks.find((c) => c.name === 'held-out')?.ok);
    assert.ok(proposal!.proof.checks.find((c) => c.name === 'negative-no-fire')?.ok);
    const signed = accept(root, proposal!.id, {
      mineHistory: { maxCommits: 3, maxFiles: 4, minSources: 2 },
      minEvidence: 2,
    });
    assert.ok(signed.txn);
    const cfg = readConfig(root) as any;
    assert.ok(cfg.rules.some((r: any) => r.name === cand!.name));
    const out = normalizeText('export const x = foo;', { rules: cfg.rules });
    assert.match(out.text, /export const x = bar;/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
