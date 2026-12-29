// Exact-math extensions and covenant CI: no RNG, exact decision witnesses,
// deterministic replay, RS journal repair, Hungarian reordering, shell NFA
// containment and free-groupoid plan canonicalization.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { rat } from '../src/posterior.js';
import { focused, decide } from '../src/belief.js';
import { clopperPearsonInterval } from '../src/stats.js';
import { distinctCountEstimate, thetaSketch } from '../src/cardinality.js';
import { gittinsIndex } from '../src/gittins.js';
import { chooseReading } from '../src/codelength.js';
import { placementBelief } from '../src/placement-belief.js';
import { alignTokenLines, findPermutedTokenMatches } from '../src/unify.js';
import { hungarianMinCost } from '../src/hungarian.js';
import { pathContainmentVerdict, globToNfa, nfaAccepts } from '../src/automata.js';
import { reduceGroupoidPlan, groupoidDigest } from '../src/groupoid.js';
import { buildPlan } from '../src/plan.js';
import { appendJournal, journalDir, chainHead } from '../src/journal.js';
import { auditJournal, repairJournalWithEcc } from '../src/apply.js';
import { fisherAbCheck } from '../src/learn.js';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');

test('Clopper-Pearson encloses the exact binomial interval and stays rational', () => {
  const cp = clopperPearsonInterval(5, 10, 0.05);
  assert.equal(cp.exact, true);
  assert.ok(cp.low < 0.5 && cp.high > 0.5);
  assert.ok(cp.lowEnclosure.lo.num <= cp.lowEnclosure.hi.num);
  assert.ok(cp.lowRational.num > 0n && cp.lowRational.den > 0n);
  assert.equal(cp.lowEnclosure.lo.num * cp.lowEnclosure.hi.den <= cp.lowEnclosure.hi.num * cp.lowEnclosure.lo.den, true);
  const edge = clopperPearsonInterval(0, 10, 0.05);
  assert.equal(edge.low, 0);
  assert.ok(edge.high > 0 && edge.high < 1);
});

test('Theta/KMV sketch is exact below k and deterministic above k', () => {
  const exact = distinctCountEstimate(['a', 'b', 'a', 'c'], 16);
  assert.equal(exact.exact, true);
  assert.equal(exact.estimateNumber, 3);
  const items = Array.from({ length: 500 }, (_, i) => `p${i}`);
  const a = distinctCountEstimate(items, 32, 'seed');
  const b = distinctCountEstimate([...items].reverse(), 32, 'seed');
  assert.equal(a.exact, false);
  assert.deepEqual(a.estimate, b.estimate);
  assert.ok(a.estimateNumber > 350 && a.estimateNumber < 700);
  assert.equal(thetaSketch(items, 32).hashes.length, 32);
});

test('Gittins index brackets are exact and monotone in evidence', () => {
  const good = gittinsIndex(8n, 1n, { iterations: 18 });
  const bad = gittinsIndex(1n, 8n, { iterations: 18 });
  assert.ok(good.lo.num * bad.hi.den > bad.hi.num * good.lo.den);
  assert.ok(good.lo.num * good.hi.den <= good.hi.num * good.lo.den + 0n || good.lo.num <= good.hi.num);
  const again = gittinsIndex(8n, 1n, { iterations: 18 });
  assert.deepEqual(good, again);
});

test('MDL reading choice prefers an existing line over an unseen split reading', () => {
  const choice = chooseReading([
    { id: 'joined', addedLines: ['const a = 10;'], modelBits: 8n },
    { id: 'split', addedLines: ['const a = 10;', 'brand new line'], modelBits: 16n },
  ], ['const a = 1;', 'const a = 10;', 'tail']);
  assert.equal(choice.chosen, 'joined');
  assert.ok(choice.scores.length === 2);
});

test('DS placement belief reports conflict when @@ prior points where content cannot support', () => {
  const ev = placementBelief({ placements: [9], tier: 'exact', startOld: 1, driftWindow: 2 });
  assert.ok(ev.conflictReason && /placement evidence conflicts/.test(ev.conflictReason));
  assert.equal(ev.decision.claim.status, 'unknown');
  const clear = placementBelief({ placements: [2], tier: 'exact', startOld: 3, driftWindow: 2 });
  assert.equal(clear.conflict.num, 0n);
  assert.equal(clear.decision.claim.status, 'proven');
  assert.ok((clear.decision.claim.evidence || []).some((e) => e.kind === 'belief'));
});

test('Hungarian token alignment handles reordered lines deterministically', () => {
  const mat = [[4n, 1n], [1n, 4n]];
  assert.deepEqual(hungarianMinCost(mat)?.assignment, [1, 0]);
  const aligned = alignTokenLines(['b = 2;', 'a = 1;'], ['a = 1;', 'b = 2;']);
  assert.equal(aligned?.permuted, true);
  assert.deepEqual(aligned?.mapping, [1, 0]);
  const lines = ['x();', 'a = 1;', 'b = 2;', 'y();'];
  const matches = findPermutedTokenMatches(lines, ['b = 2;', 'a = 1;']);
  assert.equal(matches.length, 1);
  assert.equal(matches[0]!.start, 1);
});

test('shell path NFA containment fails closed on expansion characters', () => {
  const root = mkdtempSync(join(tmpdir(), 'thaum-auto-'));
  assert.equal(pathContainmentVerdict('src/a.ts', root).verdict, 'inside');
  assert.equal(pathContainmentVerdict('../outside', root).verdict, 'outside');
  assert.equal(pathContainmentVerdict('src/$FILE', root).verdict, 'unknown');
  assert.equal(nfaAccepts(globToNfa('root/**'), 'root/a/b'), true);
});

test('free-groupoid plan reduction cancels inverse pairs and certifies the digest', () => {
  const empty = reduceGroupoidPlan([]);
  assert.equal(empty.cancelled, 0);
  assert.equal(empty.certificate.covered, true);
  const plan = buildPlan([{ kind: 'write', path: 'a.txt', content: 'hello' }], { certificates: false });
  assert.equal(plan.groupoidDigest, groupoidDigest(plan.ops));
  assert.ok(plan.groupoidCertificate && plan.groupoidCertificate.covered === true);
  assert.equal(plan.groupoidCertificate.normalFormDigest, plan.groupoidDigest);
});

test('RS stripe repair restores up to two bad rows and fails closed beyond parity', () => {
  const root = mkdtempSync(join(tmpdir(), 'thaum-rs-test-'));
  let prev = '';
  for (let i = 0; i < 10; i += 1) prev = appendJournal(root, { txn: 't', row: i }, prev);
  const file = join(journalDir(root), 'journal.jsonl');
  const original = readFileSync(file, 'utf8');
  const lines = original.split('\n');
  lines[2] = lines[2]!.slice(0, 18) + 'CORRUPT';
  writeFileSync(file, lines.join('\n'));
  assert.equal(auditJournal(root).ok, false);
  const repaired = repairJournalWithEcc(root);
  assert.equal(repaired.ok, true, repaired.errors.join('; '));
  assert.equal(repaired.repaired, 1);
  assert.equal(readFileSync(file, 'utf8'), original);
  assert.equal(auditJournal(root).ok, true);

  const lines2 = original.split('\n');
  for (const i of [0, 1, 2]) lines2[i] = 'broken' + i;
  writeFileSync(file, lines2.join('\n'));
  const failed = repairJournalWithEcc(root);
  assert.equal(failed.ok, false);
  assert.ok(failed.errors.some((e) => /parity|damaged/.test(e)));
  assert.equal(chainHead(root), prev);
});

test('Fisher A/B gate is exact and fail-closed', () => {
  const good = fisherAbCheck({ a: { successes: 9, failures: 0 }, b: { successes: 0, failures: 9 } });
  assert.equal(good.ok, true);
  assert.match(good.detail, /exact two-sided Fisher p=1\/24310/);
  const weak = fisherAbCheck({ a: { successes: 5, failures: 5 }, b: { successes: 5, failures: 5 } });
  assert.equal(weak.ok, false);
  const bad = fisherAbCheck({ a: { successes: -1, failures: 0 }, b: { successes: 0, failures: 0 } });
  assert.equal(bad.ok, false);
});

test('covenant: no RNG in src, exact decision witness, and deterministic replay corpus', () => {
  const files: string[] = [];
  const walk = (dir: string): void => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, entry.name);
      if (entry.isDirectory()) walk(full);
      else if (entry.name.endsWith('.ts')) files.push(full);
    }
  };
  walk(join(ROOT, 'src'));
  for (const file of files) {
    const source = readFileSync(file, 'utf8');
    assert.doesNotMatch(source, /Math\.random\s*\(/, pathRelative(ROOT, file));
  }
  const mass = focused(['b', 'a'], rat(3n, 4n));
  const d1 = decide(mass, { minBelief: rat(1n, 2n), maxConflict: rat(1n, 10n) });
  const d2 = decide(mass, { minBelief: rat(1n, 2n), maxConflict: rat(1n, 10n) });
  assert.deepEqual(d1, d2);
  if (d1.claim.status === 'proven') {
    assert.ok(d1.claim.evidence?.some((e) => e.kind === 'belief'));
  }
  const ev1 = placementBelief({ placements: [1, 2], tier: 'exact' });
  const ev2 = placementBelief({ placements: [1, 2], tier: 'exact' });
  assert.deepEqual(ev1.decision, ev2.decision);
  assert.deepEqual(reduceGroupoidPlan([]), reduceGroupoidPlan([]));
});

function pathRelative(base: string, file: string): string {
  return file.slice(base.length).replace(/^[\\/]/, '').replace(/\\/g, '/');
}
