// Exact deterministic mathematics: Dempster-Shafer belief, observational
// quotienting, sequential e-processes/Fisher exact tests, rational Gini
// splitting and merge conflict witnesses.

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { rat, formatRational } from '../src/posterior.js';
import {
  focused, vacuous, combine, belief, plausibility, vacuity, decide, decisionJson,
} from '../src/belief.js';
import {
  ktProbability, codelengthBits, entropyBitsEnclosed, eProcess, eSufficient, fisherExact,
} from '../src/sequential.js';
import { giniImpurity, bestSplit, chooseGrowthSide } from '../src/growth.js';
import { mergeByPoset, tarjanScc } from '../src/merge-poset.js';
import { merge3 } from '../src/merge3.js';
import { resolveHunk, applyResolution } from '../src/hunk-resolution.js';
import { indexOf } from '../src/file-index.js';
import { packageRoot } from '../src/paths.js';

const frac = (r: { num: bigint; den: bigint }) => `${r.num}/${r.den}`;

test('belief: Dempster-Shafer combination, belief/plausibility, conflict and vacuum stay exact', () => {
  const vac = vacuous();
  assert.equal(frac(vacuity(vac)), '1/1');
  const d0 = decide(vac, { minBelief: rat(3n, 4n), maxConflict: rat(1n, 8n) });
  assert.equal(d0.top, null);
  assert.equal(d0.claim.status, 'unknown');
  assert.match(d0.claim.reason || '', /vacuous/);

  const one = focused(['p1'], rat(4n, 5n));
  assert.equal(frac(belief(one, 'p1')), '4/5');
  assert.equal(frac(plausibility(one, 'p1')), '1/1');
  const d1 = decide(one, { minBelief: rat(3n, 4n), maxConflict: rat(1n, 8n) });
  assert.equal(d1.top, 'p1');
  assert.equal(d1.claim.status, 'proven');
  assert.equal(d1.claim.evidence[0]!.kind, 'belief');
  assert.deepEqual(d1.candidates.map((c) => c.id), ['p1']);
  assert.match(JSON.stringify(decisionJson(d1)), /"bel":"4\/5"/);

  // Same candidate combines to higher belief, zero conflict.
  const same = combine(focused(['p1'], rat(4n, 5n)), focused(['p1'], rat(3n, 4n)));
  assert.equal(same.conflict.num, 0n);
  assert.equal(frac(belief(same.mass, 'p1')), '19/20');
  assert.equal(frac(vacuity(same.mass)), '1/20');

  // Disjoint candidates conflict exactly: K = 3/4 * 3/4 = 9/16.
  const conflict = combine(focused(['p1'], rat(3n, 4n)), focused(['p2'], rat(3n, 4n)));
  assert.equal(frac(conflict.conflict), '9/16');
  assert.equal(frac(belief(conflict.mass, 'p1')), '3/7');
  assert.equal(frac(plausibility(conflict.mass, 'p1')), '4/7');
  assert.equal(frac(vacuity(conflict.mass)), '1/7');
  const d2 = decide(conflict.mass, { minBelief: rat(1n, 2n), maxConflict: rat(1n, 2n) });
  assert.equal(d2.claim.status, 'unknown');
  assert.match(d2.claim.reason || '', /conflicting evidence/);

  // Too-wide belief interval refuses proof even with a plausible top.
  const weak = decide(focused(['p1'], rat(1n, 2n)), { minBelief: rat(4n, 5n), maxConflict: rat(1n, 8n) });
  assert.equal(weak.claim.status, 'unknown');
  assert.match(weak.claim.reason || '', /only believed at 0\.5/);
});

test('sequential: KT probability, integer codelengths, enclosed entropy, e-process and Fisher exact', () => {
  assert.equal(frac(ktProbability([2n, 0n])), '3/8');
  assert.equal(frac(ktProbability([1n, 1n])), '1/8');
  assert.deepEqual(codelengthBits(rat(1n, 4n)), { lo: 2n, hi: 3n });
  const ent = entropyBitsEnclosed([rat(1n, 2n), rat(1n, 2n)]);
  assert.equal(formatRational(ent.lo), '1');
  assert.equal(formatRational(ent.hi), '2');

  const proc = eProcess([1, 1, 1, 1], { p0: rat(1n, 2n), p1: rat(3n, 4n) });
  // Wealth = (1.5)^4 = 81/16; bound = 16/81.
  assert.equal(frac(proc.bet.wealth), '81/16');
  assert.equal(frac(proc.bound), '16/81');
  assert.equal(proc.sufficient(rat(1n, 4n)), true);
  assert.equal(proc.sufficient(rat(1n, 8n)), false);
  assert.equal(eSufficient(proc.bet, rat(1n, 8n)), false);

  // Fisher exact 2×2 [[3,0],[0,3]] tail = 1 / C(6,3) = 1/20.
  assert.equal(frac(fisherExact(3n, 0n, 0n, 3n)), '1/20');
  assert.equal(frac(fisherExact(1n, 1n, 1n, 1n)), '5/6');
});

test('growth: exact rational Gini chooser picks the discriminating context side', () => {
  const cands = [
    { id: 'a', weight: rat(1n, 2n), window: ['left-a', 'same'] },
    { id: 'b', weight: rat(1n, 2n), window: ['left-b', 'same'] },
  ];
  assert.equal(frac(giniImpurity(cands)), '1/2');
  const split = bestSplit(cands, 0);
  assert.equal(split.line, 0);
  assert.equal(split.text, 'left-a');
  assert.equal(frac(split.gain), '1/2');
  assert.deepEqual(split.keptIds, ['a']);
  assert.equal(bestSplit(cands, 1).line, null);
  const side = chooseGrowthSide(cands, 'a', 0, 1);
  assert.equal(side.side, 'left');
  assert.equal(frac(side.gain), '1/2');
});

test('observational quotienting proves identical outputs and names distinct choices', () => {
  const index = indexOf('foo\nfoo\n');
  const hunk = (text: string) => ({
    changes: [{ type: 'del' as const, text: 'foo' }, { type: 'add' as const, text }],
    header: null, startOld: null, startNew: null,
  });
  const same = resolveHunk(index, hunk('foo\nfoo'), { maxContext: 0 });
  assert.equal(same.kind, 'exact');
  if (same.kind !== 'exact') return;
  const q = same.rewrite.quotient;
  assert.equal(q?.kind, 'quotient');
  assert.equal(q?.witnesses, 2);
  const expectedDigest = createHash('sha256').update('foo\nfoo\nfoo\n').digest('hex');
  assert.equal(q?.digest, expectedDigest);
  const applied = applyResolution(index, same);
  assert.equal(applied.ok, true);
  if (applied.ok) assert.equal(applied.text, 'foo\nfoo\nfoo\n');

  const distinct = resolveHunk(index, hunk('bar'), { maxContext: 0 });
  assert.equal(distinct.kind, 'ambiguous');
  if (distinct.kind !== 'ambiguous') return;
  assert.equal(distinct.distinct, 2);
  assert.match(distinct.reason, /each of 2 choices produces a different file/);
});

test('merge3 and merge-poset expose conflict line witnesses, not only counts', () => {
  const merged = merge3('a\nb\nc', 'a\nX\nc', 'a\nY\nc');
  assert.equal(merged.ok, false);
  assert.equal(merged.conflicts, 1);
  assert.deepEqual(merged.witnesses, [{ lines: [2], kind: 'overlap' }]);

  const poset = mergeByPoset(
    ['a', 'b'],
    { ins: [{ at: 1, text: ['x'] }] },
    { ins: [{ at: 0, text: ['y'] }] },
  );
  assert.equal(poset.ok, true);
  assert.equal(poset.text, 'y\na\nx\nb');
  const conflict = mergeByPoset(
    ['a', 'b'],
    { del: [[1, 1]] },
    { keep: [[1, 1]] },
  );
  assert.equal(conflict.ok, false);
  assert.deepEqual(conflict.conflicts[0]!.lines, [2]);
  const scc = tarjanScc(['a', 'b'], [['a', 'b'], ['b', 'a']]);
  assert.equal(scc.components.length, 1);
  assert.deepEqual(scc.components[0], ['a', 'b']);
});

test('covenant: deterministic math modules contain no RNG and preserve exact decision ratios', () => {
  const root = packageRoot();
  for (const rel of ['src/belief.ts', 'src/sequential.ts', 'src/growth.ts', 'src/merge-poset.ts']) {
    const source = readFileSync(join(root, rel), 'utf8');
    assert.doesNotMatch(source, /Math\.random|Date\.now\(|new Date\(/);
  }
  const a = focused(['x'], rat(2n, 3n));
  const d1 = decide(a, { minBelief: rat(1n, 2n), maxConflict: rat(1n, 10n) });
  const d2 = decide(focused(['x'], rat(2n, 3n)), { minBelief: rat(1n, 2n), maxConflict: rat(1n, 10n) });
  assert.deepEqual(decisionJson(d1), decisionJson(d2));
});
