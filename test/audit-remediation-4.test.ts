// Regression tests for audit remediation 4 (P0-4/P2/P3 and upgrades).

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync, readFileSync, utimesSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  CANONICAL_VECTORS, CANONICAL_VERSION, canonicalJson,
} from '../src/canonical.js';
import { policyDigest } from '../src/policy.js';
import { buildPlan, verifyPlan, verifyPlanStructure, planDigest } from '../src/plan.js';
import { combine, focused } from '../src/belief.js';
import { placementBelief } from '../src/placement-belief.js';
import { rat, formatRational, compareRationals } from '../src/posterior.js';
import { runOfflinePropagationPair } from '../src/propagation.js';
import {
  recordPathProfile, pathProfiles,
} from '../src/profiles.js';
import {
  clearTagCollisionReport, tag, tagCollisionReport, verdictsFromMetricsFileCached,
  clearVerdictCache, measure, decide, DEFAULT_POLICY,
} from '../src/posterior.js';
import {
  extractHarnessVerdictLabels, isHarnessVerdictRow, canonicalRankerJson,
} from '../src/ranker.js';
import { calibrateTierWeights, calibratedTierWeightMap } from '../src/placement-calibration.js';
import { scoreProbeCandidate, autoBind } from '../src/probe-score.js';
import { REACTION_LEXICONS, reactionLexiconCollisions, parseReaction } from '../src/reactions.js';
import { canonicalJson as tmsCanonicalJson } from '../src/tms.js';
import type { Hunk, Op } from '../src/types.js';

const tempDir = (prefix: string): string => mkdtempSync(join(tmpdir(), prefix));

const hunk = (oldText: string, newText: string): Hunk => ({
  header: null, startOld: 1, startNew: 1,
  changes: [{ type: 'del', text: oldText }, { type: 'add', text: newText }],
});

test('P0-1: postconditions do not require absent text when a sibling hunk re-adds it', () => {
  const op: Op = {
    kind: 'update', path: 'a.ts',
    hunks: [
      hunk('const A = 1;', 'const A = 2;'),
      hunk('const B = 1;', 'const A = 1;'),
    ],
  };
  const plan = buildPlan([op], { certificates: false });
  const notContains = plan.postconditions.filter((c) => c.kind === 'content-not-contains');
  assert.equal(notContains.some((c) => c.text === 'const A = 1;'), false);
  assert.ok(plan.postconditions.some((c) => c.kind === 'content-contains' && c.text === 'const A = 2;'));
  assert.ok(plan.postconditions.some((c) => c.kind === 'content-contains' && c.text === 'const A = 1;'));
});

test('P2-1/P2-4: one canonicalizer, JSON-pure ops and digest-stamped policy in plans', () => {
  for (const v of CANONICAL_VECTORS) assert.equal(canonicalJson(v.input), v.json);
  assert.notEqual(canonicalJson(Number.NaN), canonicalJson(null));
  assert.notEqual(canonicalJson(Number.POSITIVE_INFINITY), canonicalJson(Number.NEGATIVE_INFINITY));
  assert.equal(canonicalJson({ b: 1, a: 2 }), tmsCanonicalJson({ b: 1, a: 2 }));
  assert.equal(canonicalJson({ b: 1, a: 2 }), JSON.parse('{"a":2,"b":1}') && canonicalJson({ b: 1, a: 2 }));

  const op: Op = { kind: 'add', path: 'new.ts', content: 'export const x = 1;\n' };
  const plan = buildPlan([op], { certificates: false });
  assert.equal(plan.canonicalVersion, CANONICAL_VERSION);
  assert.equal(plan.policyDigest, policyDigest());
  assert.equal(plan.digest, planDigest(plan));
  const structure = verifyPlanStructure(plan);
  assert.equal(structure.ok, true);
  assert.equal(verifyPlan(plan).ok, false, 'execution without state stays unproven');
  const tampered = { ...plan, policyDigest: '0'.repeat(64) };
  const bad = verifyPlanStructure(tampered);
  assert.equal(bad.ok, false);
  assert.ok(bad.faults.some((f) => /policy digest mismatch/.test(f)));
  assert.throws(() => buildPlan([{ kind: 'add', path: 'x', content: Number.NaN as unknown as string }]));
});

test('P0-3/P0-4: pairwise conflict is exposed/gated and sub-normalized alignment keeps vacuity', () => {
  const combined = combine(focused(['p'], rat(3n, 4n)), focused(['q'], rat(3n, 4n)));
  assert.equal(formatRational(combined.pairwiseK), '0.5625');
  assert.equal(formatRational(combined.conflict), '0.5625');
  assert.equal(formatRational(combined.mass.lastConflict!), '0.5625');

  const gated = placementBelief({ placements: [1], tier: 'exact', startOld: 100, driftWindow: 2 });
  assert.equal(formatRational(gated.pairwiseK), '0.48');
  assert.equal(gated.gated, true);
  assert.equal(gated.decision.claim.status, 'unknown');
  assert.ok(gated.conflictReason);

  const sub = placementBelief({
    placements: [], tier: 'none',
    alignment: [{ start: 2, p: rat(1n, 2n) }],
  });
  assert.equal(formatRational(sub.vacuity), '0.7');
  assert.equal(sub.decision.claim.status, 'unknown');

  const over = placementBelief({
    placements: [], tier: 'none',
    alignment: [{ start: 1, p: rat(1n, 1n) }, { start: 2, p: rat(1n, 1n) }],
  });
  assert.ok((over.warnings || []).some((w) => /sums to 2\/1 > 1/.test(w)));
});

test('P0-2: typecheck oracle diffs pre-existing diagnostics instead of counting them', () => {
  const preexisting = { 'src/a.ts': 'export const x: number = "oops";\n' };
  const clean = runOfflinePropagationPair(preexisting, preexisting, { oracle: 'tsc', oracleBudgetMs: 60_000 });
  assert.equal(clean.typecheck.status, 'passed');
  assert.equal(clean.typecheck.regressions, 0);
  assert.equal(clean.typecheck.fixed, 0);
  assert.equal(clean.typecheck.baselineDiagnostics, 1);
  assert.ok((clean.typecheck.tscVersion || '').length > 0);
  assert.match(String(clean.typecheck.tsconfigDigest), /^[0-9a-f]{64}$/);

  const before = {
    'src/lib.ts': 'export function add(a: number, b: number, c: number, d: number): number {\n  return a + b + c + d;\n}\n',
    'src/app.ts': 'import { add } from "./lib";\nexport function main() {\n  return add(1, 2, 3, 4);\n}\n',
  };
  const after = {
    'src/lib.ts': 'export function add(a: number, b: number): number {\n  return "bad";\n}\n',
    'src/app.ts': 'import { add } from "./lib";\nexport function main() {\n  return add(1, 2);\n}\n',
  };
  const broken = runOfflinePropagationPair(before, after, { oracle: 'tsc', oracleBudgetMs: 60_000 });
  assert.equal(broken.typecheck.status, 'failed');
  assert.ok((broken.typecheck.regressions || 0) >= 1);
  assert.equal(broken.landedCandidates, 1);
  assert.equal(broken.candidateTotal, 1);
  assert.equal(broken.candidateRate, 1);
});

test('P1-1/P3: pathProfiles is unchecked with digest, explicit false profile values survive', () => {
  const root = tempDir('thaum-prof4-');
  try {
    mkdirSync(join(root, 'src'), { recursive: true });
    writeFileSync(join(root, 'src', 'app.js'), 'const a = 1;\n');
    recordPathProfile(root, { path: 'src/app.js', fuzzy: true, readFirst: true, reason: 't1' });
    recordPathProfile(root, { path: 'src/app.js', fuzzy: false, reason: 't2' });
    const listed = pathProfiles(root);
    assert.equal(listed.length, 1);
    assert.equal(listed[0]!.status, 'unchecked');
    assert.ok(listed[0]!.expectedDigest);
    assert.equal(listed[0]!.profile.fuzzy, false);
    assert.equal(listed[0]!.profile.readFirst, true);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('P1-3/P2-2/P2-3: tag collisions are reported, cache is content-addressed, row readers agree', () => {
  clearTagCollisionReport();
  assert.equal(tag('Not Found'), 'not_found');
  assert.equal(tag('not_found'), 'not_found');
  const report = tagCollisionReport();
  assert.ok(report.some((c) => c.tag === 'not_found' && c.variants >= 2));
  const longA = tag(`${'a'.repeat(40)}X`);
  const longB = tag(`${'a'.repeat(40)}Y`);
  assert.notEqual(longA, longB);

  const dir = tempDir('thaum-post4-');
  try {
    const file = join(dir, 'metrics.jsonl');
    const rowOk = JSON.stringify({ seq: 1, name: 'tool_verdict', tags: { verdict: 'ok', kind: 'edit', reason: 'not_foundxxxx' } });
    const rowBad = JSON.stringify({ seq: 1, name: 'tool_verdict', tags: { verdict: 'failed', kind: 'edit', reason: 'not_found' } });
    assert.equal(rowOk.length, rowBad.length);
    writeFileSync(file, `${rowOk}\n`);
    clearVerdictCache();
    const first = verdictsFromMetricsFileCached(file);
    assert.equal(first.rows[0]!.outcome, 'ok');
    const stamp = new Date();
    utimesSync(file, stamp, stamp);
    writeFileSync(file, `${rowBad}\n`);
    utimesSync(file, stamp, stamp);
    const second = verdictsFromMetricsFileCached(file);
    assert.equal(second.rows[0]!.outcome, 'failed', 'same size+mtime still invalidates by content digest');

    const rows = [
      { name: 'tool_verdict', tags: { verdict: 'ok', kind: 'edit', reason: 'not_found' } },
      { event: 'tool_verdict', outcome: 'failed', kind: 'edit', reason: 'not_found' },
      { name: 'feedback', outcome: 'ok' },
    ];
    const labels = extractHarnessVerdictLabels(rows);
    assert.equal(labels.examples.length, 2);
    assert.equal(labels.rejected.length, 1);
    assert.equal(isHarnessVerdictRow(rows[1]!), true);
    const batch = { file: 'x', missing: false, digest: 'd', badLines: 0, rows: [
      { outcome: 'ok' as const, kind: 'edit', reason: 'not_found' },
      { outcome: 'failed' as const, kind: 'edit', reason: 'not_found' },
    ] };
    const measured = measure('repair|kind=edit|reason=not_found', batch, (r) => `repair|kind=${r.kind}|reason=${r.reason}`);
    assert.equal(measured.status, 'measured');
    assert.ok(canonicalRankerJson({ format: 'thaum-ranker-v1', features: ['a'], weights: [1] }).includes('"features":["a"]'));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('P1-4/P2-3/upgrades: probe tiers, calibration provenance and e-process certificate', () => {
  const unknown = scoreProbeCandidate({ path: 'a.ts', tier: 'mystery', matched: 1, total: 1 });
  assert.equal(unknown.tier, 'none');
  assert.equal(unknown.score, 0);
  assert.equal(autoBind([unknown]), null);
  const exact = scoreProbeCandidate({ path: 'a.ts', tier: 'exact', matched: 1, total: 1 });
  const loose = scoreProbeCandidate({ path: 'b.ts', tier: 'loose', matched: 1, total: 1 });
  assert.equal(autoBind([exact, loose])?.path, 'a.ts');

  const calib = calibrateTierWeights([
    { tier: 'exact', correct: true },
    { tier: 'exact', correct: true },
    { tier: 'exact', correct: false },
    { tags: { tier: 'loose', verdict: 'failed' } },
    { tags: { tier: 'loose', verdict: 'ok' } },
  ]);
  assert.equal(calib.weights.exact!.provenance, 'measured');
  assert.deepEqual(calib.weights.exact!.weight, rat(3n, 5n)); // (2+1)/(3+2)
  assert.equal(calib.weights.fuzzy!.provenance, 'default');
  assert.match(calib.digest, /^[0-9a-f]{64}$/);
  assert.equal(calib.policyDigest, policyDigest());
  const ev = placementBelief({
    placements: [1], tier: 'exact',
    calibratedTierWeights: calibratedTierWeightMap(calib),
  });
  assert.equal(ev.calibrated, true);
  assert.equal(ev.policyDigest, policyDigest());

  const post = measure('repair|kind=edit|reason=not_found', {
    file: 'x', missing: false, digest: 'd', badLines: 0,
    rows: [
      ...Array.from({ length: 40 }, () => ({ outcome: 'ok' as const, kind: 'edit', reason: 'not_found' })),
      ...Array.from({ length: 5 }, () => ({ outcome: 'failed' as const, kind: 'edit', reason: 'not_found' })),
    ],
  }, (r) => `repair|kind=${r.kind}|reason=${r.reason}`);
  const decision = decide(post);
  assert.equal(decision.action, 'auto');
  assert.equal(decision.policyDigest, policyDigest());
  assert.ok(decision.certificate);
  assert.equal(decision.certificate!.policyDigest, policyDigest());
  assert.equal(formatRational(decision.certificate!.threshold), '2');
  assert.ok(compareRationals(decision.certificate!.eValue, decision.certificate!.threshold) >= 0);
  assert.deepEqual(DEFAULT_POLICY.minTrials, 8n);
});

test('P3: reaction lexicons are collision-free and metrics ledger rotates when oversized', () => {
  assert.deepEqual(reactionLexiconCollisions(), []);
  for (const phrase of Object.keys(REACTION_LEXICONS.en)) {
    assert.ok(parseReaction(phrase), `en reaction ${phrase} parses`);
  }
  for (const phrase of Object.keys(REACTION_LEXICONS.zh)) {
    assert.ok(parseReaction(phrase), `zh reaction ${phrase} parses`);
  }
  const root = tempDir('thaum-metrics-rot-');
  try {
    mkdirSync(join(root, '.thaum'), { recursive: true });
    const file = join(root, '.thaum', 'metrics.jsonl');
    writeFileSync(file, '{"seq":0,"at":"x","name":"response","tags":{},"prev":"","hash":"h"}\n');
    writeFileSync(join(root, '.thaum', 'metrics.1.jsonl'), '');
    process.env.SYMBOLIC_METRICS_ROTATE_BYTES = '10';
    try {
      // Dynamic import keeps this test isolated from other metrics state.
      const { record, flush, reset, auditMetrics } = await_import_metrics();
      reset();
      record('response', { format: 'terminal' });
      const out = flush(root, { journalDir: '.thaum' });
      assert.equal(out.written, 1);
      assert.equal(auditMetrics(root).ok, true);
      assert.ok(readFileSync(join(root, '.thaum', 'metrics.2.jsonl'), 'utf8').includes('"name":"response"'));
    } finally {
      delete process.env.SYMBOLIC_METRICS_ROTATE_BYTES;
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

// Tiny lazy loader so the rotation test runs synchronously at top level.
function await_import_metrics(): { record: (n: string, t?: Record<string, unknown>) => void; flush: (r: string, o?: Record<string, unknown>) => { written: number }; reset: () => void; auditMetrics: (r: string) => { ok: boolean } } {
  // Static require is unavailable in ESM; use the already-loaded module via createRequire.
  return metricsModule;
}
import * as metricsModule from '../src/metrics.js';
