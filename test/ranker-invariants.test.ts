// Strengthened covenant: the model may rank, never check or promote.
// Covers modelFree provenance, promotion-site audit, artifact pinning,
// rank-don't-prune with unknown:truncated, determinism and harness labels.

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { join, resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  proven, observed, derived, estimated, verify, unknown,
  isModelFreeEvidence, isModelFreeWitness, modelDependentEvidence,
  type EvidenceRef,
} from '../src/claim.js';
import {
  buildCertificates, certificateHash, verifyCertificate,
} from '../src/certificate.js';
import {
  RANKER_FORMAT, RANKER_TRUNCATED_REASON, rankerSha, resolveRankerPin,
  rankerEvidence, rankCandidates, withRankBudget, rankWithBudget,
  isTruncatedUnknown, extractHarnessVerdictLabels, isHarnessVerdictRow,
  type RankerArtifact,
} from '../src/ranker.js';
import { alignmentPosterior } from '../src/alignment.js';
import type { Op } from '../src/types.js';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const MODEL_SHA = 'a'.repeat(64);
const rankerEv: EvidenceRef = {
  kind: 'ranker', id: 'ranker:test', digest: MODEL_SHA,
  modelFree: false, modelSha: MODEL_SHA,
};

function makeArtifact(weights: number[] = [2, 1], features = ['cost', 'exact_first'], bias = 0): RankerArtifact {
  return {
    format: RANKER_FORMAT,
    id: 'test-ranker',
    features,
    weights,
    bias,
  };
}

test('model-dependent evidence cannot appear in a proven or established witness chain', () => {
  assert.equal(isModelFreeEvidence(rankerEv), false);
  assert.equal(isModelFreeWitness([rankerEv]), false);
  assert.equal(isModelFreeWitness([{ kind: 'check', id: 'hash' }]), true);
  assert.deepEqual(modelDependentEvidence([{ kind: 'check' }, rankerEv]), [rankerEv]);

  for (const claim of [
    proven(true, [rankerEv]),
    observed(true, [rankerEv]),
    derived(true, [rankerEv]),
    verify(unknown<boolean>('pre'), { ok: true, evidence: [rankerEv] }),
  ]) {
    assert.equal(claim.status, 'unknown', 'model evidence is refused, not promoted');
    assert.match(claim.reason || '', /model-dependent|promotion refused/);
    assert.notEqual(String(claim.status), 'proven');
  }

  const missingPin = estimated('score', [{ kind: 'ranker', modelFree: false }]);
  assert.equal(missingPin.status, 'unknown');
  assert.match(missingPin.reason || '', /modelSha/);
  const pinned = estimated('score', [rankerEv]);
  assert.equal(pinned.status, 'estimated');
});

test('certificate provenance rejects model-dependent evidence and accepts model-free proof evidence', () => {
  const base: any = {
    index: 0, path: 'a.ts', kind: 'write', rules: ['insert'],
    contentSha: '0'.repeat(64), hunks: [],
  };
  const clean = {
    ...base,
    evidence: [{ kind: 'check', id: 'sha', modelFree: true }],
  };
  const cleanCert = { ...clean, sha256: certificateHash(clean) };
  assert.equal(verifyCertificate(cleanCert).ok, true);

  const tainted = { ...base, evidence: [rankerEv] };
  const taintedCert = { ...tainted, sha256: certificateHash(tainted) };
  const check = verifyCertificate(taintedCert);
  assert.equal(check.ok, false);
  assert.match(check.reason || '', /model-dependent evidence/);

  // buildCertificates never copies advisory ranker evidence into proof provenance.
  const op: Op = { kind: 'write', path: 'a.ts', content: 'x' };
  const certs = buildCertificates([op]);
  assert.equal(verifyCertificate(certs[0]).ok, true);
});

test('promotion-site audit: every proven( call site carries a non-model evidence argument', () => {
  const files: string[] = [];
  const walk = (dir: string): void => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, entry.name);
      if (entry.isDirectory()) walk(full);
      else if (entry.name.endsWith('.ts')) files.push(full);
    }
  };
  walk(join(ROOT, 'src'));
  let sites = 0;
  for (const file of files) {
    const source = readFileSync(file, 'utf8');
    const code = maskNonCode(source);
    const re = /(^|[^A-Za-z0-9_$.])proven(?:<[^>]*>)?\s*\(/g;
    let match: RegExpExecArray | null;
    while ((match = re.exec(code))) {
      const at = match.index + match[1]!.length;
      const before = code.slice(Math.max(0, at - 20), at);
      if (/function\s*$/.test(before)) continue;
      const open = source.indexOf('(', at);
      if (open < 0) continue;
      const close = matchingParen(source, open);
      assert.ok(close > open, `${file}: unmatched proven( call`);
      const args = splitArgs(source.slice(open + 1, close));
      assert.ok(args.length >= 2 && args[1]!.trim().length > 0 && args[1]!.trim() !== '[]',
        `${file}: proven( call site must carry a layer-0 witness`);
      assert.doesNotMatch(args[1]!, /modelFree\s*:\s*false|kind\s*:\s*['"]ranker['"]/,
        `${file}: proven( must not receive ranker evidence`);
      sites += 1;
    }
  }
  assert.ok(sites > 20, 'audit actually enumerated proven sites');
});

function maskNonCode(source: string): string {
  const out = source.split('');
  let state: 'code' | 'line' | 'block' | 'single' | 'double' | 'template' = 'code';
  for (let i = 0; i < source.length; i += 1) {
    const ch = source[i]!;
    const next = source[i + 1] ?? '';
    if (state === 'code') {
      if (ch === '/' && next === '/') { state = 'line'; out[i] = ' '; continue; }
      if (ch === '/' && next === '*') { state = 'block'; out[i] = ' '; continue; }
      if (ch === "'") { state = 'single'; out[i] = ' '; continue; }
      if (ch === '"') { state = 'double'; out[i] = ' '; continue; }
      if (ch === '`') { state = 'template'; out[i] = ' '; continue; }
      continue;
    }
    if (state === 'line') {
      if (ch === '\n') { state = 'code'; continue; }
      out[i] = ' ';
      continue;
    }
    if (state === 'block') {
      if (ch === '*' && next === '/') { out[i] = ' '; out[i + 1] = ' '; i += 1; state = 'code'; continue; }
      if (ch !== '\n') out[i] = ' ';
      continue;
    }
    if (state === 'template') {
      if (ch === '\\') { out[i] = ' '; if (source[i + 1] !== undefined && source[i + 1] !== '\n') out[i + 1] = ' '; i += 1; continue; }
      if (ch === '`') { out[i] = ' '; state = 'code'; continue; }
      if (ch !== '\n') out[i] = ' ';
      continue;
    }
    // single/double quoted strings
    const quote = state === 'single' ? "'" : '"';
    if (ch === '\\') { out[i] = ' '; if (source[i + 1] !== undefined && source[i + 1] !== '\n') out[i + 1] = ' '; i += 1; continue; }
    if (ch === quote) { out[i] = ' '; state = 'code'; continue; }
    if (ch !== '\n') out[i] = ' ';
  }
  return out.join('');
}

function matchingParen(text: string, open: number): number {
  let depth = 0;
  let quote = '';
  for (let i = open; i < text.length; i += 1) {
    const ch = text[i]!;
    if (quote) {
      if (ch === '\\') { i += 1; continue; }
      if (ch === quote) quote = '';
      continue;
    }
    if (ch === '"' || ch === "'" || ch === '`') { quote = ch; continue; }
    if (ch === '(') depth += 1;
    else if (ch === ')') {
      depth -= 1;
      if (depth === 0) return i;
    }
  }
  return -1;
}

function splitArgs(text: string): string[] {
  const out: string[] = [];
  let depth = 0;
  let quote = '';
  let cur = '';
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i]!;
    if (quote) {
      cur += ch;
      if (ch === '\\') { cur += text[++i] ?? ''; continue; }
      if (ch === quote) quote = '';
      continue;
    }
    if (ch === '"' || ch === "'" || ch === '`') { quote = ch; cur += ch; continue; }
    if (ch === '(' || ch === '[' || ch === '{') depth += 1;
    else if (ch === ')' || ch === ']' || ch === '}') depth -= 1;
    if (ch === ',' && depth === 0) { out.push(cur); cur = ''; continue; }
    cur += ch;
  }
  if (cur.trim()) out.push(cur);
  return out;
}

test('ranker artifact is content-addressed and changing it without the pin fails closed', () => {
  const artifact = makeArtifact();
  const sha = rankerSha(artifact);
  assert.match(sha, /^[0-9a-f]{64}$/);
  const good = resolveRankerPin({ rankerArtifact: artifact, rankerModelSha: sha });
  assert.equal(good.ok, true);
  assert.equal(good.modelSha, sha);
  const evidence = rankerEvidence(good)!;
  assert.equal(evidence.kind, 'ranker');
  assert.equal(evidence.modelFree, false);
  assert.equal(evidence.modelSha, sha);

  // Missing pin and changed artifact both fail closed.
  assert.equal(resolveRankerPin({ rankerArtifact: artifact }).ok, false);
  const changed = makeArtifact([999, 1]);
  assert.equal(resolveRankerPin({ rankerArtifact: changed, rankerModelSha: sha }).ok, false);
  assert.match(resolveRankerPin({ rankerArtifact: changed, rankerModelSha: sha }).reason || '', /pin mismatch/);
  // Pin keeps matching regardless of object key order.
  const reordered = { bias: 0, weights: [2, 1], features: ['cost', 'exact_first'], id: 'test-ranker', format: RANKER_FORMAT };
  assert.equal(rankerSha(reordered as any), sha);
});

test('ranker reorders but never prunes; exhausted budgets are unknown:truncated, never bare unknown', () => {
  const artifact = makeArtifact([1], ['score']);
  const pin = rankerSha(artifact);
  const opts = { rankerArtifact: artifact, rankerModelSha: pin };
  const items = [
    { id: 'a', score: 1 },
    { id: 'b', score: 9 },
    { id: 'c', score: 3 },
    { id: 'd', score: 7 },
  ];
  const rank = rankCandidates(items, (item) => ({ score: item.score }), opts);
  assert.equal(rank.ok, true);
  assert.equal(rank.enabled, true);
  assert.deepEqual(rank.ordered.map((x) => x.id), ['b', 'd', 'c', 'a']);
  assert.deepEqual(rank.unranked, items);
  assert.equal(rank.pruned, 0);
  assert.equal(rank.allExamined, true);
  assert.equal(rank.truncated, false);
  assert.deepEqual(new Set(rank.examined.map((x) => x.id)), new Set(items.map((x) => x.id)));

  const full = withRankBudget(rank, 4);
  assert.equal(full.status, 'complete');
  assert.equal(full.truncated, false);
  assert.equal(full.allExamined, true);
  assert.equal(full.ordered.length, 4);
  assert.equal(isTruncatedUnknown(full), false);

  const cut = rankWithBudget(items, (item) => ({ score: item.score }), 2, opts);
  assert.equal(cut.status, 'unknown');
  assert.equal(cut.reason, RANKER_TRUNCATED_REASON);
  assert.equal(cut.reason, 'unknown:truncated');
  assert.equal(cut.unknownLabel, 'unknown:truncated');
  assert.equal(cut.truncated, true);
  assert.equal(cut.allExamined, false);
  assert.equal(cut.ordered.length, 4, 'the ranker itself still keeps every candidate');
  assert.equal(cut.ranked.length, 4);
  assert.equal(cut.pruned, 0);
  assert.equal(cut.examined.length, 2);
  assert.equal(isTruncatedUnknown(cut), true);

  // Disabled ranker preserves order and all candidates.
  const off = rankCandidates(items, (item) => ({ score: item.score }), {});
  assert.equal(off.ok, true);
  assert.equal(off.enabled, false);
  assert.deepEqual(off.ordered, items);
});

test('ranker scoring is deterministic across repeated calls and feature key order', () => {
  const artifact = makeArtifact([3, -2, 5], ['alpha', 'beta', 'gamma'], 7);
  const pin = rankerSha(artifact);
  const opts = { rankerArtifact: artifact, rankerModelSha: pin };
  const items = Array.from({ length: 20 }, (_, i) => ({ id: `i${i}`, alpha: i % 5, beta: (i * 3) % 7, gamma: i % 2 }));
  const forward = rankCandidates(items, (item) => ({ alpha: item.alpha, beta: item.beta, gamma: item.gamma }), opts);
  const keyReordered = rankCandidates(items, (item) => ({ gamma: item.gamma, alpha: item.alpha, beta: item.beta }), opts);
  const again = rankCandidates(items, (item) => ({ alpha: item.alpha, beta: item.beta, gamma: item.gamma }), opts);
  assert.deepEqual(forward, again);
  assert.deepEqual(forward.ordered, keyReordered.ordered);
  for (const entry of forward.ranked) {
    const expected = BigInt(7) + 3n * BigInt(entry.features[0]!) - 2n * BigInt(entry.features[1]!) + 5n * BigInt(entry.features[2]!);
    assert.equal(entry.scoreExact, expected.toString());
  }
});

test('alignment ranker advisory score never enters unique and surfaces truncated state', () => {
  const artifact = makeArtifact([2, 1], ['exact_first', 'exact_last']);
  const pin = rankerSha(artifact);
  const opts = { rankerArtifact: artifact, rankerModelSha: pin };
  const text = ['a();', 'b();', 'c();'].join('\n');
  const base = alignmentPosterior(text, 'b();');
  const withRanker = alignmentPosterior(text, 'b();', opts);
  assert.equal(withRanker.unique, base.unique, 'advisory score must not change proof uniqueness');
  assert.equal(withRanker.best?.start, base.best?.start);
  assert.equal(withRanker.ranker?.source, 'ranker');
  assert.equal(withRanker.ranker?.modelSha, pin);
  assert.equal(withRanker.ranker?.status, 'complete');
  assert.ok(withRanker.ranker!.scores.length >= 1);

  // A mismatched pin fails closed in the advisory block, not by promoting.
  const badPin = alignmentPosterior(text, 'b();', { rankerArtifact: artifact, rankerModelSha: 'b'.repeat(64) });
  assert.equal(badPin.ranker?.status, 'unknown');
  assert.match(badPin.ranker?.reason || '', /pin mismatch/);
  assert.equal(badPin.unique, base.unique);
});

test('ranker training labels come only from direct harness verdicts', () => {
  const rows = [
    { name: 'feedback', seq: 1, hash: 'f1', tags: { ok: 'ok', warnings: '0' } },
    { name: 'tool_verdict', seq: 2, hash: 'v1', tags: { verdict: 'ok', kind: 'edit', reason: 'applied', lang: 'ts' } },
    { name: 'tool_verdict', seq: 3, hash: 'v2', tags: { verdict: 'failed', kind: 'edit', reason: 'not_found', tier: 'stale' } },
    { name: 'tool_verdict', seq: 4, hash: 'v3', tags: { verdict: 'unknown', kind: 'read' } },
    { name: 'response', seq: 5, hash: 'r1', tags: { outcome: 'ok' } },
    { name: 'outcome', seq: 6, hash: 'o1', tags: { state: 'failed' } },
  ];
  assert.equal(isHarnessVerdictRow(rows[0]), false);
  assert.equal(isHarnessVerdictRow(rows[1]), true);
  const set = extractHarnessVerdictLabels(rows);
  assert.equal(set.source, 'harness-verdict-only');
  assert.equal(set.examples.length, 2);
  assert.deepEqual(set.examples.map((e) => [e.id, e.label, e.outcome]), [['v1', 1, 'ok'], ['v2', 0, 'failed']]);
  assert.ok(set.examples.every((e) => e.source === 'harness-verdict'));
  assert.ok(set.rejected.some((r) => r.source === 'feedback' && /manual feedback/.test(r.reason)));
  assert.ok(set.rejected.some((r) => r.source === 'response'));
  assert.ok(set.rejected.some((r) => r.source === 'outcome'));
  assert.ok(set.rejected.some((r) => /unknown/.test(r.reason)));
  assert.equal(set.totalRows, rows.length);
});
