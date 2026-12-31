// P3 mechanisms: append-time journal invariants, strict learning-rate bounds,
// NFC expectation keys, alignment cost normalisation, ranker exact-start
// projection (B3) and optional-rewrite-safe receipts (S8).

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync, appendFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { appendJournal, auditJournal, chainHead, journalDir } from '../src/journal.js';
import { applyOpsToDisk, containedPath } from '../src/apply.js';
import { ClassicalConditioning, OperantConditioning } from '../src/behavior.js';
import { alignmentPosterior, alignmentCostsFrom } from '../src/alignment.js';
import { anchorOps } from '../src/anchors.js';
import { parseAny, hunkOld, hunkNew } from '../src/diff-parser.js';
import {
  RANKER_FORMAT, rankerSha, type RankerArtifact,
} from '../src/ranker.js';
import type { Op } from '../src/types.js';

const tempRoot = () => mkdtempSync(join(tmpdir(), 'thaum-p3-'));

test('appendJournal fails closed on head/prev/tail mismatch and auto-continues a valid chain', () => {
  const root = tempRoot();
  try {
    const h1 = appendJournal(root, { txn: 't1', row: 1 });
    assert.equal(chainHead(root), h1);
    assert.throws(
      () => appendJournal(root, { txn: 't2', row: 2 }, 'deadbeef'),
      /journal append invariant failed/,
    );
    const afterBad = auditJournal(root);
    assert.equal(afterBad.ok, true);
    assert.equal(afterBad.entries, 1);

    const h2 = appendJournal(root, { txn: 't2', row: 2 });
    assert.notEqual(h2, h1);
    assert.equal(chainHead(root), h2);
    assert.equal(auditJournal(root).ok, true);

    // A row written behind the head's back breaks the active tail invariant.
    appendFileSync(join(journalDir(root), 'journal.jsonl'), '{"tampered":true}\n');
    assert.throws(
      () => appendJournal(root, { txn: 't3', row: 3 }),
      /journal append invariant failed/,
    );
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('Rescorla-Wagner and operant learning rates reject out-of-range values instead of clamping', () => {
  const classical = new ClassicalConditioning();
  assert.throws(
    () => classical.condition(['bell'], 'food', { alpha: '3/2' }),
    /alpha must be between 0 and 1/,
  );
  assert.throws(
    () => classical.extinguish(['bell'], 'food', { beta: '-1/2' }),
    /beta must be between 0 and 1/,
  );
  const ok = classical.condition(['bell'], 'food', { alpha: '1/1', beta: '1/2' });
  assert.equal(ok.prediction.num, 0n);
  assert.equal(ok.strengths.bell?.num, 1n);

  const clamped = new OperantConditioning('3/2');
  assert.equal(clamped.reinforce('ctx', 'act', '1/1').strength.num, 1n);
  const operant = new OperantConditioning('1/2');
  assert.throws(
    () => operant.reinforce('ctx', 'act', '1/1', { learningRate: '-1/4' }),
    /learningRate must be between 0 and 1/,
  );
});

test('expectHashes joins NFC-normalized expectation keys against real paths', () => {
  const root = tempRoot();
  try {
    mkdirSync(join(root, 'src'), { recursive: true });
    const rel = 'src/caf\u00e9.txt'; // composed
    const decomposed = 'src/cafe\u0301.txt'; // NFD, canonicalized to the same key
    writeFileSync(join(root, rel), 'hello\n');
    const op: Op = { kind: 'write', path: rel, content: 'hello\n' };
    const res = applyOpsToDisk([op], { root, dryRun: true, expectHashes: { [decomposed]: 'absent' } });
    // The file exists, so expecting absence through an NFD spelling must fail closed.
    assert.equal(res.blocked, true);
    assert.equal(res.conflicts?.[0]?.path, rel);
    const a = containedPath(root, decomposed);
    const b = containedPath(root, rel);
    assert.ok(a && b);
    assert.equal(a!.normalize('NFC'), b!.normalize('NFC'));
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('alignment normalizes runtime cost objects without unsafe casts', () => {
  const parsed = alignmentCostsFrom({ indent: '4', gap: 7 });
  assert.equal(parsed.indent, 4n);
  assert.equal(parsed.gap, 7n);
  const post = alignmentPosterior('a\nb\nc\n', 'b', { costs: { indent: '3' } as any });
  assert.equal(post.costs.indent, 3n);
  assert.equal(post.unique, true);
});

test('B3: ranker probability is attached only from the score at the exact best start', () => {
  const artifact: RankerArtifact = {
    format: RANKER_FORMAT,
    id: 'p3-ranker',
    features: ['cost', 'exact_first'],
    weights: [2, 1],
    bias: 0,
  };
  const modelSha = rankerSha(artifact);
  const file = 'same\nmiddle\nsame\nend\n';
  const old = 'same';
  const align = alignmentPosterior(file, old, {
    rankerArtifact: artifact, rankerModelSha: modelSha,
  });
  if (align.ranker?.status === 'complete' && align.best) {
    const score = align.ranker.scores.find((s) => s.start === align.best!.start);
    assert.ok(score, 'complete ranker exposes the best candidate start');
    assert.equal(align.ranker.modelSha, modelSha);
  }

  const { ops } = parseAny('--- a/x.js\n+++ b/x.js\n@@ -1,1 +1,1 @@\n-same\n+changed\n');
  const anchored = anchorOps(ops, new Map([['x.js', [file]]]), {
    rankerArtifact: artifact, rankerModelSha: modelSha,
  });
  const receipt = (anchored.ops[0] as any)?.hunks?.[0]?.receipt;
  if (receipt?.probability && receipt.source === 'ranker') {
    assert.equal(receipt.modelSha, modelSha);
  }
  // A mismatched pin must never leak ranker probability into a receipt.
  const bad = anchorOps(ops, new Map([['x.js', [file]]]), {
    rankerArtifact: artifact, rankerModelSha: '0'.repeat(64),
  });
  assert.notEqual((bad.ops[0] as any)?.hunks?.[0]?.receipt?.source, 'ranker');
});

test('S8: exact and reanchored projections remain safe with optional rewrite fields', () => {
  const hunk = {
    changes: [{ type: 'del' as const, text: 'same' }, { type: 'add' as const, text: 'changed' }],
    header: null,
    startOld: null,
    startNew: null,
  };
  const exact = anchorOps([{ kind: 'update', path: 'x.js', hunks: [hunk] }], new Map([['x.js', ['same\n']]]));
  assert.equal((exact.ops[0] as any)?.hunks?.[0]?.receipt?.unique, true);
  assert.equal(hunkOld((exact.ops[0] as any).hunks[0]), 'same');
  assert.equal(hunkNew((exact.ops[0] as any).hunks[0]), 'changed');
  const re = anchorOps([{ kind: 'update', path: 'x.js', hunks: [hunk] }], new Map([['x.js', ['\tsame\n']]]));
  assert.equal((re.ops[0] as any)?.hunks?.[0]?.receipt?.unique, true);
  assert.match(String((re.ops[0] as any)?.hunks?.[0]?.receipt?.pad ?? 0), /^\d+$/);
});
