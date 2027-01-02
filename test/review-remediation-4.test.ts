import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, readFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { applyOpsToDisk, replayJournal } from '../src/apply.js';
import { auditJournal, journalPathIndexMap, readJournal, OPS_INLINE_LIMIT } from '../src/journal.js';
import { hmmSmooth, hmmForward, type HmmModel } from '../src/hmm.js';
import { canonicalJson } from '../src/canonical.js';
import { clopperPearsonInterval } from '../src/clopper.js';

test('R1: mixed-EOL update is preserved through journal replay and per-path index', () => {
  const root = mkdtempSync(join(tmpdir(), 'thaum-r1-'));
  try {
    const file = join(root, 'a.txt');
    writeFileSync(file, 'one\r\ntwo\nthree\r\n');
    const out = applyOpsToDisk([{
      kind: 'update', path: 'a.txt',
      hunks: [{ changes: [{ type: 'del', text: 'two' }, { type: 'add', text: 'TWO' }], header: null, startOld: null, startNew: null }],
    }], { root });
    assert.equal(out.applied, 1);
    assert.equal(readFileSync(file, 'utf8'), 'one\r\nTWO\nthree\r\n');
    const report = replayJournal(root);
    assert.equal(report.chain, true);
    assert.equal(report.ok, true, report.rows.map((r) => r.note).filter(Boolean).join('; '));
    const index = journalPathIndexMap(root);
    assert.ok(index && index.get('a.txt')?.op === 'write');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('R2: large journal ops are content-addressed and verify on audit/replay', () => {
  const root = mkdtempSync(join(tmpdir(), 'thaum-r2-'));
  try {
    const content = `header\n${'x'.repeat(OPS_INLINE_LIMIT + 64)}\n`;
    const out = applyOpsToDisk([{ kind: 'add', path: 'big.txt', content }], { root });
    assert.equal(out.applied, 1);
    const row = readJournal(root).entries[0]!;
    assert.equal(typeof row.opsBlob, 'string');
    assert.equal(row.ops, undefined);
    assert.equal(auditJournal(root).ok, true);
    assert.equal(replayJournal(root).ok, true);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('R3: HMM smoothing refuses unbounded sequences and still reuses forward state', () => {
  const model: HmmModel = {
    states: ['A', 'B'], observations: ['x', 'y'],
    initial: { A: '1/2', B: '1/2' },
    transition: { A: { A: '1/2', B: '1/2' }, B: { A: '1/4', B: '3/4' } },
    emission: { A: { x: '3/4', y: '1/4' }, B: { x: '1/4', y: '3/4' } },
  };
  assert.equal(hmmSmooth(model, Array(10_001).fill('x')).ok, false);
  const smooth = hmmSmooth(model, ['x', 'y']);
  const forward = hmmForward(model, ['x', 'y']);
  assert.equal(smooth.ok, true);
  assert.equal(forward.ok, true);
  assert.equal(
    `${smooth.sequenceProbability!.num}/${smooth.sequenceProbability!.den}`,
    `${forward.sequenceProbability!.num}/${forward.sequenceProbability!.den}`,
  );
});

test('R4: canonical JSON tags Map/Set/Date deterministically and CP stays an exact enclosure', () => {
  assert.equal(canonicalJson(new Date('2027-01-02T00:00:00.000Z')), JSON.stringify('\u0000date:2027-01-02T00:00:00.000Z'));
  assert.equal(canonicalJson(new Set([2, 1])), canonicalJson(new Set([1, 2])));
  assert.equal(canonicalJson(new Map([['b', 1], ['a', 2]])), canonicalJson(new Map([['a', 2], ['b', 1]])));
  const cp = clopperPearsonInterval(5, 10);
  assert.equal(cp.exact, true);
  assert.ok(cp.low > 0 && cp.high < 1 && cp.low <= cp.high);
});
