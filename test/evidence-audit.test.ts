// Regression coverage for the evidence-path audit: journal chains/ECC/head
// recovery/torn tails, bracket nesting, learning safety, MCP schema, drift,
// symbol scope, probe margins and certificate evidence fields.

import test from 'node:test';
import assert from 'node:assert/strict';
import {
  mkdtempSync, mkdirSync, writeFileSync, readFileSync, appendFileSync, unlinkSync, rmSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';

import { config } from '../src/config.js';
import {
  appendJournal, auditJournal, journalDir, journalEntries, readJournal,
} from '../src/journal.js';
import { repairJournalWithEcc, readJournalEcc, writeJournalEcc } from '../src/journal-ecc.js';
import { scanSyntax, PROFILES } from '../src/lang-profile.js';
import { propose, accept, readConfig } from '../src/learn.js';
import { foldLearning } from '../src/learn-store.js';
import { TOOLS } from '../src/mcp.js';
import { explainDrift } from '../src/drift.js';
import { referencesInSymbol, scopedReplaceResult } from '../src/symbol-scope.js';
import { autoBind, rankProbeCandidates, scoreProbeCandidate } from '../src/probe-score.js';
import { buildCertificates, verifyCertificate } from '../src/certificate.js';
import { parseIntent } from '../src/intents.js';
import { resolveUnresolved } from '../src/resolve.js';
import type { Hunk, Op } from '../src/types.js';

const tempDir = (prefix: string): string => mkdtempSync(join(tmpdir(), prefix));

test('bracket nesting: mismatched closes are reported instead of netting to zero', () => {
  assert.equal(scanSyntax('}{', PROFILES.js).ok, false);
  const mismatched = scanSyntax('([)]', PROFILES.js);
  assert.equal(mismatched.ok, false);
  assert.ok((mismatched.mismatched?.length ?? 0) >= 1);
  assert.equal(scanSyntax('const s = \"}){\";', PROFILES.js).ok, true);
  assert.equal(scanSyntax('/* } */ const x = { a: 1 };', PROFILES.js).ok, true);
  assert.equal(scanSyntax('}', PROFILES.js).ok, false);
});

test('journal ECC: rotated chain audits cleanly, repairs a sealed segment and prunes stale metadata', () => {
  const root = tempDir('thaum-ecc-rot-');
  const prevRows = config.journalSegmentRows;
  config.journalSegmentRows = 2;
  try {
    for (let i = 0; i < 2; i += 1) appendJournal(root, { txn: 't', i });
    const eccNoActive = readJournalEcc(root);
    assert.ok(eccNoActive);
    assert.equal(Object.keys(eccNoActive!.files).includes('journal.jsonl'), false, 'rotated-away active metadata is pruned');
    for (let i = 2; i < 5; i += 1) appendJournal(root, { txn: 't', i });

    const unsignedRepair = repairJournalWithEcc(root);
    assert.equal(unsignedRepair.before.ok, true, 'global chain audit spans sealed segments');
    assert.equal(unsignedRepair.ok, true, unsignedRepair.errors.join('; '));
    assert.equal(unsignedRepair.errors.length, 0);

    const seg = join(root, '.thaum', 'segments', '0001.jsonl');
    const original = readFileSync(seg, 'utf8');
    const lines = original.split('\n');
    lines[0] = `${lines[0]!.slice(0, 25)}CORRUPT`;
    writeFileSync(seg, lines.join('\n'));
    const repaired = repairJournalWithEcc(root);
    assert.equal(repaired.ok, true, repaired.errors.join('; '));
    assert.equal(readFileSync(seg, 'utf8'), original);
    assert.equal(auditJournal(root).ok, true);

    // Malformed/truncated parity metadata must fail closed, not throw.
    const eccPath = join(root, '.thaum', 'journal-ecc.json');
    const ecc = JSON.parse(readFileSync(eccPath, 'utf8'));
    const firstKey = Object.keys(ecc.files).find((k) => k.includes('segments'))!;
    ecc.files[firstKey].stripes[0].parity[0] = ecc.files[firstKey].stripes[0].parity[0].slice(0, -3);
    writeFileSync(eccPath, `${JSON.stringify(ecc)}\n`);
    writeFileSync(seg, lines.join('\n'));
    const badParity = repairJournalWithEcc(root);
    assert.equal(badParity.ok, false);
    assert.ok(badParity.errors.some((e) => /malformed parity/.test(e)), badParity.errors.join('; '));
    assert.equal(auditJournal(root).ok, false);
    // Restore valid metadata so later assertions in this temp root are clean.
    writeJournalEcc(root);
  } finally {
    config.journalSegmentRows = prevRows;
    rmSync(root, { recursive: true, force: true });
  }
});

test('journal head recovery and torn-tail repair keep the chain appendable', () => {
  const root = tempDir('thaum-journal-recover-');
  try {
    const h1 = appendJournal(root, { txn: 't', i: 0 });
    assert.match(h1, /^[a-f0-9]{64}$/);
    const h2 = appendJournal(root, { txn: 't', i: 1 });
    const head = join(journalDir(root), 'head.json');

    unlinkSync(head);
    const h3 = appendJournal(root, { txn: 't', i: 2 });
    assert.notEqual(h3, h2);
    assert.equal(auditJournal(root).ok, true);
    assert.equal(journalEntries(root).length, 3);
    assert.equal(String(journalEntries(root)[2]!.prev), h2);

    writeFileSync(head, 'not-json');
    const h4 = appendJournal(root, { txn: 't', i: 3 });
    assert.notEqual(h4, h3);
    assert.equal(auditJournal(root).ok, true);
    assert.equal(journalEntries(root).length, 4);

    const active = join(journalDir(root), 'journal.jsonl');
    appendFileSync(active, '{"txn":"torn');
    const h5 = appendJournal(root, { txn: 't', i: 4 });
    assert.notEqual(h5, h4);
    const read = readJournal(root);
    assert.equal(read.errors.length, 0);
    assert.equal(read.truncatedTail, false);
    assert.equal(read.entries.length, 5);
    assert.equal(auditJournal(root).ok, true);

    // Complete final row without a newline gets the newline, not concatenation.
    writeFileSync(active, readFileSync(active, 'utf8').replace(/\n$/, ''));
    appendJournal(root, { txn: 't', i: 5 });
    assert.equal(readJournal(root).errors.length, 0);
    assert.equal(journalEntries(root).length, 6);
    assert.equal(auditJournal(root).ok, true);

    // Missing head + genuinely corrupt row fails closed.
    const badRoot = tempDir('thaum-journal-failclosed-');
    try {
      appendJournal(badRoot, { txn: 't', i: 0 });
      appendJournal(badRoot, { txn: 't', i: 1 });
      const file = join(journalDir(badRoot), 'journal.jsonl');
      const rows = readFileSync(file, 'utf8').split('\n');
      rows[0] = '{"txn":"corrupt"';
      writeFileSync(file, rows.join('\n'));
      unlinkSync(join(journalDir(badRoot), 'head.json'));
      assert.throws(() => appendJournal(badRoot, { txn: 't', i: 2 }), /cannot be verified/);
      assert.equal(readJournal(badRoot).entries.length, 1, 'no row was appended on fail-closed');
    } finally {
      rmSync(badRoot, { recursive: true, force: true });
    }

    // An internal blank line is corruption, not a row boundary.
    const blankRoot = tempDir('thaum-journal-blank-');
    try {
      appendJournal(blankRoot, { txn: 't', i: 0 });
      const file = join(journalDir(blankRoot), 'journal.jsonl');
      appendFileSync(file, '\n');
      const blankRead = readJournal(blankRoot);
      assert.equal(blankRead.errors.length > 0, true);
      assert.match(blankRead.errors[0]!.reason, /blank line/);
      assert.equal(auditJournal(blankRoot).ok, false);
    } finally {
      rmSync(blankRoot, { recursive: true, force: true });
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('journal segments sort numerically after 9999', () => {
  const root = tempDir('thaum-journal-numeric-');
  try {
    const seg = join(journalDir(root), 'segments');
    mkdirSync(seg, { recursive: true });
    const sha = (s: string) => createHash('sha256').update(s).digest('hex');
    const row1Body = { txn: 'a', prev: '' };
    const h1 = sha('' + JSON.stringify(row1Body));
    const row2Body = { txn: 'b', prev: h1 };
    const h2 = sha(h1 + JSON.stringify(row2Body));
    writeFileSync(join(seg, '9999.jsonl'), `${JSON.stringify({ ...row1Body, hash: h1 })}\n`);
    writeFileSync(join(seg, '10000.jsonl'), `${JSON.stringify({ ...row2Body, hash: h2 })}\n`);
    const entries = journalEntries(root);
    assert.deepEqual(entries.map((r) => r.txn), ['a', 'b']);
    assert.equal(auditJournal(root).ok, true);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('learn safety: minEvidence clamps to 1, pids are stable and accepted, invalid TTL fails closed', () => {
  const root = tempDir('thaum-learn-safe-');
  try {
    assert.deepEqual(propose(root, { minEvidence: 0 }), []);
    const opts = {
      rewriteCandidates: [{ name: 'strip-foo', match: '^foo:', replace: '', samples: ['foo: bar'] }],
      minEvidence: 0,
    };
    const proposals = propose(root, opts);
    assert.equal(proposals.length > 0, true, 'explicit rewrite candidate still proves with clamped min');
    const p = proposals[0]!;
    assert.match(p.pid, /^[a-f0-9]{64}$/);
    const again = propose(root, opts).find((x) => x.kind === p.kind && x.key === p.key);
    assert.equal(again?.pid, p.pid, 'pid is stable across proposal runs');
    const signed = accept(root, p.pid, opts);
    assert.equal(signed.pid, p.pid);
    assert.ok(Array.isArray(readConfig(root).rules));
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
  const folded = foldLearning([{
    seq: 0, at: 'not-a-date', collection: 'test', id: 'x', value: 1, ttlMs: 10, prev: '', hash: 'h',
  }], Date.now());
  assert.equal(folded[0]!.status, 'expired');
});

test('MCP apply_diff schema exposes expectHashes, actor and request', () => {
  const tool = TOOLS.find((t) => t.name === 'apply_diff')!;
  const props = (tool.inputSchema as { properties: Record<string, unknown> }).properties;
  assert.ok(props.expectHashes);
  assert.ok(props.actor);
  assert.ok(props.request);
});

test('drift explanation reports token changes and identical text cleanly', () => {
  const report = explainDrift('const timeout = 60;', 'const deadline = 60;', 'x.ts');
  assert.match(report.summary, /timeout/);
  assert.match(report.summary, /deadline/);
  assert.ok(report.ratio > 0 && report.ratio < 1);
  const same = explainDrift('const timeout = 60;', 'const timeout = 60;', 'x.ts');
  assert.equal(same.ratio, 1);
  assert.equal(same.summary, 'no token drift');
});

test('symbol-scope finds only declaration-local references and asks when multiple', () => {
  const path = 'src/sample.ts';
  const text = [
    'export function parseIntent(input: string) {',
    '  const value = input;',
    '  const seen = value;',
    '  return value + seen;',
    '}',
    'export function other(input: string) {',
    '  const value = input;',
    '  return value;',
    '}',
  ].join('\n');
  const one = referencesInSymbol(path, text, 'value', 'parseIntent');
  assert.equal(one.matches.length, 2, 'references inside parseIntent only (other function excluded)');
  assert.ok(one.matches.every((m) => m.line >= 2 && m.line <= 4));
  const uniqueText = text.replace('  const seen = value;\n  return value + seen;\n', '  return value;\n');
  const single = scopedReplaceResult(path, uniqueText, 'value', 'answer', 'parseIntent');
  assert.equal(single.ok, true);
  assert.match(single.nextText || '', /return answer;/);
  const multi = scopedReplaceResult(path, text, 'value', 'answer', 'parseIntent');
  assert.equal(multi.ok, false);
  assert.match(multi.reason || '', /2 occurrences/);
  const none = scopedReplaceResult(path, uniqueText, 'missingName', 'answer', 'parseIntent');
  assert.equal(none.ok, false);
  assert.match(none.reason || '', /no occurrence.*parseIntent/);

  // Intent grammar: replace in function parses to a symbol scope and resolution asks.
  const root = tempDir('thaum-symbol-scope-');
  try {
    mkdirSync(join(root, 'src'), { recursive: true });
    writeFileSync(join(root, 'src', 'sample.ts'), text);
    const parsed = parseIntent('replace "value" with "answer" in function parseIntent', { root });
    assert.equal(parsed.intent, 'replace-text');
    const op = parsed.ops[0];
    assert.equal(op?.kind, 'update');
    assert.deepEqual((op as { scope?: unknown }).scope, { symbol: { kind: 'function', name: 'parseIntent' } });
    const resolved = resolveUnresolved(parsed.ops, { opts: { root } });
    assert.equal(resolved.questions.length, 1);
    assert.match(resolved.questions[0]!.question, /parseIntent/);
    assert.ok(resolved.questions[0]!.options.length >= 2);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('probe scoring auto-binds only with an exact top and explicit margin', () => {
  const scored = [
    scoreProbeCandidate({ path: 'b.ts', tier: 'loose', matched: 10, total: 10 }),
    scoreProbeCandidate({ path: 'a.ts', tier: 'exact', matched: 10, total: 10 }),
  ];
  const ranked = rankProbeCandidates(scored);
  assert.equal(ranked[0]!.path, 'a.ts');
  assert.equal(autoBind(scored)?.path, 'a.ts', '1.0 vs 0.98 gives margin 0.02');
  const tie = [
    scoreProbeCandidate({ path: 'a.ts', tier: 'exact', matched: 1, total: 1 }),
    scoreProbeCandidate({ path: 'b.ts', tier: 'exact', matched: 1, total: 1 }),
  ];
  assert.equal(autoBind(tie), null);
});

test('certificate pins drift, probe and scope evidence into its hash', () => {
  const hunk: Hunk = {
    changes: [{ type: 'del', text: 'old' }, { type: 'add', text: 'new' }],
    header: null, startOld: null, startNew: null,
    receipt: {
      tier: 'stale', unique: false,
      driftReport: { ratio: 0.5, summary: '"old" -> "new"' },
      probeScore: { score: 1, tier: 'exact', margin: 0.05 },
      symbolScope: { symbol: 'parseIntent', kind: 'function', startLine: 1, endLine: 5 },
    },
  };
  const op: Op = { kind: 'update', path: 'x.ts', hunks: [hunk] };
  const cert = buildCertificates([op])[0]!;
  assert.deepEqual(cert.hunks[0]!.drift, { ratio: 0.5, summary: '"old" -> "new"' });
  assert.equal(cert.hunks[0]!.probe?.score, 1);
  assert.equal(cert.hunks[0]!.scope?.symbol, 'parseIntent');
  assert.equal(verifyCertificate(cert).ok, true);
  const tampered = JSON.parse(JSON.stringify(cert));
  tampered.hunks[0].drift.summary = 'forged';
  assert.equal(verifyCertificate(tampered).ok, false);
});
