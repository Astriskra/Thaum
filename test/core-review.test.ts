// Regressions for the core review issue list. Each test reproduces a reported
// counterexample before asserting the soundness/robustness property.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, symlinkSync, writeFileSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

import { commutes, compose } from '../src/calculus.js';
import { analyzeApiImpact } from '../src/api-impact.js';
import { alignmentPosterior, alignmentHeader } from '../src/alignment.js';
import { rankedRepairStrategies, recordCase, resolveCase, resolveNegativeCase } from '../src/cases.js';
import { canonicalForHash, verifyOps, anchorOps, applyOpsToText } from '../src/anchors.js';
import { parseAny } from '../src/diff-parser.js';
import { buildCertificates, certificateHash, verifyCertificate } from '../src/certificate.js';
import { applyOpsToDisk, recoverLast } from '../src/apply.js';
import { decide } from '../src/respond.js';
import type { CalculusState } from '../src/calculus.js';
import type { Op } from '../src/types.js';

const tempRoot = () => mkdtempSync(join(tmpdir(), 'thaum-core-review-'));

const update = (path: string, oldText: string, newText: string, startOld: number | null = null): Op => ({
  kind: 'update',
  path,
  hunks: [{
    header: null,
    startOld,
    startNew: startOld,
    changes: [{ type: 'del', text: oldText }, { type: 'add', text: newText }],
  }],
});

test('P0-1: commutes never proves overlapping old-text byte intervals disjoint', () => {
  const state: CalculusState = { files: { 'a.txt': 'a\nb\nc\n' } };
  // Starts differ (0 vs 2) but intervals [0,3) and [2,5) overlap: applying the
  // first would destroy the second's anchor.
  const overlap = commutes(
    update('a.txt', 'a\nb', 'X'),
    update('a.txt', 'b\nc', 'Y'),
    state,
  );
  assert.notEqual(overlap.status, 'proven');
  assert.equal(overlap.status, 'unknown');
  const disjoint = commutes(
    update('a.txt', 'a', 'A'),
    update('a.txt', 'c', 'C'),
    state,
  );
  assert.equal(disjoint.status, 'proven');
});

test('P0-2: insertion hunks keep call sites in the same file and shift their lines', () => {
  const root = tempRoot();
  const files: Record<string, string> = {
    'src/util.ts': 'export function greet(name: string): string {\n  return "hi " + name;\n}\n',
    'src/app.ts': [
      'import { greet } from "./util";',
      '',
      'export function main() {',
      '  const a = 1;',
      '  return greet("x");',
      '}',
      '',
    ].join('\n'),
  };
  for (const [rel, content] of Object.entries(files)) {
    const full = join(root, rel);
    mkdirSync(dirname(full), { recursive: true });
    writeFileSync(full, content);
  }
  const sigChange = update(
    'src/util.ts',
    'export function greet(name: string): string {',
    'export function greet(name: string, excited: boolean): string {',
    1,
  );
  const insertion: Op = {
    kind: 'update',
    path: 'src/app.ts',
    hunks: [{
      header: null,
      startOld: null,
      startNew: null,
      atEof: true,
      changes: [{ type: 'add', text: '// appended line 1' }, { type: 'add', text: '// appended line 2' }],
    }],
  };
  const report = analyzeApiImpact([sigChange, insertion], { root });
  const change = report.changes.find((c) => c.file === 'src/util.ts');
  assert.ok(change, 'the signature change is reported');
  const site = change!.callSites.find((s) => s.file === 'src/app.ts');
  assert.ok(site, 'the call site in the insertion-only file must not be filtered out');
  assert.equal(site!.line, 5, 'an EOF append does not change the call site line');
  assert.match(site!.rankReason ?? '', /transitive callers|direct callers/);

  // A context-bearing insertion before the call site shifts its line number.
  const insertionWithContext: Op = {
    kind: 'update',
    path: 'src/app.ts',
    hunks: [{
      header: null,
      startOld: 1,
      startNew: 1,
      changes: [
        { type: 'ctx', text: 'import { greet } from "./util";' },
        { type: 'add', text: '// inserted line 1' },
        { type: 'ctx', text: '' },
      ],
    }],
  };
  const shiftReport = analyzeApiImpact([sigChange, insertionWithContext], { root });
  const shiftSite = shiftReport.changes.find((c) => c.file === 'src/util.ts')!.callSites.find((s) => s.file === 'src/app.ts');
  assert.ok(shiftSite);
  assert.equal(shiftSite!.line, 6, 'one inserted line before the call site shifts it by one');
});

test('P0-3: alignment seeds large-file candidates from real locations and reports support', () => {
  const lines = Array.from({ length: 1200 }, (_, i) => `line ${i}`);
  lines[900] = 'const target = 42;';
  const result = alignmentPosterior(lines.join('\n'), 'const target = 42;');
  assert.equal(result.best?.start, 900);
  assert.equal(result.unique, true);
  assert.equal(result.support.seeded, true);
  assert.equal(result.support.truncated, false);
  assert.ok(result.support.starts < 20, 'seeded support is a small local neighbourhood');
  assert.ok(result.probability > 0.9);
  assert.match(alignmentHeader(result), /s=\d+/);

  const unrelated = alignmentPosterior(lines.join('\n'), 'nothing matches this old text at all');
  assert.equal(unrelated.support.seeded, false);
  assert.equal(unrelated.support.truncated, true);
  assert.equal(unrelated.unique, false, 'a truncated support can never claim a unique anchor');
});

test('P0-4: case resolvers are total, negative cases match base signatures and verify digests', () => {
  const root = tempRoot();
  mkdirSync(join(root, 'src'), { recursive: true });
  writeFileSync(join(root, 'src', 'a.ts'), 'const a = 1;\n');
  const recorded = recordCase(root, {
    kind: 'edit', reason: 'not_found', path: 'src/a.ts', evidence: ['e1'],
  });
  assert.equal(recorded.value.scope, 'path');
  const escaped = resolveCase(root, { kind: 'edit', reason: 'not_found', path: '../outside.ts' });
  assert.equal(escaped.status, 'missing');
  assert.match(String(escaped.why), /outside the repository root/);
  const escapedNeg = resolveNegativeCase(root, { kind: 'edit', reason: 'not_found', path: '../outside.ts' });
  assert.equal(escapedNeg.status, 'missing');
  assert.match(String(escapedNeg.why), /outside the repository root/);

  recordCase(root, {
    kind: 'edit', reason: 'not_found', path: 'src/a.ts',
    negative: true, steps: ['fuzzy-reanchor'],
  });
  const neg = resolveNegativeCase(root, {
    kind: 'edit', reason: 'not_found', path: 'src/a.ts', context: { lang: 'ts' },
  });
  assert.equal(neg.status, 'active', 'base negative case matches a contextual failure signature');
  writeFileSync(join(root, 'src', 'a.ts'), 'const a = 2;\n');
  const staleNeg = resolveNegativeCase(root, {
    kind: 'edit', reason: 'not_found', path: 'src/a.ts', context: { lang: 'ts' },
  });
  assert.equal(staleNeg.status, 'stale', 'path-bound negative case re-proves its digest');
});

test('P0-5: BOM is ignored by canonical content hashing so add/write verification succeeds', () => {
  assert.equal(canonicalForHash('\uFEFFconst a = 1;\n'), canonicalForHash('const a = 1;\n'));
  assert.equal(canonicalForHash('\uFEFFa\r\nb\r\n'), canonicalForHash('a\nb'));
  const op: Op = { kind: 'write', path: 'a.ts', content: 'const a = 1;\n' };
  const verified = verifyOps([op], new Map([['a.ts', '\uFEFFconst a = 1;\n']]));
  assert.deepEqual(verified.problems, []);
  assert.deepEqual(verified.confirmed, ['a.ts']);
  assert.deepEqual(verified.applied, ['a.ts']);
});

test('P1-1: equivalent modeChange spellings share the same idempotency hash', (t) => {
  if (process.platform === 'win32') { t.skip('file mode bits differ on Windows'); return; }
  const root = tempRoot();
  writeFileSync(join(root, 'run.sh'), 'echo hi\n');
  const first = applyOpsToDisk([{
    kind: 'update', path: 'run.sh', hunks: [], modeChange: { old: '100644', new: '0755' },
  }], { root });
  assert.deepEqual(first.errors, []);
  const retry = applyOpsToDisk([{
    kind: 'update', path: 'run.sh', hunks: [], modeChange: { old: '644', new: '755' },
  }], { root });
  assert.equal(retry.idempotent, true, JSON.stringify(retry.errors));
  assert.equal(retry.applied, 0);
});

test('P1-3: an unreadable path referenced by multiple ops is reported once', () => {
  const root = tempRoot();
  mkdirSync(join(root, 'dir'));
  const op: Op = {
    kind: 'update', path: 'dir',
    hunks: [{ header: null, startOld: null, startNew: null, changes: [{ type: 'add', text: 'x' }] }],
  };
  const result = applyOpsToDisk([op, op], { root });
  const dirErrors = result.errors.filter((e) => /cannot read dir.*directory/.test(e));
  assert.equal(dirErrors.length, 1, JSON.stringify(result.errors));
});

test('P1-5: write-over-write composition keeps the first write mode when the second omits it', () => {
  const first: Op = { kind: 'write', path: 'a.sh', content: 'one\n', mode: '0755' };
  const second: Op = { kind: 'write', path: 'a.sh', content: 'two\n' };
  const result = compose(first, second);
  assert.equal(result.status, 'reduced');
  assert.equal(result.ops.length, 1);
  assert.equal((result.ops[0] as any).mode, '0755');
  assert.equal((result.ops[0] as any).content, 'two\n');
});

test('P1-7: creating then updating a new file does not analyze it as a pre-existing API', () => {
  const root = tempRoot();
  const add: Op = { kind: 'add', path: 'src/new.ts', content: 'export function f() {\n  return 1;\n}\n' };
  const edit: Op = update('src/new.ts', 'return 1;', 'return 2;', 2);
  const report = analyzeApiImpact([add, edit], { root });
  assert.deepEqual(report.changes, [], 'a brand-new file has no pre-existing API to remove or change');
  assert.equal(report.indexReady, false);
});

test('P1-8/E1/E2: strategy verdicts are attributed by strategy and tier-weighted', () => {
  const root = tempRoot();
  mkdirSync(join(root, '.thaum'), { recursive: true });
  const rows = [
    ...Array.from({ length: 3 }, (_, i) => ({
      name: 'tool_verdict', tags: { verdict: 'ok', kind: 'edit', reason: 'not_found', strategy: 'ask', tier: 'exact', seq: i },
    })),
    ...Array.from({ length: 3 }, (_, i) => ({
      name: 'tool_verdict', tags: { verdict: 'failed', kind: 'edit', reason: 'not_found', strategy: 'reread', tier: 'fuzzy', seq: 10 + i },
    })),
  ];
  writeFileSync(join(root, '.thaum', 'metrics.jsonl'), rows.map((r) => JSON.stringify(r)).join('\n'));
  const ranked = rankedRepairStrategies(root, { kind: 'edit', reason: 'not_found' });
  const ask = ranked.find((r) => r.action === 'ask')!;
  const reread = ranked.find((r) => r.action === 'reread')!;
  assert.equal(ranked[0]!.action, 'ask');
  assert.equal(ask.successes, 3);
  assert.equal(ask.failures, 0);
  assert.deepEqual(ask.steps, [], 'non-base strategy has no fabricated step list');
  assert.equal(ask.p, '19/20', '3 exact successes weight 6 each: (18+1)/(18+2)');
  assert.equal(reread.failures, 3);
  assert.equal(reread.p, '1/11', '3 fuzzy failures weight 3 each: 1/(9+2)');
  assert.ok(reread.probability < ask.probability);
});

test('P1-10/E6: certificate semantic invariants fail even when the hash is recomputed', () => {
  const file = ['const a = 1;', 'const b = 2;'].join('\n');
  const { ops } = parseAny('--- a/src/a.ts\n+++ b/src/a.ts\n@@ -1,2 +1,2 @@\n const a = 1;\n-const b = 2;\n+const b = 3;\n');
  const anchored = anchorOps(ops, new Map([['src/a.ts', [file]]]));
  const cert = buildCertificates(anchored.ops)[0]!;
  const badRules = JSON.parse(JSON.stringify(cert));
  badRules.rules = ['delete'];
  badRules.sha256 = certificateHash(badRules);
  const check = verifyCertificate(badRules);
  assert.equal(check.ok, false);
  assert.match(String(check.reason), /rules do not match hunk rules/);

  const addCert = buildCertificates([{ kind: 'add', path: 'src/new.ts', content: 'x\n' }])[0]!;
  const badAdd = JSON.parse(JSON.stringify(addCert));
  badAdd.rules = ['delete'];
  badAdd.sha256 = certificateHash(badAdd);
  const addCheck = verifyCertificate(badAdd);
  assert.equal(addCheck.ok, false);
  assert.match(String(addCheck.reason), /insert rule and content hash/);
});

test('E3: exact unique receipts prove disjoint byte ranges without a snapshot and reject overlaps', () => {
  const file = 'one\ntwo\nthree\nfour\nfive\n';
  const op = (oldText: string, newText: string): Op => ({
    kind: 'update', path: 'a.txt',
    hunks: [{ header: null, startOld: null, startNew: null, changes: [
      { type: 'del', text: oldText }, { type: 'add', text: newText },
    ] }],
  });
  const anchor = (oldText: string, newText: string): Op => {
    const a = anchorOps([op(oldText, newText)], new Map([['a.txt', [file]]]));
    const receipt = a.ops[0]!.kind === 'update' ? a.ops[0]!.hunks[0]!.receipt : undefined;
    assert.equal(typeof receipt?.offset, 'number', `offset recorded for ${oldText}`);
    assert.equal(typeof receipt?.length, 'number', `length recorded for ${oldText}`);
    return a.ops[0]!;
  };
  const first = anchor('one', 'ONE');
  const fifth = anchor('five', 'FIVE');
  const disjoint = commutes(first, fifth);
  assert.equal(disjoint.status, 'proven');
  assert.ok(disjoint.evidence?.some((e) => e.kind === 'disjoint-ranges-receipt'));

  const overlapA = anchor('one\ntwo', 'X');
  const overlapB = anchor('two\nthree', 'Y');
  const overlap = commutes(overlapA, overlapB);
  assert.equal(overlap.status, 'unknown');
});

test('E4: line-count-stable exact replacements commute from line spans without receipts offsets', () => {
  const file = 'one\ntwo\nthree\nfour\n';
  const make = (oldText: string, newText: string, startOld: number): Op => ({
    kind: 'update', path: 'b.txt',
    hunks: [{
      header: null, startOld, startNew: startOld,
      changes: [{ type: 'del', text: oldText }, { type: 'add', text: newText }],
      receipt: { tier: 'exact', unique: true },
    }],
  });
  const a = make('one', 'ONE', 1);
  const b = make('three', 'THREE', 3);
  const stable = commutes(a, b, { files: { 'b.txt': file } });
  assert.equal(stable.status, 'proven');
  // With content supplied the receipt-less path still proves via snapshot; the
  // stable evidence path is reached when content is unavailable.
  const noState = commutes(a, b);
  assert.equal(noState.status, 'proven');
  assert.ok(noState.evidence?.some((e) => e.kind === 'disjoint-line-spans-stable'));

  const changing = make('one\ntwo', 'X', 1);
  const fourth = make('four', 'FOUR', 4);
  const lineChanging = commutes(changing, fourth);
  assert.equal(lineChanging.status, 'unknown', 'a line-count change cannot use the stable-span proof');
});

test('E5: multi-hunk A->B->C chains reduce pairwise and preserve the order', () => {
  const file = 'one\ntwo\nthree\nfour\n';
  const a: Op = {
    kind: 'update', path: 'm.txt',
    hunks: [
      { header: null, startOld: 1, startNew: 1, changes: [{ type: 'del', text: 'one' }, { type: 'add', text: 'ONE' }] },
      { header: null, startOld: 3, startNew: 3, changes: [{ type: 'del', text: 'three' }, { type: 'add', text: 'THREE' }] },
    ],
  };
  const b: Op = {
    kind: 'update', path: 'm.txt',
    hunks: [
      { header: null, startOld: 1, startNew: 1, changes: [{ type: 'del', text: 'ONE' }, { type: 'add', text: 'UNO' }] },
      { header: null, startOld: 3, startNew: 3, changes: [{ type: 'del', text: 'THREE' }, { type: 'add', text: 'TRES' }] },
    ],
  };
  const result = compose(a, b, { files: { 'm.txt': file } });
  assert.equal(result.status, 'reduced');
  assert.equal(result.ops.length, 1);
  const reduced = result.ops[0] as Op;
  assert.equal(reduced.kind, 'update');
  if (reduced.kind !== 'update') return;
  assert.equal(reduced.hunks.length, 2);
  const direct = applyOpsToText(file, [a, b]);
  const collapsed = applyOpsToText(file, [reduced]);
  assert.equal(direct.ok, true);
  assert.equal(collapsed.ok, true);
  assert.equal(collapsed.text, direct.text);
  assert.match(collapsed.text, /UNO\ntwo\nTRES\nfour/);
});

test('E7: a successful repair turn automatically records a path-bound case with evidence', () => {
  const root = tempRoot();
  mkdirSync(join(root, 'src'), { recursive: true });
  writeFileSync(join(root, 'src', 'app.js'), 'const a = 1;\nconst b = 2;\n');
  const fn = (name: string, props: string[], required: string[] = []): Record<string, any> => ({
    type: 'function',
    function: { name, parameters: { type: 'object', properties: Object.fromEntries(props.map((p) => [p, {}])), required } },
  });
  const tools = [
    fn('edit', ['path', 'oldString', 'newString'], ['path', 'oldString', 'newString']),
    fn('write', ['path', 'content'], ['path', 'content']),
    fn('read', ['path'], ['path']),
  ];
  const diff = [
    '--- a/src/app.js',
    '+++ b/src/app.js',
    '@@ -1,2 +1,2 @@',
    ' const a = 1;',
    '-const b = 2;',
    '+const b = 3;',
  ].join('\n');
  const req = (messages: any[]) => ({ model: 'symbolic-edit', messages, tools });
  const cfg = { prefer: 'auto', defaultPath: '', keepTrailingWs: false, root };
  const assistantCall = (call: { id: string; args: unknown }, name: string) => ({
    role: 'assistant', content: null,
    tool_calls: [{ id: call.id, type: 'function', function: { name, arguments: JSON.stringify(call.args) } }],
  });
  const turn1 = decide(req([{ role: 'user', content: diff }]), cfg);
  const edit = turn1.toolCalls[0]!;
  const messages2 = [
    { role: 'user', content: diff },
    assistantCall(edit, 'edit'),
    { role: 'tool', tool_call_id: edit.id, content: 'Error: oldString not found in file' },
  ];
  const turn2 = decide(req(messages2), cfg);
  const read = turn2.toolCalls[0]!;
  const messages3 = [
    ...messages2,
    assistantCall(read, 'read'),
    { role: 'tool', tool_call_id: read.id, content: '1: \tconst a = 1;\n2: \tconst b = 2;' },
  ];
  const turn3 = decide(req(messages3), cfg);
  const fix = turn3.toolCalls[0]!;
  const messages4 = [
    ...messages3,
    assistantCall(fix, 'edit'),
    { role: 'tool', tool_call_id: fix.id, content: 'File edited successfully.' },
  ];
  const turn4 = decide(req(messages4), cfg);
  assert.equal(turn4.mode, 'text');
  const resolved = resolveCase(root, {
    kind: 'edit', reason: 'not_found', path: 'src/app.js',
    context: { rule: 'replace', shape: 'anchored' },
  });
  assert.equal(resolved.status, 'active');
  assert.equal(resolved.case?.scope, 'path');
  assert.equal(resolved.case?.action, 'reread');
  assert.ok(resolved.case?.evidence?.some((e) => e.startsWith('verdict:')), JSON.stringify(resolved.case));
  assert.ok(resolved.case?.evidence?.some((e) => /^receipt:(exact|loose|unified|collapsed):unique/.test(e)), JSON.stringify(resolved.case));
});

test('P1-4: symlink rollback refuses to overwrite a target that moved since the transaction', { skip: process.platform === 'win32' }, () => {
  const root = tempRoot();
  const target = join(root, 'real.js');
  const link = join(root, 'link.js');
  writeFileSync(target, 'one\n');
  symlinkSync('real.js', link);
  const applied = applyOpsToDisk([{
    kind: 'update', path: 'link.js',
    hunks: [{ header: null, startOld: 1, startNew: 1, changes: [{ type: 'del', text: 'one' }, { type: 'add', text: 'two' }] }],
  }], { root });
  assert.deepEqual(applied.errors, []);
  writeFileSync(target, 'external\n');
  const refused = recoverLast(root);
  assert.ok(refused.errors.length > 0, JSON.stringify(refused));
  assert.equal(readFileSync(target, 'utf8'), 'external\n', 'newer target work must not be overwritten');
  const forced = recoverLast(root, { force: true });
  assert.deepEqual(forced.errors, []);
  assert.equal(readFileSync(target, 'utf8'), 'one\n');
});


