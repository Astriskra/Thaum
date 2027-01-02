// Regression coverage for the latest review remediation batch.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { diagnoseFailure } from '../src/diagnosis.js';
import { parseAny } from '../src/diff-parser.js';
import { countLinesByLanguage } from '../src/environment.js';
import { hmmForward, validateHmm, type HmmModel } from '../src/hmm.js';
import { buildCertificates, verifyCertificate } from '../src/certificate.js';
import { mergeRequestConfig } from '../src/config.js';
import { classifyDaemon } from '../src/daemon.js';
import { explainDrift } from '../src/drift.js';
import { findExplicitAny } from '../src/any-policy.js';
import { globContains } from '../src/automata.js';

test('diagnosis marginalizes omitted tool availability instead of asserting true', () => {
  const omitted = diagnoseFailure({ reason: 'stale', guidance: 'File has been modified since read', tried: false });
  const explicit = diagnoseFailure({ reason: 'stale', guidance: 'File has been modified since read', tried: false, canAsk: true, canRead: true });
  assert.equal(omitted.ok, true);
  assert.equal(explicit.ok, true);
  assert.ok(omitted.topCause);
  assert.notDeepEqual(omitted.causePosterior, explicit.causePosterior);
});

test('diff parser accepts a header pair after a complete hunk and rejects prose as a pathless patch', () => {
  const multi = parseAny([
    '--- a/x.ts', '+++ b/x.ts', '@@ -1 +1 @@', '-old', '+new',
    '--- a/y.ts', '+++ b/y.ts',
    '@@ -1 +1 @@', '-foo', '+bar',
  ].join('\n'));
  assert.deepEqual(multi.ops.map((o) => o.path), ['x.ts', 'y.ts']);
  const prose = parseAny('Here is the plan:\n- item one\n- item two\n');
  assert.equal(prose.ops.length, 0);
  const weird = parseAny('--- a/x\n+++ b/x\n@@ bad @@\n', {});
  assert.equal(weird.format !== undefined, true);
});

test('environment line stats count multi-line block comments as comments', () => {
  const root = mkdtempSync(join(tmpdir(), 'thaum-stats-block-'));
  try {
    mkdirSync(join(root, 'src'), { recursive: true });
    writeFileSync(join(root, 'src', 'a.c'), '/*\n * comment\n */\nint x = 1;\n');
    const stats = countLinesByLanguage(join(root, 'src'));
    assert.equal(stats.files, 1);
    assert.equal(stats.comments, 3);
    assert.equal(stats.code, 1);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('HMM compilation notices in-place model mutation', () => {
  const model: HmmModel = {
    name: 'mutable',
    states: ['A', 'B'],
    observations: ['x'],
    initial: { A: '3/4', B: '1/4' },
    transition: { A: { A: '4/5', B: '1/5' }, B: { A: '1/2', B: '1/2' } },
    emission: { A: { x: '1' }, B: { x: '1' } },
  };
  assert.equal(validateHmm(model).ok, true);
  const first = hmmForward(model, ['x']);
  assert.equal(first.ok, true);
  model.initial.A = '1/4';
  model.initial.B = '3/4';
  assert.equal(validateHmm(model).ok, true);
  const second = hmmForward(model, ['x']);
  assert.equal(second.ok, true);
  assert.notDeepEqual(first.distribution, second.distribution);
});

test('certificate records unknown anchor states and hashes anchor projections', () => {
  const truncated: any = {
    kind: 'update', path: 'x.ts',
    hunks: [{ header: null, startOld: null, startNew: null, receipt: { tier: 'truncated', unique: false }, changes: [{ type: 'add', text: 'x' }] }],
  };
  const cert = buildCertificates([truncated])[0]!;
  assert.equal(cert.hunks[0]!.anchor?.state.kind, 'unknown');
  assert.equal(verifyCertificate(cert).ok, true);
  const found: any = {
    kind: 'update', path: 'x.ts',
    hunks: [{ header: null, startOld: null, startNew: null, receipt: { tier: 'exact', unique: true, pad: 0, drift: 0 }, changes: [{ type: 'del', text: 'a' }, { type: 'add', text: 'b' }] }],
  };
  const foundCert = buildCertificates([found])[0]!;
  const tampered = JSON.parse(JSON.stringify(foundCert));
  tampered.hunks[0].anchor.pad = 7;
  assert.equal(verifyCertificate(tampered).ok, false);
});

test('request capability headers are ignored without auth or server opt-in', () => {
  const base: any = { root: '/tmp/project' };
  const denied = mergeRequestConfig(base, {
    'x-symbolic-test': 'true',
    'x-symbolic-test-command': 'rm -rf /',
    'x-symbolic-allow-paths': '/etc',
    'x-symbolic-allow-generated': 'true',
    'x-symbolic-root': '/tmp/other',
  });
  assert.equal(denied.testAfterEdit, undefined);
  assert.equal(denied.testCommand, undefined);
  assert.equal(denied.allowPaths, undefined);
  assert.equal(denied.allowGenerated, undefined);
  assert.equal(denied.root, base.root);
  const authed = mergeRequestConfig(base, { 'x-symbolic-test-command': 'npm test' }, { authenticated: true });
  assert.equal(authed.testCommand, undefined);
  const opted = mergeRequestConfig({ ...base, allowRequestTestCommand: true }, { 'x-symbolic-test-command': 'npm test' }, { authenticated: true });
  assert.equal(opted.testCommand, 'npm test');
});

test('daemon classifier treats unproven live state as foreign and malformed state as corrupt', () => {
  const root = mkdtempSync(join(tmpdir(), 'thaum-daemon-class-'));
  try {
    const stateFile = join(root, 'serve.json');
    writeFileSync(stateFile, '{broken');
    assert.equal(classifyDaemon({ stateFile }).kind, 'corrupt');
    writeFileSync(stateFile, JSON.stringify({ pid: process.pid, host: '127.0.0.1', port: 1 }));
    assert.equal(classifyDaemon({ stateFile }).kind, 'foreign');
    rmSync(stateFile, { force: true });
    assert.equal(classifyDaemon({ stateFile }).kind, 'absent');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('drift explanation keeps its deterministic script after prefix trimming', () => {
  const report = explainDrift('const a = 1;\nconst b = 2;', 'const a = 1;\nconst b = 3;');
  assert.ok(report.ratio > 0 && report.ratio < 1);
  assert.match(report.summary, /2|3/);
});

test('explicit-any policy ignores comments but still finds code casts', () => {
  const root = mkdtempSync(join(tmpdir(), 'thaum-any-comment-'));
  try {
    mkdirSync(join(root, 'src'), { recursive: true });
    writeFileSync(join(root, 'src', 'a.ts'), '// value as any in a comment\n/* : any */\nexport const x = 1;\n');
    assert.equal(findExplicitAny(root).length, 0);
    writeFileSync(join(root, 'src', 'a.ts'), 'export const x = 1 as any;\n');
    assert.equal(findExplicitAny(root).length, 1);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('automata containment stays sound when literals exhaust the printable alphabet', () => {
  const all = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_';
  assert.equal(globContains(`${all}*`, `${all}?`), true);
  assert.equal(globContains(`${all}?`, `${all}*`), false);
});
