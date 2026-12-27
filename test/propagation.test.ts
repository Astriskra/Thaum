// M0: offline signature-change propagation classification and metrics.

import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  parseSignatureParams, parseCallArgs, classifyCallSite, analyzePropagationPair,
  runOfflinePropagationPair, runOfflinePropagation, mineCommits, offlineReportJson,
} from '../src/propagation.js';
import type { ApiChange, ApiCallSite } from '../src/api-impact.js';
import { isPass } from '../src/claim.js';

const GIT = spawnSync('git', ['--version'], { encoding: 'utf8' }).status === 0;

const changeOf = (overrides: Partial<ApiChange>): ApiChange => ({
  kind: 'signature-changed',
  file: 'src/lib.ts',
  symbol: 'fn',
  line: 1,
  column: 1,
  oldSignatureText: 'fn()',
  newSignatureText: 'fn()',
  details: [],
  addedParams: [],
  removedParams: [],
  changedParams: [],
  breaking: true,
  syncRecommended: true,
  callSites: [],
  ...overrides,
});

const hitOf = (overrides: Partial<ApiCallSite>): ApiCallSite => ({
  file: 'src/app.ts',
  line: 3,
  column: 10,
  caller: 'main',
  callText: '  return add(1, 2, 3, 4);',
  argsText: '1, 2, 3, 4',
  ...overrides,
});

test('parse signatures and call arguments deterministically', () => {
  const params = parseSignatureParams('add(a: number, b?: string, ...rest: number[])');
  assert.deepEqual(params.map((p) => p.name), ['a', 'b', 'rest']);
  assert.equal(params[0]!.type, 'number');
  assert.equal(params[1]!.optional, true);
  assert.equal(params[2]!.rest, true);
  assert.equal(params[0]!.index, 0);
  const args = parseCallArgs('1, g(2, 3), ...xs');
  assert.deepEqual(args.args, ['1', 'g(2, 3)', '...xs']);
  assert.equal(args.hasSpread, true);
  assert.equal(parseCallArgs('').args.length, 0);
});

test('forced classification derives exact trailing-argument removal with evidence claim', () => {
  const change = changeOf({
    symbol: 'add',
    oldSignatureText: 'add(a: number, b: number, c: number, d: number)',
    newSignatureText: 'add(a: number, b: number)',
    removedParams: ['c', 'd'],
    details: ['removed parameter `c`', 'removed parameter `d`'],
  });
  const site = classifyCallSite(change, hitOf({}));
  assert.equal(site.classification, 'forced');
  assert.equal(site.claim.status, 'derived');
  assert.equal(isPass(site.claim), true);
  assert.ok(site.claim.evidence.length > 0);
  assert.ok(site.claim.assumes.includes('symbol:add'));
  assert.ok(site.claim.about.includes('symbol:add'));
  assert.equal(site.candidate?.kind, 'replace-args');
  assert.equal(site.candidate?.newText, '  return add(1, 2);');
  assert.equal(site.oracleRequired, false);
  assert.equal(site.constraint, undefined);
});

test('added required parameter is requires-decision (no invented argument)', () => {
  const change = changeOf({
    symbol: 'greet',
    oldSignatureText: 'greet(name: string)',
    newSignatureText: 'greet(name: string, excited: boolean)',
    addedParams: [{ name: 'excited', required: true, type: 'boolean' }],
    details: ['added parameter `excited: boolean` (required)'],
  });
  const site = classifyCallSite(change, hitOf({ callText: '  return greet("world");', argsText: '"world"', column: 10 }));
  assert.equal(site.classification, 'requires-decision');
  assert.equal(site.candidate, undefined);
  assert.equal(site.constraint?.kind, 'new-required-parameter');
  assert.ok(site.constraint!.options.some((o) => /supply value/.test(o)));
  assert.equal(site.claim.status, 'derived');
  assert.equal(isPass(site.claim), true);
});

test('rename is a hypothesis with a candidate edit and oracle requirement', () => {
  const change = changeOf({
    kind: 'api-renamed', symbol: 'oldName', newSymbol: 'newName',
    oldSignatureText: 'oldName(x: number)', newSignatureText: 'newName(x: number)',
    details: ['renamed `oldName` -> `newName`'],
  });
  const site = classifyCallSite(change, hitOf({ callText: '  return oldName(1);', argsText: '1', column: 10 }));
  assert.equal(site.classification, 'hypothesis');
  assert.equal(site.oracleRequired, true);
  assert.equal(site.candidate?.kind, 'replace-callee');
  assert.equal(site.candidate?.newText, '  return newName(1);');
  assert.equal(site.constraint?.kind, 'verify-renamed-call');
  assert.equal(site.claim.status, 'derived');
});

test('spread arguments and removed APIs require a decision, never an invented edit', () => {
  const change = changeOf({
    symbol: 'f',
    oldSignatureText: 'f(a: number, b: number, c: number)',
    newSignatureText: 'f(a: number, b: number)',
    removedParams: ['c'],
  });
  const spread = classifyCallSite(change, hitOf({ callText: '  return f(1, ...rest);', argsText: '1, ...rest', column: 10 }));
  assert.equal(spread.classification, 'requires-decision');
  assert.equal(spread.candidate, undefined);
  assert.equal(spread.constraint?.kind, 'spread-args');

  const removed = classifyCallSite(
    changeOf({ kind: 'api-removed', symbol: 'gone', oldSignatureText: 'gone()', details: ['removed function'] }),
    hitOf({ callText: '  return gone();', argsText: '', column: 10 }),
  );
  assert.equal(removed.classification, 'requires-decision');
  assert.equal(removed.constraint?.kind, 'removed-api');
  assert.equal(removed.candidate, undefined);
});

test('in-memory pair predicts forced edit exactly and typecheck oracle is honest', () => {
  const before = {
    'src/lib.ts': 'export function add(a: number, b: number, c: number, d: number): number {\n  return a + b + c + d;\n}\n',
    'src/app.ts': 'import { add } from "./lib";\nexport function main() {\n  return add(1, 2, 3, 4);\n}\n',
  };
  const after = {
    'src/lib.ts': 'export function add(a: number, b: number): number {\n  return a + b;\n}\n',
    'src/app.ts': 'import { add } from "./lib";\nexport function main() {\n  return add(1, 2);\n}\n',
  };
  const report = analyzePropagationPair(before, after);
  assert.equal(report.changes.length, 1);
  assert.equal(report.changes[0]!.symbol, 'add');
  assert.equal(report.sites.length, 1);
  assert.equal(report.sites[0]!.classification, 'forced');
  assert.equal(report.forcedCount, 1);
  assert.equal(report.siteCoverage, 1);
  assert.equal(report.indexReady, true);

  const result = runOfflinePropagationPair(before, after);
  assert.equal(result.forced, 1);
  assert.equal(result.hypothesis, 0);
  assert.equal(result.requiresDecision, 0);
  assert.equal(result.exactMatches, 1);
  assert.equal(result.mismatches, 0);
  assert.equal(result.exactMatchRate, 1);
  assert.equal(result.typecheck.status, 'not-run');
  assert.equal(result.typecheck.regressions, null);
  assert.equal(isPass(result.typecheck.claim), false, 'unrun oracle is unknown, never zero regressions');

  // Optional bounded compiler gate on the predicted after state.
  const checked = runOfflinePropagationPair(before, after, { oracle: 'tsc', oracleBudgetMs: 60_000 });
  assert.equal(checked.typecheck.status, 'passed');
  assert.equal(checked.typecheck.regressions, 0);
  assert.equal(isPass(checked.typecheck.claim), true);
  assert.match(checked.typecheck.detail, /tsc --noEmit passed/);
});

test('git mining finds a commit pair and reports coverage/exact match', { skip: !GIT }, () => {
  const root = mkdtempSync(join(tmpdir(), 'thaum-m0-git-'));
  const run = (args: string[]) => spawnSync('git', ['-C', root, ...args], { encoding: 'utf8' });
  try {
    mkdirSync(join(root, 'src'), { recursive: true });
    assert.equal(run(['init', '-q']).status, 0);
    run(['config', 'user.email', 'm0@example.test']);
    run(['config', 'user.name', 'M0 Test']);
    run(['config', 'commit.gpgsign', 'false']);
    writeFileSync(join(root, 'src/lib.ts'), 'export function add(a: number, b: number, c: number, d: number): number {\n  return a + b + c + d;\n}\n');
    writeFileSync(join(root, 'src/app.ts'), 'import { add } from "./lib";\nexport function main() {\n  return add(1, 2, 3, 4);\n}\n');
    run(['add', '-A']);
    assert.equal(run(['commit', '-qm', 'before signature']).status, 0);
    writeFileSync(join(root, 'src/lib.ts'), 'export function add(a: number, b: number): number {\n  return a + b;\n}\n');
    writeFileSync(join(root, 'src/app.ts'), 'import { add } from "./lib";\nexport function main() {\n  return add(1, 2);\n}\n');
    run(['add', '-A']);
    assert.equal(run(['commit', '-qm', 'shrink add signature']).status, 0);

    const mined = mineCommits(root, { maxCommits: 1 });
    assert.equal(mined.length, 1);
    assert.equal(mined[0]!.subject, 'shrink add signature');
    assert.ok(mined[0]!.changedFiles.includes('src/lib.ts'));

    const offline = runOfflinePropagation(root, { maxCommits: 1 });
    assert.equal(offline.commits.length, 1);
    const c = offline.commits[0]!;
    assert.equal(c.forced, 1);
    assert.equal(c.exactMatches, 1);
    assert.equal(c.mismatches, 0);
    assert.equal(c.exactMatchRate, 1);
    assert.ok(c.siteCoverage >= 1);
    assert.equal(offline.totals.typecheckRegressions, null);
    assert.equal(offline.totals.exactMatchRate, 1);
    const json = offlineReportJson(offline) as any;
    assert.equal(json.totals.forced, 1);
    assert.equal(json.commits[0].typecheck.claimPass, false);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
