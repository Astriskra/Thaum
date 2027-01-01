// Deterministic quick wins: patch algebra, journal views, glob algebra,
// exact tests, repo config policy and lexical import graph.

import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { composeDiffs, interdiff, patchId, predictPostImages } from '../src/patch-algebra.js';
import { journalChangelog, journalDiffstat, journalPathHistory } from '../src/journal-views.js';
import { globContains, globEquivalent, globIntersects, globMatches } from '../src/automata.js';
import { exactBinomialTest, fisherExactTest, mcnemarExactTest } from '../src/exact-stats.js';
import {
  applyRepoPolicy, auditRepoPolicy, editorConfigFor, gitAttributesFor,
  parseEditorConfig, parseGitAttributes, resolveRepoPolicy,
} from '../src/repo-config.js';
import { buildImportGraph, lexicalSymbolTable } from '../src/lexical-graph.js';
import { appendJournal } from '../src/journal.js';
import { createAppServer } from '../src/server.js';
import type { Op } from '../src/types.js';
import type { AddressInfo } from 'node:net';
import type { Server } from 'node:http';

const hash = (s: string) => createHash('sha256').update(s).digest('hex');

const DIFF_A = [
  '--- a/a.txt',
  '+++ b/a.txt',
  '@@ -1,3 +1,3 @@',
  ' line1',
  '-line2',
  '+LINE2',
  ' line3',
].join('\n');

const DIFF_B = [
  '--- a/a.txt',
  '+++ b/a.txt',
  '@@ -1,3 +1,3 @@',
  ' line1',
  '-LINE2',
  '+LINE2B',
  ' line3',
].join('\n');

const DIFF_C = [
  '--- a/a.txt',
  '+++ b/a.txt',
  '@@ -1,3 +1,3 @@',
  ' line1',
  '-line2',
  '+line2C',
  ' line3',
].join('\n');

test('patch-id is stable across line offsets/headers and can ignore whitespace', () => {
  const shifted = DIFF_A.replace('@@ -1,3 +1,3 @@', '@@ -10,3 +10,3 @@');
  const a = patchId(DIFF_A);
  const b = patchId(shifted);
  assert.equal(a.ok, true);
  assert.equal(b.ok, true);
  if (a.ok && b.ok) assert.equal(a.id, b.id);
  const spaced = DIFF_A.replace('+LINE2', '+  LINE2  ');
  const exact = patchId(spaced, { ignoreWhitespace: false });
  const loose = patchId(spaced, { ignoreWhitespace: true });
  assert.ok(exact.ok && loose.ok && a.ok);
  if (exact.ok && loose.ok && a.ok) {
    assert.notEqual(exact.id, a.id);
    assert.equal(loose.id, a.id);
  }
  assert.equal(patchId('not a diff').ok, false);
});

test('compose applies two patches sequentially and returns a valid generated diff', () => {
  const base = 'line1\nline2\nline3';
  const result = composeDiffs(base, DIFF_A, DIFF_B);
  assert.equal(result.ok, true);
  if (!result.ok) return;
  assert.equal(result.text, 'line1\nLINE2B\nline3');
  assert.match(result.diff, /^--- a\/a\.txt\n\+\+\+ b\/a\.txt\n@@ /);
  assert.equal(result.sha256, hash(result.text));
  assert.equal(result.additions, 1);
  assert.equal(result.deletions, 1);
});

test('interdiff compares the results of two patches exactly', () => {
  const base = 'line1\nline2\nline3';
  const same = interdiff(base, DIFF_A, DIFF_A);
  assert.equal(same.ok, true);
  if (same.ok) {
    assert.equal(same.same, true);
    assert.equal(same.diff, '');
    assert.equal(same.before.sha256, same.after.sha256);
  }
  const different = interdiff(base, DIFF_A, DIFF_C);
  assert.equal(different.ok, true);
  if (different.ok) {
    assert.equal(different.same, false);
    assert.match(different.diff, /-LINE2/);
    assert.match(different.diff, /\+line2/);
    assert.notEqual(different.before.sha256, different.after.sha256);
  }
});

test('post-image hash prediction covers update/add/write/delete/move and fails closed', () => {
  const ops: Op[] = [
    {
      kind: 'update', path: 'a.txt', hunks: [{
        changes: [
          { type: 'ctx', text: 'line1' },
          { type: 'del', text: 'line2' },
          { type: 'add', text: 'LINE2' },
          { type: 'ctx', text: 'line3' },
        ],
        header: '@@ -1,3 +1,3 @@', startOld: 1, startNew: 1,
      }],
    },
    { kind: 'add', path: 'new.txt', content: 'hello' },
    { kind: 'write', path: 'w.txt', content: 'world' },
    { kind: 'delete', path: 'old.txt' },
    { kind: 'move', from: 'm1.txt', to: 'm2.txt' },
  ];
  const files = { 'a.txt': 'line1\nline2\nline3', 'old.txt': 'gone', 'm1.txt': 'moved' };
  const r = predictPostImages(ops, files);
  assert.equal(r.ok, true);
  if (!r.ok) return;
  const byPath = new Map(r.files.map((f) => [f.path, f]));
  assert.equal(byPath.get('a.txt')?.after.sha256, hash('line1\nLINE2\nline3'));
  assert.equal(byPath.get('new.txt')?.after.sha256, hash('hello'));
  assert.equal(byPath.get('w.txt')?.after.sha256, hash('world'));
  assert.equal(byPath.get('old.txt')?.after.exists, false);
  assert.equal(byPath.get('m1.txt')?.after.exists, false);
  assert.equal(byPath.get('m2.txt')?.after.sha256, hash('moved'));
  assert.match(r.treeHash, /^[0-9a-f]{64}$/);

  const missing = predictPostImages([{
    kind: 'update', path: 'nope.txt', hunks: [{
      changes: [{ type: 'del', text: 'x' }, { type: 'add', text: 'y' }],
      header: null, startOld: null, startNew: null,
    }],
  }], {});
  assert.equal(missing.ok, false);
  if (!missing.ok) assert.match(missing.reason, /absent/);
});

test('journal changelog, diffstat and path history come only from journal rows', () => {
  const root = mkdtempSync(join(tmpdir(), 'thaum-qw-journal-'));
  try {
    let prev = '';
    prev = appendJournal(root, {
      txn: 't1', at: '2027-01-01T00:00:00.000Z', actor: 'tester', request: 'edit a.txt', op: 'update', path: 'a.txt',
      before: 'b1', after: 'a1', ops: [{
        kind: 'update', path: 'a.txt',
        hunks: [{ changes: [{ type: 'ctx', text: 'x' }, { type: 'del', text: 'old' }, { type: 'add', text: 'new' }] }],
      }],
    }, prev);
    appendJournal(root, {
      txn: 't2', at: '2027-01-01T00:01:00.000Z', actor: 'tester', request: 'add b.txt', op: 'create', path: 'b.txt',
      before: null, after: 'a2', ops: [{ kind: 'add', path: 'b.txt', content: 'one\ntwo' }],
    }, prev);
    const changelog = journalChangelog(root);
    assert.equal(changelog.ok, true);
    assert.equal(changelog.entries.length, 2);
    assert.match(changelog.text, /t1/);
    assert.match(changelog.text, /a\.txt/);
    const stat = journalDiffstat(root);
    assert.equal(stat.ok, true);
    const a = stat.files.find((f) => f.path === 'a.txt')!;
    const b = stat.files.find((f) => f.path === 'b.txt')!;
    assert.equal(a.additions, 1);
    assert.equal(a.deletions, 1);
    assert.equal(b.creates, 1);
    assert.equal(b.additions, 2);
    assert.equal(stat.totals.transactions, 2);
    const history = journalPathHistory(root, './a.txt');
    assert.equal(history.ok, true);
    assert.equal(history.entries.length, 1);
    assert.equal(history.entries[0]!.txn, 't1');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('glob algebra matches, intersects, contains and fails closed on budget', () => {
  assert.equal(globMatches('src/*.ts', 'src/a.ts'), true);
  assert.equal(globMatches('src/*.ts', 'src/dir/a.ts'), false);
  assert.equal(globMatches('src/**/*.ts', 'src/dir/a.ts'), true);
  assert.equal(globIntersects('src/*.ts', 'src/a.ts'), true);
  assert.equal(globIntersects('src/*.ts', 'src/*.js'), false);
  assert.equal(globContains('src/**', 'src/*.ts'), true);
  assert.equal(globContains('src/*.ts', 'src/**'), false);
  assert.equal(globEquivalent('src/*.ts', 'src/*.ts'), true);
  assert.equal(globEquivalent('src/*.ts', 'src/*.js'), false);
  assert.equal(globContains('a/**/b/*.ts', 'a/**/*.ts', 1), 'unknown');
});

test('exact statistics are exact rationals and reject invalid counts', () => {
  const bin = exactBinomialTest(5, 5, 1n, 2n);
  assert.equal(bin.ok, true);
  if (bin.ok) assert.equal(bin.pValue.text, '1/16');
  const fisher = fisherExactTest(3, 0, 0, 3);
  assert.equal(fisher.ok, true);
  if (fisher.ok) assert.equal(fisher.pValue.text, '1/10');
  const mcnemar = mcnemarExactTest(0, 5);
  assert.equal(mcnemar.ok, true);
  if (mcnemar.ok) assert.equal(mcnemar.pValue.text, '1/16');
  assert.equal(exactBinomialTest(-1, 2).ok, false);
  assert.equal(fisherExactTest(1, -1, 0, 0).ok, false);
  assert.equal(mcnemarExactTest(1.5, 2).ok, false);
});

test('editorconfig and gitattributes policy resolve, audit and apply deterministically', () => {
  const ec = [
    'root = true',
    '',
    '[*.ts]',
    'indent_style = space',
    'trim_trailing_whitespace = true',
    'insert_final_newline = true',
    '',
    '[src/**.ts]',
    'end_of_line = lf',
  ].join('\n');
  const parsed = parseEditorConfig(ec);
  assert.equal(parsed.root, true);
  assert.equal(editorConfigFor(parsed, 'src/a.ts').end_of_line, 'lf');
  assert.equal(editorConfigFor(parsed, 'other/a.ts').indent_style, 'space');

  const attrs = parseGitAttributes('* text=auto\n*.sh text eol=lf\n*.bat binary\n');
  assert.equal(gitAttributesFor(attrs, 'tool.sh').eol, 'lf');
  assert.equal(gitAttributesFor(attrs, 'tool.bat').binary, true);
  const policy = resolveRepoPolicy('src/a.ts', { editorconfig: ec, gitattributes: '* text=auto' });
  assert.equal(policy.properties.indent_style, 'space');

  const bad = auditRepoPolicy('src/a.ts', 'a  \r\nb', { editorconfig: ec });
  assert.equal(bad.ok, false);
  const codes = bad.issues.map((i) => i.code);
  assert.ok(codes.includes('eol-mismatch'));
  assert.ok(codes.includes('trailing-whitespace'));
  assert.ok(codes.includes('missing-final-newline'));

  const applied = applyRepoPolicy('src/a.ts', 'a  \r\nb', { editorconfig: ec });
  assert.equal(applied.ok, true);
  assert.equal(applied.text, 'a\nb\n');
  assert.equal(applied.changed, true);
  assert.ok(applied.changes.length >= 2);
});

test('lexical symbol table and import graph expose definitions, edges, cycles and unresolved imports', () => {
  const files: Record<string, string> = {
    'a.ts': "import { b } from './b';\nexport function alpha() { return b(); }\nconst x = 1;\n",
    'b.ts': "import { c } from './c';\nexport function beta() { return c(); }\n",
    'c.ts': "import { alpha } from './a';\nexport function gamma() { return alpha(); }\n",
    'solo.ts': "import { missing } from './nowhere';\nexport const solo = 1;\n",
  };
  const table = lexicalSymbolTable('a.ts', files['a.ts']!);
  assert.equal(table.language, 'typescript');
  assert.ok(table.identifiers.includes('alpha'));
  assert.ok(table.definitions.includes('alpha'));
  assert.ok(table.imports.includes('./b'));
  const graph = buildImportGraph(files);
  assert.equal(graph.files.length, 4);
  assert.ok(graph.edges.some((e) => e.from === 'a.ts' && e.to === 'b.ts'));
  assert.ok(graph.cycles.some((cycle) => cycle.includes('a.ts') && cycle.includes('b.ts') && cycle.includes('c.ts')));
  assert.equal(graph.topoOrder, null);
  assert.ok(graph.unresolved.some((u) => u.from === 'solo.ts' && u.specifier === './nowhere'));
  assert.equal(graph.files.includes('solo.ts'), true);
});

test('quick-win endpoints are read-only and answer deterministically', async () => {
  const server: Server = createAppServer({ log: false, port: 0, host: '127.0.0.1' });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  try {
    const { port } = server.address() as AddressInfo;
    const base = `http://127.0.0.1:${port}`;
    const post = (path: string, body: unknown) => fetch(`${base}${path}`, {
      method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body),
    }).then((r) => r.json());
    const id = await post('/v1/patch/id', { diff: DIFF_A }) as any;
    assert.equal(id.ok, true);
    assert.match(id.id, /^[0-9a-f]{64}$/);
    const exact = await post('/v1/stats/exact', { test: 'binomial', successes: 5, trials: 5 }) as any;
    assert.equal(exact.pValue.text, '1/16');
    const glob = await post('/v1/automata/glob', { op: 'contains', a: 'src/**', b: 'src/*.ts' }) as any;
    assert.equal(glob.result, true);
    const graph = await post('/v1/lexical/graph', { files: { 'a.ts': "import './b';\n", 'b.ts': 'export const x = 1;\n' } }) as any;
    assert.equal(graph.edges.length, 1);
    const policy = await post('/v1/config/policy', { path: 'a.ts', text: 'a  ', editorconfig: '[*.ts]\ntrim_trailing_whitespace = true\n' }) as any;
    assert.equal(policy.issues.some((i: any) => i.code === 'trailing-whitespace'), true);
    const composed = await post('/v1/patch/compose', { base: 'line1\nline2\nline3', first: DIFF_A, second: DIFF_B }) as any;
    assert.equal(composed.text, 'line1\nLINE2B\nline3');
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});
