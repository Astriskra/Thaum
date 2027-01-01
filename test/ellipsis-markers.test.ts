// Ellipsis / omission marker support across unified, SEARCH/REPLACE and patch formats.

import test from 'node:test';
import assert from 'node:assert/strict';
import {
  parseAny, isOmissionMarker, hunkOld, hunkNew,
} from '../src/diff-parser.js';
import { anchorOps, applyOpsToText } from '../src/anchors.js';
import type { Op } from '../src/types.js';

const updateHunks = (ops: readonly Op[]) => {
  const op = ops[0];
  return op && op.kind === 'update' ? op.hunks : [];
};

test('omission marker detector is strict and whole-line only', () => {
  for (const marker of [
    '...', '…', ' // ... existing code ...', '// existing code',
    '# rest of the file', '/* ... */', '<!-- ... -->', '  ...  ',
    '// ... existing code ...', '... existing code ...', '// rest of the function',
  ]) {
    assert.equal(isOmissionMarker(marker), true, `expected marker: ${JSON.stringify(marker)}`);
  }
  for (const content of [
    '+...', '-// existing code', '// TODO', '//', '',
    'const s = "...";', '// ... TODO ...', '// add existing code', '+// existing code',
    '// something else ...', 'throw new Error("...")', '// context', '// rest',
  ]) {
    assert.equal(isOmissionMarker(content), false, `expected literal content: ${JSON.stringify(content)}`);
  }
});

test('unified diff strips comment and bare ellipsis markers and inserts with real context', () => {
  const file = '// header\nconst a = 1;\nconst c = 3;\n';
  const diff = [
    '--- a/x.ts', '+++ b/x.ts', '@@ -1,3 +1,4 @@',
    ' // ... existing code ...',
    ' const a = 1;',
    '+const b = 2;',
    ' ...',
  ].join('\n');
  const parsed = parseAny(diff);
  assert.ok(parsed.warnings.some((w) => /omission marker/i.test(w)));
  const hunks = updateHunks(parsed.ops);
  assert.equal(hunks.length, 1);
  assert.equal(hunkOld(hunks[0]!), 'const a = 1;');
  assert.equal(hunkNew(hunks[0]!), 'const a = 1;\nconst b = 2;');
  assert.equal(hunkOld(hunks[0]!).includes('existing code'), false);
  assert.equal(hunkOld(hunks[0]!).includes('...'), false);

  const anchored = anchorOps(parsed.ops, { 'x.ts': file });
  assert.equal(anchored.ops.length, 1);
  const out = applyOpsToText(file, anchored.ops);
  assert.equal(out.ok, true);
  assert.equal(out.text, '// header\nconst a = 1;\nconst b = 2;\nconst c = 3;\n');
});

test('unified diff splits marker-separated regions and anchors each independently', () => {
  const file = [
    'const first = 1;',
    'const removed = 0;',
    'const middle = 2;',
    'const old3 = 0;',
    'const last = 3;',
    '',
  ].join('\n');
  const diff = [
    '--- a/y.ts', '+++ b/y.ts', '@@ -1,6 +1,6 @@',
    ' const first = 1;',
    '-const removed = 0;',
    '+const added = 0;',
    ' // ... existing code ...',
    ' const middle = 2;',
    '-const old3 = 0;',
    '+const new3 = 0;',
    ' // existing code',
    ' const last = 3;',
  ].join('\n');
  const parsed = parseAny(diff);
  const hunks = updateHunks(parsed.ops);
  assert.equal(hunks.length, 2);
  const anchored = anchorOps(parsed.ops, { 'y.ts': file });
  assert.equal(anchored.warnings.length, 0);
  const out = applyOpsToText(file, anchored.ops);
  assert.equal(out.ok, true);
  assert.equal(out.text, [
    'const first = 1;',
    'const added = 0;',
    'const middle = 2;',
    'const new3 = 0;',
    'const last = 3;',
    '',
  ].join('\n'));
});

test('marker-separated insertion without real context is refused, not guessed', () => {
  const file = 'const a = 1;\nconst c = 3;\n';
  const diff = [
    '--- a/x.ts', '+++ b/x.ts', '@@ -1,2 +1,3 @@',
    ' // ... existing code ...',
    '+const b = 2;',
    ' // ... existing code ...',
  ].join('\n');
  const parsed = parseAny(diff);
  assert.equal(parsed.ops.length, 0);
  assert.ok(parsed.warnings.some((w) => /ellipsis-separated insertion with no real context/i.test(w)));
  const out = applyOpsToText(file, parsed.ops);
  assert.equal(out.ok, true);
  assert.equal(out.text, file);
});

test('literal +marker lines remain code; marker state resets across files and hunks', () => {
  const addComment = [
    '--- a/x.ts', '+++ b/x.ts', '@@ -1,1 +1,2 @@',
    ' const a = 1;',
    '+// existing code',
  ].join('\n');
  const literal = parseAny(addComment);
  assert.equal(literal.warnings.some((w) => /omission marker/i.test(w)), false);
  const litHunk = updateHunks(literal.ops)[0]!;
  assert.equal(hunkNew(litHunk), 'const a = 1;\n// existing code');

  const twoFiles = [
    '--- a/one.ts', '+++ b/one.ts', '@@ -1,1 +1,2 @@',
    ' // ... existing code ...',
    ' const a = 1;',
    '+const b = 2;',
    ' // ... existing code ...',
    '--- a/two.ts', '+++ b/two.ts', '@@ -0,0 +1,1 @@',
    '+export const z = 1;',
  ].join('\n');
  const parsed = parseAny(twoFiles);
  assert.equal(parsed.ops.length, 2);
  assert.equal(parsed.ops[0]!.kind, 'update');
  assert.equal(parsed.ops[1]!.kind, 'update');
});

test('SEARCH/REPLACE blocks strip markers and apply anchored edits', () => {
  const file = 'export function f() {\n  const a = 1;\n  const c = 3;\n}\n';
  const txt = [
    'File: x.ts',
    '<<<<<<< SEARCH',
    '// ... existing code ...',
    '  const a = 1;',
    '=======',
    '// ... existing code ...',
    '  const a = 1;',
    '  const b = 2;',
    '>>>>>>> REPLACE',
  ].join('\n');
  const parsed = parseAny(txt);
  assert.equal(parsed.format, 'search-replace');
  assert.ok(parsed.warnings.some((w) => /omission marker/i.test(w)));
  const hunks = updateHunks(parsed.ops);
  assert.equal(hunks.length, 1);
  assert.equal(hunkOld(hunks[0]!).includes('existing code'), false);
  assert.equal(hunkNew(hunks[0]!).includes('...'), false);
  const anchored = anchorOps(parsed.ops, { 'x.ts': file });
  const out = applyOpsToText(file, anchored.ops);
  assert.equal(out.ok, true);
  assert.equal(out.text, 'export function f() {\n  const a = 1;\n  const b = 2;\n  const c = 3;\n}\n');
});

test('apply_patch blocks strip markers; added-file markers stay literal', () => {
  const file = 'export function f() {\n  const a = 1;\n  const c = 3;\n}\n';
  const patch = [
    '*** Begin Patch',
    '*** Update File: x.ts',
    '@@',
    ' // ... existing code ...',
    '   const a = 1;',
    '+  const b = 2;',
    ' // ... existing code ...',
    '*** End Patch',
  ].join('\n');
  const parsed = parseAny(patch);
  assert.equal(parsed.format, 'begin-patch');
  assert.ok(parsed.warnings.some((w) => /omission marker/i.test(w)));
  const hunks = updateHunks(parsed.ops);
  assert.equal(hunks.length, 1);
  assert.equal(hunkOld(hunks[0]!), '  const a = 1;');
  assert.equal(hunkNew(hunks[0]!), '  const a = 1;\n  const b = 2;');
  const anchored = anchorOps(parsed.ops, { 'x.ts': file });
  const out = applyOpsToText(file, anchored.ops);
  assert.equal(out.ok, true);
  assert.equal(out.text, 'export function f() {\n  const a = 1;\n  const b = 2;\n  const c = 3;\n}\n');

  const addPatch = [
    '*** Begin Patch',
    '*** Add File: notes.ts',
    '+// ... existing code ...',
    '+export const note = 1;',
    '*** End Patch',
  ].join('\n');
  const added = parseAny(addPatch);
  assert.equal(added.ops[0]!.kind, 'add');
  if (added.ops[0]!.kind === 'add') {
    assert.equal(added.ops[0]!.content, '// ... existing code ...\nexport const note = 1;\n');
  }
});

test('pathless bare body with markers retains context and drops placeholders', () => {
  const diff = [
    ' // real anchor',
    '+const b = 2;',
    ' // ... existing code ...',
  ].join('\n');
  const parsed = parseAny(diff);
  assert.equal(parsed.format, 'unified');
  const op = parsed.ops[0]!;
  assert.equal(op.kind, 'update');
  assert.equal((op as Extract<Op, { kind: 'update' }>).unresolved, true);
  const hunks = updateHunks(parsed.ops);
  assert.equal(hunks.length, 1);
  assert.equal(hunkOld(hunks[0]!), '// real anchor');
  assert.equal(hunkNew(hunks[0]!), '// real anchor\nconst b = 2;');
});
