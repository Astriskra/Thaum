// M1: live signature-change propagation integrated into the API-impact decision.
//
// Forced call-site edits are derived and offered explicitly (or applied when no
// question tool exists); requires-decision sites emit constraints and never
// invent arguments; existing no-forced API questions keep their old shape.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { decide } from '../src/respond.js';
import { resetPending } from '../src/pending.js';

function makeRepo(files: Record<string, string>): string {
  const root = mkdtempSync(join(tmpdir(), 'thaum-m1-'));
  for (const [path, content] of Object.entries(files)) {
    const full = join(root, path);
    mkdirSync(dirname(full), { recursive: true });
    writeFileSync(full, content);
  }
  return root;
}

const fn = (name: string, props: Record<string, unknown>): Record<string, unknown> => ({
  type: 'function',
  function: { name, parameters: { type: 'object', properties: props, required: Object.keys(props) } },
});
const QUESTION_TOOL = fn('question', {
  questions: {
    type: 'array',
    items: {
      type: 'object',
      properties: {
        question: {}, header: {},
        options: { type: 'array', items: { type: 'object', properties: { label: {}, description: {} } } },
      },
    },
  },
});
const EDIT_TOOL = fn('edit', { filePath: {}, oldString: {}, newString: {} });

const ADD_UTIL = [
  'export function add(a: number, b: number, c: number, d: number): number {',
  '  return a + b + c + d;',
  '}',
  '',
].join('\n');
const ADD_APP = [
  'import { add } from "./util";',
  'export function main() {',
  '  return add(1, 2, 3, 4);',
  '}',
  '',
].join('\n');
const ADD_DIFF = [
  '--- a/src/util.ts',
  '+++ b/src/util.ts',
  '@@ -1,3 +1,3 @@',
  '-export function add(a: number, b: number, c: number, d: number): number {',
  '-  return a + b + c + d;',
  '+export function add(a: number, b: number): number {',
  '+  return a + b;',
  ' }',
].join('\n');

function assistantCall(id: string, name: string, args: unknown): Record<string, unknown> {
  return {
    id, type: 'function',
    function: { name, arguments: JSON.stringify(args) },
  };
}

test('live propagation offers an explicit forced call-site sync option and applies it on answer', () => {
  resetPending();
  const root = makeRepo({ 'src/util.ts': ADD_UTIL, 'src/app.ts': ADD_APP });
  const sessionId = 'm1-sync';
  const tools = [QUESTION_TOOL, EDIT_TOOL];
  const first = decide({
    model: 'symbolic-edit',
    messages: [{ role: 'user', content: ADD_DIFF }],
    tools,
  }, { root, sessionId });
  assert.equal(first.mode, 'tools');
  assert.equal(first.meta.format, 'api-sync');
  assert.equal(first.toolCalls[0]!.name, 'question');
  const questionItem = (first.toolCalls[0]!.args as any).questions[0];
  assert.match(questionItem.question, /uniquely forced/);
  assert.deepEqual(questionItem.options.map((o: any) => o.label), [
    'Apply change + update 1 forced call site',
    'Apply change only',
    'Cancel',
  ]);
  const prop = (first.meta.apiImpact as any).propagation;
  assert.equal(prop.forced, 1);
  assert.equal(prop.forcedOps, 1);
  assert.equal(prop.requiresDecision, 0);
  assert.equal(prop.sites[0].classification, 'forced');

  const answered = decide({
    model: 'symbolic-edit',
    messages: [
      { role: 'user', content: ADD_DIFF },
      { role: 'assistant', content: null, tool_calls: [assistantCall(first.toolCalls[0]!.id, first.toolCalls[0]!.name, first.toolCalls[0]!.args)] },
      { role: 'tool', tool_call_id: first.toolCalls[0]!.id, content: `User has answered your questions: "${questionItem.question}"="Apply change + update 1 forced call site"` },
    ],
    tools,
  }, { root, sessionId });
  assert.equal(answered.mode, 'tools');
  assert.equal(answered.meta.format, 'ask-answer');
  const paths = answered.toolCalls.map((c) => String((c.args as any).filePath ?? (c.args as any).path));
  assert.ok(paths.includes('src/util.ts'), `expected signature edit, got ${paths.join(', ')}`);
  assert.ok(paths.includes('src/app.ts'), `expected forced call-site edit, got ${paths.join(', ')}`);
  const appEdit = answered.toolCalls.find((c) => String((c.args as any).filePath ?? (c.args as any).path) === 'src/app.ts')!;
  assert.match(String((appEdit.args as any).newString), /return add\(1, 2\);/);
  assert.doesNotMatch(String((appEdit.args as any).newString), /add\(1, 2, 3, 4\)/);
  assert.ok(answered.meta.warnings.some((w) => /applied 1 forced call-site edit/.test(w)));
});

test('without a question tool live propagation applies only uniquely forced call-site edits', () => {
  resetPending();
  const root = makeRepo({ 'src/util.ts': ADD_UTIL, 'src/app.ts': ADD_APP });
  const result = decide({
    model: 'symbolic-edit',
    messages: [{ role: 'user', content: ADD_DIFF }],
    tools: [EDIT_TOOL],
  }, { root, sessionId: 'm1-no-ask' });
  assert.equal(result.mode, 'tools');
  const paths = result.toolCalls.map((c) => String((c.args as any).filePath ?? (c.args as any).path));
  assert.ok(paths.includes('src/util.ts'));
  assert.ok(paths.includes('src/app.ts'));
  assert.ok(result.meta.warnings.some((w) => /API propagation: applied 1 uniquely forced call-site edit/.test(w)));
  const prop = (result.meta.apiImpact as any).propagation;
  assert.equal(prop.forced, 1);
  assert.equal(prop.forcedOps, 1);
});

test('requires-decision live propagation emits constraints and keeps the old question shape', () => {
  resetPending();
  const root = makeRepo({
    'src/util.ts': 'export function greet(name: string): string {\n  return "hi " + name;\n}\n',
    'src/app.ts': 'import { greet } from "./util";\nexport function main() {\n  return greet("world");\n}\n',
  });
  const diff = [
    '--- a/src/util.ts',
    '+++ b/src/util.ts',
    '@@ -1,3 +1,3 @@',
    '-export function greet(name: string): string {',
    '+export function greet(name: string, excited: boolean): string {',
    '   return "hi " + name;',
    ' }',
  ].join('\n');
  const first = decide({
    model: 'symbolic-edit',
    messages: [{ role: 'user', content: diff }],
    tools: [QUESTION_TOOL, EDIT_TOOL],
  }, { root, sessionId: 'm1-decision' });
  assert.equal(first.meta.format, 'api-sync');
  const questionItem = (first.toolCalls[0]!.args as any).questions[0];
  assert.deepEqual(questionItem.options.map((o: any) => o.label), ['Apply change only', 'Cancel']);
  const prop = (first.meta.apiImpact as any).propagation;
  assert.equal(prop.forced, 0);
  assert.equal(prop.requiresDecision, 1);
  assert.equal(prop.sites[0].classification, 'requires-decision');
  assert.equal(prop.sites[0].constraint.kind, 'new-required-parameter');
  assert.ok(Array.isArray(prop.sites[0].constraint.options));
  assert.ok(first.meta.warnings.some((w) => /requires a decision/.test(w)));
  assert.match(questionItem.question, /Call sites are not updated automatically/);
});
