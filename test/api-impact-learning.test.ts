// API-impact observations: quantized metrics joinable by turn/session plus the
// safe learning proposal for read-back verification after forced propagation.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

import { decide } from '../src/respond.js';
import { resetPending } from '../src/pending.js';
import {
  reset as resetMetrics, recordOutcome, readMetrics, flush, record,
} from '../src/metrics.js';
import { propose } from '../src/learn.js';

function makeRepo(files: Record<string, string>): string {
  const root = mkdtempSync(join(tmpdir(), 'thaum-api-learn-'));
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

const UTIL = 'export function greet(name: string): string {\n  return "hi " + name;\n}\n';
const APP = 'import { greet } from "./util";\nexport function main() {\n  return greet("world");\n}\n';
const SIG_DIFF = [
  '--- a/src/util.ts',
  '+++ b/src/util.ts',
  '@@ -1,3 +1,3 @@',
  '-export function greet(name: string): string {',
  '+export function greet(name: string, excited: boolean): string {',
  '   return "hi " + name;',
  ' }',
].join('\n');

function askCall(id: string, name: string, args: unknown): Record<string, unknown> {
  return { id, type: 'function', function: { name, arguments: JSON.stringify(args) } };
}

const apiRows = (root: string) => readMetrics(root).filter((r) => r.name === 'api_impact');

test('API-impact metrics are fixed-vocabulary, joinable and leak no paths or symbols', () => {
  resetMetrics();
  resetPending();
  const root = makeRepo({ 'src/util.ts': UTIL, 'src/app.ts': APP });
  const sessionId = 'api-observations';
  try {
    const first = decide({
      model: 'symbolic-edit',
      messages: [{ role: 'user', content: SIG_DIFF }],
      tools: [QUESTION_TOOL, EDIT_TOOL],
    }, { root, sessionId });
    assert.equal(first.meta.format, 'api-sync');
    recordOutcome(first, { root, sessionId, dialect: 'test' });
    let rows = apiRows(root);
    assert.equal(rows.length, 1);
    const asked = rows[0]!;
    assert.equal(asked.tags.kind, 'signature-changed');
    assert.equal(asked.tags.shape, 'breaking');
    assert.equal(asked.tags.candidates, '1');
    assert.equal(asked.tags.verdict, 'asked');
    assert.ok(asked.tags.turn, 'api_impact row joins by turn');
    assert.ok(asked.tags.session, 'api_impact row joins by hashed session');
    assert.doesNotMatch(JSON.stringify(asked), /greet|src\/util|src\/app/);

    const call = first.toolCalls[0]!;
    const questionItem = (call.args as any).questions[0];
    const cancelled = decide({
      model: 'symbolic-edit',
      messages: [
        { role: 'user', content: SIG_DIFF },
        { role: 'assistant', content: null, tool_calls: [askCall(call.id, call.name, call.args)] },
        { role: 'tool', tool_call_id: call.id, content: `User has answered your questions: "${questionItem.question}"="Cancel"` },
      ],
      tools: [QUESTION_TOOL, EDIT_TOOL],
    }, { root, sessionId });
    recordOutcome(cancelled, { root, sessionId, dialect: 'test' });
    flush(root);
    rows = apiRows(root);
    assert.equal(rows.length, 2);
    const dismissed = rows[1]!;
    assert.equal(dismissed.tags.verdict, 'dismissed');
    assert.equal(dismissed.tags.kind, 'signature-changed');
    assert.equal(dismissed.tags.shape, 'breaking');
    assert.equal(dismissed.tags.candidates, '1');
    assert.doesNotMatch(JSON.stringify(dismissed), /greet|src\/util|src\/app/);
  } finally {
    resetPending();
    rmSync(root, { recursive: true, force: true });
  }
});

test('forced propagation records verdict=propagated when no ask tool is present', () => {
  resetMetrics();
  resetPending();
  const util = 'export function add(a: number, b: number, c: number, d: number): number {\n  return a + b + c + d;\n}\n';
  const app = 'import { add } from "./util";\nexport function main() {\n  return add(1, 2, 3, 4);\n}\n';
  const diff = [
    '--- a/src/util.ts',
    '+++ b/src/util.ts',
    '@@ -1,3 +1,3 @@',
    '-export function add(a: number, b: number, c: number, d: number): number {',
    '-  return a + b + c + d;',
    '+export function add(a: number, b: number): number {',
    '+  return a + b;',
    ' }',
  ].join('\n');
  const root = makeRepo({ 'src/util.ts': util, 'src/app.ts': app });
  try {
    const result = decide({
      model: 'symbolic-edit',
      messages: [{ role: 'user', content: diff }],
      tools: [EDIT_TOOL],
    }, { root, sessionId: 'api-propagated' });
    assert.equal((result.meta.apiImpactSignal as any).verdict, 'propagated');
    recordOutcome(result, { root, sessionId: 'api-propagated', dialect: 'test' });
    flush(root);
    const rows = apiRows(root);
    assert.equal(rows.length, 1);
    assert.equal(rows[0]!.tags.verdict, 'propagated');
    assert.equal(rows[0]!.tags.shape, 'breaking');
    assert.doesNotMatch(JSON.stringify(rows[0]), /add\b|src\/util|src\/app/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('propagated API-impact rows feed a safe verify=true proposal', () => {
  resetMetrics();
  const root = mkdtempSync(join(tmpdir(), 'thaum-api-learn-propose-'));
  try {
    record('api_impact', {
      kind: 'signature-changed', shape: 'breaking', candidates: '1', verdict: 'propagated',
      turn: 't_api_1', session: 's_api_1',
    });
    record('api_impact', {
      kind: 'signature-changed', shape: 'breaking', candidates: '1', verdict: 'propagated',
      turn: 't_api_2', session: 's_api_2',
    });
    flush(root);
    const proposals = propose(root, { minEvidence: 2 });
    const verify = proposals.find((p) => p.kind === 'set-config' && p.key === 'verify');
    assert.ok(verify, 'expected verify proposal from propagated API-impact rows');
    assert.match(verify!.reason, /API declaration change\(s\) propagated call-site edits automatically/);
    assert.equal(verify!.proof.status, 'proven');
    assert.equal(verify!.applicable, true);
    assert.equal(verify!.evidenceIds.length, 2);
    assert.ok(verify!.proof.checks.some((c) => c.name === 'statistical-support' && c.ok));
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
