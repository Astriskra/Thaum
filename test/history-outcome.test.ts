// A2: applied/partial/failed patch outcomes land in the same history store
// that greeting/status reads, and next-turn status sees them.

import test from 'node:test';
import assert from 'node:assert/strict';
import { decide } from '../src/respond.js';
import {
  historySnapshot, lastApplied, rememberApplied, recordLandings, recordApplyOutcome,
  resetHistory, clearHistory,
} from '../src/history.js';
import { resetPending } from '../src/pending.js';

const fn = (name: string, props: string[]): Record<string, any> => ({
  type: 'function',
  function: { name, parameters: { type: 'object', properties: Object.fromEntries(props.map((p) => [p, {}])) } },
});
const TOOLS = [fn('edit', ['path', 'oldString', 'newString']), fn('read', ['path'])];
const DIFF = [
  '--- a/src/a.ts',
  '+++ b/src/a.ts',
  '@@ -1 +1 @@',
  '-a',
  '+b',
  '--- a/src/b.ts',
  '+++ b/src/b.ts',
  '@@ -1 +1 @@',
  '-c',
  '+d',
].join('\n');

test('a successful apply is recorded and visible in the next greeting turn', () => {
  resetHistory();
  resetPending();
  const cfg = { prefer: 'auto', defaultPath: '', keepTrailingWs: false, sessionId: 'hist-session' };
  const plan = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: DIFF }], tools: TOOLS }, cfg);
  assert.equal(plan.mode, 'tools');
  assert.equal(plan.toolCalls.length, 2);
  const calls = plan.toolCalls.map((c) => ({
    id: c.id, type: 'function', function: { name: c.name, arguments: JSON.stringify(c.args) },
  }));
  const messages = [
    { role: 'user', content: DIFF },
    { role: 'assistant', content: null, tool_calls: calls },
    ...plan.toolCalls.map((c) => ({ role: 'tool', tool_call_id: c.id, content: 'File edited successfully.' })),
  ];
  const terminal = decide({ model: 'symbolic-edit', messages, tools: TOOLS }, cfg);
  assert.equal(terminal.mode, 'text');
  assert.match(terminal.text, /Applied 2 changes across 2 files/);

  const record = lastApplied();
  assert.ok(record);
  assert.equal(record!.status, 'confirmed');
  assert.equal(record!.result, 'applied');
  assert.equal(record!.verdict, 'applied');
  assert.deepEqual(record!.files, ['src/a.ts', 'src/b.ts']);
  assert.equal(record!.editCount, 2);
  assert.equal(record!.sessionId, 'hist-session');
  assert.match(record!.patchHash!, /^[0-9a-f]{40}$/);
  const snap = historySnapshot().at(-1)!;
  assert.equal(snap.result, 'applied');
  assert.equal(snap.verdict, 'applied');
  assert.deepEqual(snap.files, ['src/a.ts', 'src/b.ts']);
  assert.equal(snap.editCount, 2);
  assert.equal(snap.sessionId, 'hist-session');

  const greeting = decide({
    model: 'symbolic-edit',
    messages: [...messages, { role: 'assistant', content: terminal.text }, { role: 'user', content: 'hi' }],
    tools: TOOLS,
  }, cfg);
  assert.match(greeting.text, /last patch confirmed/);
  assert.doesNotMatch(greeting.text, /no patches in history/);
});

test('confirmation by call id survives a rewritten payload between turns', () => {
  resetHistory();
  const ops: any[] = [{
    kind: 'update', path: 'src/a.ts',
    hunks: [{ changes: [{ type: 'del', text: 'a' }, { type: 'add', text: 'b' }], header: null, startOld: 1, startNew: 1 }],
  }];
  rememberApplied('original pasted diff', ops, { sessionId: 'rewrite-session' });
  recordLandings('original pasted diff', [{ id: 'call_abc', ops }]);
  // The harness/compaction changes the pasted payload before the result turn.
  const confirmed = recordApplyOutcome({
    patchText: 'truncated payload that no longer hashes the same',
    okCalls: ['call_abc'],
    sessionId: 'rewrite-session',
  });
  assert.ok(confirmed);
  assert.equal(confirmed!.status, 'confirmed');
  assert.equal(confirmed!.result, 'applied');
  assert.equal(confirmed!.sessionId, 'rewrite-session');
  assert.deepEqual(confirmed!.files, ['src/a.ts']);
});

test('failed and partial outcomes are recorded rather than vanishing', () => {
  resetHistory();
  resetPending();
  const cfg = { prefer: 'auto', defaultPath: '', keepTrailingWs: false, sessionId: 'partial-session' };
  const plan = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: DIFF }], tools: TOOLS }, cfg);
  const calls = plan.toolCalls.map((c) => ({
    id: c.id, type: 'function', function: { name: c.name, arguments: JSON.stringify(c.args) },
  }));
  const partialMessages = [
    { role: 'user', content: DIFF },
    { role: 'assistant', content: null, tool_calls: calls },
    { role: 'tool', tool_call_id: plan.toolCalls[0]!.id, content: 'File edited successfully.' },
    { role: 'tool', tool_call_id: plan.toolCalls[1]!.id, content: 'Error: permission denied' },
  ];
  const partial = decide({ model: 'symbolic-edit', messages: partialMessages, tools: TOOLS }, cfg);
  assert.match(partial.text, /Applied 1 change.*but the edit on src\/b\.ts was rejected/);
  const partialSnap = historySnapshot().at(-1)!;
  assert.equal(partialSnap.result, 'partial');
  assert.equal(partialSnap.status, 'confirmed');
  assert.equal(partialSnap.landedOutcome, 'partial');
  assert.deepEqual(partialSnap.files, ['src/a.ts', 'src/b.ts']);
  assert.ok(partialSnap.errors.some((e) => /permission denied/.test(e)));
  const partialGreeting = decide({
    model: 'symbolic-edit',
    messages: [...partialMessages, { role: 'assistant', content: partial.text }, { role: 'user', content: 'hi' }],
    tools: TOOLS,
  }, cfg);
  assert.match(partialGreeting.text, /last patch partially applied/);

  // All-failed apply: the planned entry records failure evidence and the next
  // greeting does not claim there are no patches.
  clearHistory();
  resetPending();
  const plan2 = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: DIFF }], tools: TOOLS }, cfg);
  const calls2 = plan2.toolCalls.map((c) => ({
    id: c.id, type: 'function', function: { name: c.name, arguments: JSON.stringify(c.args) },
  }));
  const failedMessages = [
    { role: 'user', content: DIFF },
    { role: 'assistant', content: null, tool_calls: calls2 },
    { role: 'tool', tool_call_id: plan2.toolCalls[0]!.id, content: 'Error: permission denied' },
    { role: 'tool', tool_call_id: plan2.toolCalls[1]!.id, content: 'Error: permission denied' },
  ];
  const failed = decide({ model: 'symbolic-edit', messages: failedMessages, tools: TOOLS }, cfg);
  assert.match(failed.text, /Nothing was applied/);
  const failedSnap = historySnapshot().at(-1)!;
  assert.equal(failedSnap.result, 'failed');
  assert.equal(failedSnap.status, 'planned');
  assert.ok(failedSnap.errors.length >= 1);
  assert.deepEqual(failedSnap.files, ['src/a.ts', 'src/b.ts']);
  const failedGreeting = decide({
    model: 'symbolic-edit',
    messages: [...failedMessages, { role: 'assistant', content: failed.text }, { role: 'user', content: 'hi' }],
    tools: TOOLS,
  }, cfg);
  assert.match(failedGreeting.text, /last patch failed/);
});
