// A1: early input-class claim and the fast greeting/no-op path.
//
// The greeting path must not walk history, count conversation tokens, normalize
// or build a semantic frame. A large synthetic conversation establishes the
// latency budget: before the fast path this turn took ~262ms on the same
// fixture; the acceptance budget is an order of magnitude lower.

import test from 'node:test';
import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import { classifyInput, inputClassOf } from '../src/input-class.js';
import { decide } from '../src/respond.js';
import { resetHistory } from '../src/history.js';
import { resetPending } from '../src/pending.js';
import { resetDialogue } from '../src/dialogue.js';

const tools = [{
  type: 'function',
  function: {
    name: 'edit',
    parameters: { type: 'object', properties: { path: {}, oldString: {}, newString: {} } },
  },
}];

test('input-class claim classifies greeting/noop/patch/question/command with evidence', () => {
  const greeting = classifyInput('hi\n\n@1@');
  assert.equal(greeting.status, 'proven');
  assert.equal(greeting.value?.kind, 'greeting');
  assert.equal(inputClassOf(greeting), 'greeting');
  assert.ok(greeting.evidence.some((e) => e.kind === 'input-class' && e.id === 'greeting-grammar'));
  assert.deepEqual(greeting.about, ['input:last-user']);

  assert.equal(inputClassOf(classifyInput('')), 'noop');
  assert.equal(inputClassOf(classifyInput('   ')), 'noop');
  assert.equal(inputClassOf(classifyInput('...')), 'noop');
  assert.equal(inputClassOf(classifyInput('--- a/x.ts\n+++ b/x.ts\n@@ -1 +1 @@\n-a\n+b')), 'patch');
  assert.equal(inputClassOf(classifyInput('where is parseIntent defined?')), 'question');
  assert.equal(inputClassOf(classifyInput('undo')), 'command');
  assert.ok(classifyInput('undo').evidence.length > 0);
});

test('decide routes greetings and no-ops through the fast canned path', () => {
  resetHistory();
  resetPending();
  resetDialogue();
  const greeting = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: 'hi\n\n@1@' }], tools }, {});
  assert.equal(greeting.mode, 'text');
  assert.equal(greeting.meta.format, 'nl:ping');
  assert.equal(greeting.meta.intent, 'ping');
  assert.match(greeting.text, /^pong\./);
  assert.equal((greeting.meta.inputClass as any).status, 'proven');
  assert.equal((greeting.meta.inputClass as any).value.kind, 'greeting');
  assert.equal(greeting.meta.canned, true);
  assert.equal(greeting.meta.tokensMeaningful, false);
  assert.equal(greeting.meta.inTokens, 0);
  assert.equal(greeting.meta.outTokens, 0);
  assert.equal(greeting.meta.semantic, undefined, 'fast path must not build a semantic frame');

  const noop = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: '' }], tools }, {});
  assert.equal(noop.mode, 'text');
  assert.equal(noop.text, 'Symbolic');
  assert.equal((noop.meta.inputClass as any).value.kind, 'noop');
  assert.equal(noop.meta.canned, true);
});

test('greeting latency stays far below the old full pipeline on large context', () => {
  resetHistory();
  resetPending();
  resetDialogue();
  const big = (n: number) => Array.from({ length: n }, (_, i) => `line ${i} const value = compute(${i});`).join('\n');
  const messages: any[] = [];
  for (let f = 0; f < 55; f += 1) {
    const path = `src/module${f}.ts`;
    const oldS = big(30);
    const newS = oldS.replace('line 0', 'line 0 // changed');
    messages.push({ role: 'user', content: `--- a/${path}\n+++ b/${path}\n@@ -1,30 +1,30 @@\n-${oldS.split('\n').join('\n-')}\n+${newS.split('\n').join('\n+')}` });
    messages.push({ role: 'assistant', content: null, tool_calls: [{ id: `call_${f}`, type: 'function', function: { name: 'edit', arguments: JSON.stringify({ path, oldString: oldS, newString: newS }) } }] });
    messages.push({ role: 'tool', tool_call_id: `call_${f}`, content: `File edited successfully.\n${newS}` });
  }
  messages.push({ role: 'assistant', content: 'Applied 55 changes across 55 files.' });
  messages.push({ role: 'user', content: 'hi' });
  assert.ok(JSON.stringify(messages).length > 250_000);

  // Warm the module graph, then measure only the greeting turn.
  const warm = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: 'hi' }], tools }, {});
  assert.equal(warm.meta.canned, true);
  const times: number[] = [];
  let result = warm;
  for (let i = 0; i < 5; i += 1) {
    const t = performance.now();
    result = decide({ model: 'symbolic-edit', messages, tools }, {});
    times.push(performance.now() - t);
  }
  assert.equal(result.meta.canned, true);
  assert.match(result.text, /^pong\./);
  const median = times.slice().sort((a, b) => a - b)[2]!;
  assert.ok(median < 25, `greeting median ${median.toFixed(1)}ms exceeded the 25ms budget (before: ~262ms)`);
});
