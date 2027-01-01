// Dedicated title generation and context-free arithmetic fast path.
//
// - Harness title prompts (opencode's title agent) must produce a concise
//   derived session title, never "I didn't understand …".
// - Whole-message calculations need no conversation history or full token
//   accounting; they take the context-free fast path and report skip tokens.

import test from 'node:test';
import assert from 'node:assert/strict';
import { decide } from '../src/respond.js';
import { detectTitleRequest, buildConversationTitle } from '../src/title.js';
import { tokenLogText } from '../src/server.js';
import { resetDialogue } from '../src/dialogue.js';
import { resetPending } from '../src/pending.js';
import { resetHistory } from '../src/history.js';

const TITLE_SYSTEM = 'You are a title generator. You will be given a conversation and should generate a concise title for it.';

function reset(): void {
  resetDialogue();
  resetPending();
  resetHistory();
}

test('title request with a system title-agent prompt derives a title from the conversation', () => {
  reset();
  const diff = [
    '--- a/src/app.ts',
    '+++ b/src/app.ts',
    '@@ -1,2 +1,2 @@',
    '-const a = 1;',
    '+const a = 2;',
  ].join('\n');
  const r = decide({
    model: 'symbolic-edit',
    tools: [],
    messages: [
      { role: 'system', content: TITLE_SYSTEM },
      { role: 'user', content: diff },
    ],
  }, { sessionId: 'title-diff-test' });
  assert.equal(r.mode, 'text');
  assert.equal(r.meta.format, 'title');
  assert.equal(r.meta.intent, 'title');
  assert.equal(r.text, 'Edit src/app.ts');
  assert.doesNotMatch(r.text, /I didn't understand/i);
  assert.equal(r.meta.inTokens, 0);
  assert.equal(r.meta.outTokens, 0);
  assert.equal(r.meta.tokensMeaningful, false);
  assert.equal(r.meta.canned, true);
  assert.equal(tokenLogText(r.meta as any), 'in~skip out~skip');
  assert.equal(r.meta.titleSource, 'system');
});

test('a user title prompt with an embedded conversation is not answered as an unknown task', () => {
  reset();
  const r = decide({
    model: 'symbolic-edit',
    tools: [],
    messages: [{
      role: 'user',
      content: 'Generate a title for this conversation:\nUser: Fix the login bug\nAssistant: Working on it',
    }],
  }, { sessionId: 'title-embedded-test' });
  assert.equal(r.meta.format, 'title');
  assert.equal(r.text, 'Fix the login bug');
  assert.ok(r.text.length <= 48);
  assert.equal(r.text.includes('\n'), false);
  assert.doesNotMatch(r.text, /I didn't understand/i);

  // A title prompt with no conversation content gets a neutral title, never the
  // instruction text or a parse failure.
  reset();
  const empty = decide({
    model: 'symbolic-edit',
    tools: [],
    messages: [{ role: 'user', content: 'Generate a title for this conversation:' }],
  });
  assert.equal(empty.meta.format, 'title');
  assert.equal(empty.text, 'New session');
  assert.doesNotMatch(empty.text, /Generate a title|didn't understand/i);
});

test('ordinary title-like tasks are not hijacked as harness title requests', () => {
  assert.equal(detectTitleRequest([{ role: 'system', content: 'You are a helpful coding agent.' }]), null);
  assert.equal(detectTitleRequest([{ role: 'user', content: 'write a title for this page' }]), null);
  const r = decide({
    model: 'symbolic-edit',
    tools: [],
    messages: [
      { role: 'system', content: 'You are a helpful coding agent.' },
      { role: 'user', content: 'write a title for this page' },
    ],
  });
  assert.notEqual(r.meta.format, 'title');
  assert.equal(buildConversationTitle([{ role: 'user', content: 'Generate a title for this conversation:' }]), 'New session');
});

test('context-free arithmetic takes the fast path with skip token accounting even with huge history', () => {
  reset();
  const messages: Array<Record<string, any>> = [];
  for (let i = 0; i < 120; i += 1) {
    messages.push({
      role: i % 2 === 0 ? 'user' : 'assistant',
      content: `filler context ${i} ${'x'.repeat(120)}`,
    });
  }
  messages.push({ role: 'user', content: '2 + 3 * (4 - 1)' });
  assert.ok(JSON.stringify(messages).length > 16_000);

  const r = decide({ model: 'symbolic-edit', tools: [], messages }, { sessionId: 'calc-fast-test' });
  assert.equal(r.mode, 'text');
  assert.equal(r.meta.format, 'nl:calc');
  assert.equal(r.meta.intent, 'calc');
  assert.equal(r.text, '2 + 3 * (4 - 1) = 11');
  assert.equal(r.meta.inTokens, 0);
  assert.equal(r.meta.outTokens, 0);
  assert.equal(r.meta.cachedTokens, 0);
  assert.equal(r.meta.tokensMeaningful, false);
  assert.equal(r.meta.canned, true);
  assert.equal(tokenLogText(r.meta as any), 'in~skip out~skip');

  const fact = decide({ model: 'symbolic-edit', tools: [], messages: [{ role: 'user', content: '5!' }] });
  assert.equal(fact.meta.format, 'nl:calc');
  assert.equal(fact.text, '5! = 120');
  assert.equal(fact.meta.inTokens, 0);

  const wrapped = decide({ model: 'symbolic-edit', tools: [], messages: [{ role: 'user', content: "what's 15% of 200?" }] });
  assert.equal(wrapped.meta.format, 'nl:calc');
  assert.equal(wrapped.text, '15% * 200 = 30');
  assert.equal(wrapped.meta.inTokens, 0);
});

test('malformed arithmetic still gets a calc-specific fast error, while diffs and commands are untouched', () => {
  reset();
  const bad = decide({ model: 'symbolic-edit', tools: [], messages: [{ role: 'user', content: '5!+' }] });
  assert.equal(bad.meta.format, 'nl:calc-error');
  assert.equal(bad.meta.inTokens, 0);
  assert.match(bad.text, /Malformed arithmetic expression/);

  const diff = decide({
    model: 'symbolic-edit',
    tools: [{
      type: 'function',
      name: 'edit',
      parameters: { type: 'object', properties: { path: {}, oldString: {}, newString: {} } },
    }],
    messages: [{ role: 'user', content: '--- a/src/app.ts\n+++ b/src/app.ts\n@@ -1,2 +1,2 @@\n-const a = 1;\n+const a = 2;' }],
  });
  assert.equal(diff.meta.format, 'unified');
  assert.notEqual(diff.meta.canned, true);

  const run = decide({ model: 'symbolic-edit', tools: [], messages: [{ role: 'user', content: 'run 2+2' }] });
  assert.notEqual(run.meta.format, 'nl:calc');
});
