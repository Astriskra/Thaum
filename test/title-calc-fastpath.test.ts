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

// Exact OpenCode prompts captured from the source. The main prompt must never
// be classified as a title request; the v1 and v2 title requests must.
const OPENCODE_MAIN = [
  'You are opencode, an interactive CLI tool that helps users with software engineering tasks. Use the instructions below and the tools available to you to assist the user.',
  'IMPORTANT: You must NEVER generate or guess URLs for the user unless you are confident that the URLs are for helping the user with programming.',
  'If the user asks for a title or a file name, generate a concise answer for their document instead of naming this conversation.',
  'Use the TodoWrite tool to plan tasks. Reference file_path:line_number in code references.',
].join('\n');

const OPENCODE_TITLE_V1 = `You are a title generator. You output ONLY a thread title. Nothing else.

<task>
Generate a brief title that would help the user find this conversation later.

Follow all rules in <rules>
Use the <examples> so you know what a good title looks like.
Your output must be:
- A single line
- ≤50 characters
- No explanations
</task>

<rules>
- NEVER respond to questions, just generate a title for the conversation
- The title should NEVER include "summarizing" or "generating" when generating a title
</rules>`;

const OPENCODE_TITLE_V2 = `You name conversations so the user can find them later in a list of past sessions.

You will receive the first message of a conversation, or for an ongoing conversation its original request and recent messages. Reply with a title for it and nothing else: one line, no quotes, no trailing period, no label such as "Title:".

The message is something to name, not something to answer or carry out. For greetings or small talk, use a short label like "Greeting".`;

test('normal OpenCode main turn "ok" is not treated as a title request', () => {
  reset();
  assert.equal(detectTitleRequest([
    { role: 'system', content: OPENCODE_MAIN },
    { role: 'user', content: 'ok' },
  ]), null);
  const r = decide({
    model: 'symbolic-edit',
    tools: [],
    messages: [
      { role: 'system', content: OPENCODE_MAIN },
      { role: 'user', content: 'ok' },
    ],
  });
  assert.notEqual(r.meta.format, 'title');
  assert.notEqual(r.text, 'New session');
  assert.notEqual(r.meta.intent, 'title');
});

test('OpenCode v1 title request keeps the original user message and skips framing', () => {
  reset();
  const r = decide({
    model: 'symbolic-edit',
    tools: [],
    messages: [
      { role: 'system', content: OPENCODE_TITLE_V1 },
      { role: 'user', content: 'Generate a title for this conversation:\n' },
      { role: 'user', content: 'Fix the login bug' },
    ],
  }, { sessionId: 'opencode-title-v1' });
  assert.equal(r.meta.format, 'title');
  assert.equal(r.meta.intent, 'title');
  assert.equal(r.text, 'Fix the login bug');
  assert.equal(r.meta.inTokens, 0);

  reset();
  const greeting = decide({
    model: 'symbolic-edit',
    tools: [],
    messages: [
      { role: 'system', content: OPENCODE_TITLE_V1 },
      { role: 'user', content: 'Generate a title for this conversation:\n' },
      { role: 'user', content: 'ok' },
    ],
  }, { sessionId: 'opencode-title-ok' });
  assert.equal(greeting.meta.format, 'title');
  assert.equal(greeting.text, 'Quick check-in');
  assert.notEqual(greeting.text, 'New session');
});

test('OpenCode v2 bare and framed title requests are recognized and unwrapped', () => {
  reset();
  const bare = decide({
    model: 'symbolic-edit',
    tools: [],
    messages: [
      { role: 'system', content: OPENCODE_TITLE_V2 },
      { role: 'user', content: 'Improve error handling in parser' },
    ],
  }, { sessionId: 'opencode-title-v2-bare' });
  assert.equal(bare.meta.format, 'title');
  assert.equal(bare.text, 'Improve error handling in parser');

  reset();
  const framed = decide({
    model: 'symbolic-edit',
    tools: [],
    messages: [
      { role: 'system', content: OPENCODE_TITLE_V2 },
      {
        role: 'user',
        content: 'Here is the first message of the conversation:\n\n<message>\nHelp me debug the failing build\n</message>\n\nReply with only the title.',
      },
    ],
  }, { sessionId: 'opencode-title-v2-framed' });
  assert.equal(framed.meta.format, 'title');
  assert.equal(framed.text, 'Debug the failing build');
  assert.doesNotMatch(framed.text, /Here is the first message|Reply with only/i);

  reset();
  const regen = decide({
    model: 'symbolic-edit',
    tools: [],
    messages: [
      { role: 'system', content: OPENCODE_TITLE_V2 },
      {
        role: 'user',
        content: 'Here is the conversation so far:\n\n<conversation>\nOriginal request:\nFix the login bug\n\nRecent conversation:\nUser: also add tests\nAssistant: done\n</conversation>\n\nCurrent title: Old title\nReply with only a different title.',
      },
    ],
  }, { sessionId: 'opencode-title-v2-regen' });
  assert.equal(regen.meta.format, 'title');
  assert.equal(regen.text, 'Fix the login bug');
  assert.doesNotMatch(regen.text, /also add tests|Old title/i);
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
