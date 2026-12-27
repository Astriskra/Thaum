// Direct (non-edit) tool outcomes: a failed read/list must be reported honestly,
// and a successful read-only call must not be described as "nothing needed an edit".

import test from 'node:test';
import assert from 'node:assert/strict';
import { decide } from '../src/respond.js';
import { resetPending } from '../src/pending.js';
import { resetDialogue } from '../src/dialogue.js';

const TOOLS = [
  {
    type: 'function',
    function: {
      name: 'read',
      parameters: { type: 'object', properties: { filePath: { type: 'string' } }, required: ['filePath'] },
    },
  },
  {
    type: 'function',
    function: {
      name: 'glob',
      parameters: { type: 'object', properties: { pattern: { type: 'string' }, path: { type: 'string' } }, required: ['pattern'] },
    },
  },
];

function callOf(id: string, name: string, args: Record<string, unknown>) {
  return {
    id,
    type: 'function',
    function: { name, arguments: JSON.stringify(args) },
  };
}

test('a structured EISDIR read failure is reported as a folder, not as a no-op', () => {
  resetPending();
  resetDialogue();
  const call = callOf('call_ls', 'read', { filePath: '.' });
  const result = decide({
    model: 'symbolic-edit',
    tools: TOOLS,
    messages: [
      { role: 'user', content: 'ls' },
      { role: 'assistant', content: null, tool_calls: [call] },
      {
        role: 'tool',
        tool_call_id: call.id,
        content: [{ type: 'text', text: 'EISDIR: illegal operation on a directory, read' }],
        is_error: true,
      },
    ],
  });
  assert.equal(result.mode, 'text');
  assert.match(result.text, /couldn't read/);
  assert.match(result.text, /folder, not a file/i);
  assert.match(result.text, /Nothing was edited/);
  assert.match(result.text, /ls/);
  assert.doesNotMatch(result.text, /Nothing in the last message needed an edit/);
  assert.doesNotMatch(result.text, /No changes were applied/);
});

test('a successful direct read reports the result above instead of no-edit filler', () => {
  resetPending();
  resetDialogue();
  const call = callOf('call_read', 'read', { filePath: 'src/a.ts' });
  const result = decide({
    model: 'symbolic-edit',
    tools: TOOLS,
    messages: [
      { role: 'user', content: 'read src/a.ts' },
      { role: 'assistant', content: null, tool_calls: [call] },
      {
        role: 'tool',
        tool_call_id: call.id,
        content: [{ type: 'text', text: 'const a = 1;' }],
      },
    ],
  });
  assert.equal(result.mode, 'text');
  assert.match(result.text, /I read `src\/a\.ts`/);
  assert.match(result.text, /result is in the tool output above/);
  assert.match(result.text, /Nothing was edited/);
  assert.doesNotMatch(result.text, /Nothing in the last message needed an edit/);
  assert.doesNotMatch(result.text, /No changes were applied/);
});
