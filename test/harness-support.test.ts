// Harness compatibility: Codex CLI, Claude Code, Gemini CLI and other
// OpenAI/Anthropic/Responses-compatible coding agents.

import test from 'node:test';
import assert from 'node:assert/strict';
import type { AddressInfo } from 'node:net';
import type { Server } from 'node:http';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  responsesToChat, chatToResponses, responsesSseFrames,
} from '../src/interop.js';
import { geminiToChat, chatToGemini, geminiSseChunks } from '../src/gemini.js';
import { decide } from '../src/respond.js';
import { planCalls, buildAskCalls } from '../src/tool-adapter.js';
import { compactionPromptKind, buildCompactionSummary } from '../src/compaction.js';
import { detectTitleRequest } from '../src/title.js';
import { detectHarnessFromHeaders, detectHarnessFromText, discoverModelSwitch } from '../src/harness.js';
import { createAppServer } from '../src/server.js';
import { resetDialogue } from '../src/dialogue.js';
import { resetPending } from '../src/pending.js';
import { resetHistory } from '../src/history.js';

const DIFF = [
  '--- a/src/app.js',
  '+++ b/src/app.js',
  '@@ -1,2 +1,2 @@',
  ' const a = 1;',
  '-const b = 2;',
  '+const b = 3;',
].join('\n');

function reset(): void {
  resetDialogue();
  resetPending();
  resetHistory();
}

const CODEX_TOOLS = [
  {
    type: 'custom',
    name: 'apply_patch',
    description: 'Use the apply_patch tool to edit files. This is a FREEFORM tool.',
  },
  {
    type: 'function',
    name: 'shell',
    description: 'Runs a shell command.',
    parameters: {
      type: 'object',
      properties: {
        command: { type: 'array', items: { type: 'string' } },
        workdir: { type: 'string' },
      },
      required: ['command'],
    },
  },
];

const CLAUDE_TOOLS = [
  {
    name: 'Read',
    description: 'Read a file',
    input_schema: {
      type: 'object',
      properties: { file_path: { type: 'string' }, offset: { type: 'number' }, limit: { type: 'number' } },
      required: ['file_path'],
    },
  },
  {
    name: 'Edit',
    description: 'Edit a file',
    input_schema: {
      type: 'object',
      properties: {
        file_path: { type: 'string' }, old_string: { type: 'string' },
        new_string: { type: 'string' }, replace_all: { type: 'boolean' },
      },
      required: ['file_path', 'old_string', 'new_string'],
    },
  },
  {
    name: 'Write',
    description: 'Write a file',
    input_schema: {
      type: 'object',
      properties: { file_path: { type: 'string' }, content: { type: 'string' } },
      required: ['file_path', 'content'],
    },
  },
  {
    name: 'Bash',
    description: 'Run a command',
    input_schema: {
      type: 'object',
      properties: { command: { type: 'string' }, description: { type: 'string' } },
      required: ['command'],
    },
  },
  {
    name: 'WebFetch',
    description: 'Fetch a URL',
    input_schema: {
      type: 'object',
      properties: { url: { type: 'string' }, prompt: { type: 'string' } },
      required: ['url', 'prompt'],
    },
  },
  {
    name: 'AskUserQuestion',
    description: 'Ask the user',
    input_schema: {
      type: 'object',
      properties: {
        questions: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              question: { type: 'string' },
              header: { type: 'string' },
              multiSelect: { type: 'boolean' },
              options: {
                type: 'array',
                items: {
                  type: 'object',
                  properties: { label: { type: 'string' }, description: { type: 'string' } },
                },
              },
            },
            required: ['question', 'header', 'options'],
          },
        },
      },
      required: ['questions'],
    },
  },
];

test('Codex CLI: custom apply_patch, shell argv and custom_tool_call streaming', () => {
  reset();
  const codexBody = {
    model: 'symbolic-edit',
    instructions: 'You are a coding agent running in the Codex CLI, a terminal-based coding assistant.',
    input: [
      { role: 'user', content: '<environment_context><cwd>D:/work/app</cwd></environment_context>' },
      { role: 'user', content: [{ type: 'input_text', text: DIFF }] },
    ],
    tools: CODEX_TOOLS,
    tool_choice: 'auto',
  };
  const chat = responsesToChat(codexBody);
  assert.equal(chat.messages[0].role, 'system');
  assert.equal(chat.tools.some((t: any) => t.function.name === 'apply_patch'), true);
  assert.equal(chat.tools.some((t: any) => t.function.name === 'shell'), true);
  const result = decide(chat);
  const response = chatToResponses(result, codexBody);
  const custom = response.output.find((item: any) => item.type === 'custom_tool_call');
  assert.ok(custom, 'apply_patch is emitted as a custom_tool_call');
  assert.equal(custom.name, 'apply_patch');
  assert.equal(custom.input.includes('*** Begin Patch'), true);
  const frames = responsesSseFrames(response);
  const names = frames.map((f: any) => f[0]);
  assert.ok(names.includes('response.custom_tool_call_input.delta'));
  assert.ok(names.includes('response.custom_tool_call_input.done'));
  assert.ok(names.includes('response.output_item.done'));

  const shellBody = {
    model: 'symbolic-edit',
    input: [{ role: 'user', content: 'run npm test' }],
    tools: [CODEX_TOOLS[1]],
  };
  const shell = decide(responsesToChat(shellBody));
  assert.equal(shell.toolCalls[0]!.name, 'shell');
  assert.deepEqual(shell.toolCalls[0]!.args.command, ['npm', 'test']);
});

test('Codex CLI: custom_tool_call history and local_shell items translate into chat history', () => {
  const chat = responsesToChat({
    model: 'symbolic-edit',
    input: [
      { type: 'custom_tool_call', call_id: 'c1', name: 'apply_patch', input: '*** Begin Patch\n*** End Patch' },
      { type: 'custom_tool_call_output', call_id: 'c1', output: 'ok' },
      { type: 'local_shell_call', call_id: 'c2', action: { command: ['ls', '-la'], working_directory: '/tmp' } },
      { type: 'local_shell_call_output', call_id: 'c2', output: 'README.md' },
      { role: 'developer', content: [{ type: 'input_text', text: 'developer note' }] },
      { role: 'user', content: 'next' },
    ],
  });
  assert.equal(chat.messages[0].tool_calls[0].function.name, 'apply_patch');
  assert.equal(chat.messages[1].role, 'tool');
  assert.equal(chat.messages[2].tool_calls[0].function.name, 'shell');
  assert.equal(chat.messages[3].role, 'tool');
  assert.equal(chat.messages[4].role, 'system');
  assert.equal(chat.messages[5].role, 'user');
});

test('Claude Code: Anthropic tools, AskUserQuestion, WebFetch and title JSON', () => {
  reset();
  const result = decide({
    model: 'claude-x',
    messages: [{ role: 'user', content: DIFF }],
    tools: CLAUDE_TOOLS.map((t: any) => ({ ...t, type: 'tool' })),
  });
  assert.equal(result.toolCalls[0]!.name, 'Edit');
  assert.equal(result.toolCalls[0]!.args.file_path, 'src/app.js');

  const wf = decide({
    model: 'claude-x',
    messages: [{ role: 'user', content: 'fetch https://example.com' }],
    tools: CLAUDE_TOOLS,
  });
  assert.equal(wf.toolCalls[0]!.name, 'WebFetch');
  assert.equal(wf.toolCalls[0]!.args.url, 'https://example.com');
  assert.ok(String(wf.toolCalls[0]!.args.prompt).length > 0);

  const ask = buildAskCalls([{
    kind: 'file', header: 'Target', question: 'Which file?', multiple: true,
    options: [{ label: 'a.ts', description: 'first' }, { label: 'b.ts', description: 'second' }],
  }], CLAUDE_TOOLS);
  assert.equal(ask.length, 1);
  assert.equal(ask[0]!.name, 'AskUserQuestion');
  assert.equal((ask[0]!.args.questions as any[])[0].multiSelect, true);

  const titleMessages = [
    {
      role: 'system',
      content: 'Generate a concise, sentence-case title (3-7 words) that captures the main topic or goal of this session. Return JSON with a single "title" field.',
    },
    { role: 'user', content: 'Fix login button on mobile' },
  ];
  assert.equal(detectTitleRequest(titleMessages)?.format, 'json');
  const title = decide({ model: 'claude-x', messages: titleMessages });
  assert.equal(title.meta.format, 'title');
  assert.deepEqual(JSON.parse(title.text), { title: 'Fix login button on mobile' });

  const compact = 'Your task is to create a detailed summary of the conversation so far, paying close attention to the user\'s explicit requests.';
  assert.equal(compactionPromptKind(compact), 'claude');
  const summary = buildCompactionSummary([{ role: 'user', content: 'Fix login bug' }], 'claude');
  assert.match(summary, /<analysis>[\s\S]*<\/analysis>/);
  assert.match(summary, /<summary>[\s\S]*## Objective[\s\S]*<\/summary>/);
});

test('Gemini CLI: native generateContent conversion, tool call pairing and 1:1 usage', () => {
  const diffTools = [{
    functionDeclarations: [{
      name: 'replace',
      description: 'Replace text in a file',
      parameters: {
        type: 'object',
        properties: {
          file_path: { type: 'string' },
          old_string: { type: 'string' },
          new_string: { type: 'string' },
          expected_replacements: { type: 'integer' },
        },
        required: ['file_path', 'old_string', 'new_string', 'expected_replacements'],
      },
    }],
  }];
  const chat = geminiToChat({
    systemInstruction: { parts: [{ text: 'You are Gemini CLI.' }] },
    contents: [{ role: 'user', parts: [{ text: DIFF }] }],
    tools: diffTools,
  }, 'gemini-2.5-pro');
  assert.equal(chat.messages[0].role, 'system');
  assert.equal(chat.tools[0].function.name, 'replace');
  const result = decide(chat);
  assert.equal(result.toolCalls[0]!.name, 'replace');
  assert.equal(result.toolCalls[0]!.args.expected_replacements, 1);
  const response = chatToGemini(result, {}, {}, 'gemini-2.5-pro');
  const part = response.candidates[0].content.parts.find((p: any) => p.functionCall);
  assert.equal(part.functionCall.name, 'replace');
  assert.equal(part.functionCall.args.file_path, 'src/app.js');
  assert.equal(response.usageMetadata.totalTokenCount,
    response.usageMetadata.promptTokenCount + response.usageMetadata.candidatesTokenCount);
  assert.ok(geminiSseChunks(response).length >= 1);

  const history = geminiToChat({
    contents: [
      { role: 'model', parts: [{ functionCall: { name: 'read_file', args: { file_path: 'a.ts' } } }] },
      { role: 'user', parts: [{ functionResponse: { name: 'read_file', response: { output: 'file bytes' } } }] },
    ],
  });
  assert.equal(history.messages[0].tool_calls[0].function.name, 'read_file');
  assert.equal(history.messages[1].role, 'tool');
  assert.equal(history.messages[1].content, 'file bytes');
});

test('Cline, Cursor, Continue and Gemini tool aliases map to native schemas', () => {
  const clineTools = [
    { type: 'function', name: 'replace_in_file', parameters: { type: 'object', properties: { path: { type: 'string' }, diff: { type: 'string' } }, required: ['path', 'diff'] } },
    { type: 'function', name: 'write_to_file', parameters: { type: 'object', properties: { path: { type: 'string' }, content: { type: 'string' } }, required: ['path', 'content'] } },
    { type: 'function', name: 'delete_file', parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] } },
  ];
  const plan = planCalls([{
    kind: 'update', path: 'src/app.js', hunks: [{
      changes: [
        { type: 'ctx', text: 'const a = 1;' },
        { type: 'del', text: 'const b = 2;' },
        { type: 'add', text: 'const b = 3;' },
      ],
      header: null, startOld: null, startNew: null,
    }],
  }], clineTools);
  assert.equal(plan.calls[0]!.name, 'replace_in_file');
  assert.match(String(plan.calls[0]!.args.diff), /^<<<<<<< SEARCH/);
  assert.match(String(plan.calls[0]!.args.diff), />{7} REPLACE$/);

  const deletePlan = planCalls([{ kind: 'delete', path: 'old.ts' }], clineTools);
  assert.equal(deletePlan.calls[0]!.name, 'delete_file');

  const geminiTools = [
    { type: 'function', name: 'write_file', parameters: { type: 'object', properties: { file_path: { type: 'string' }, content: { type: 'string' } }, required: ['file_path', 'content'] } },
    { type: 'function', name: 'grep_search', parameters: { type: 'object', properties: { pattern: { type: 'string' }, dir_path: { type: 'string' } }, required: ['pattern'] } },
    { type: 'function', name: 'google_web_search', parameters: { type: 'object', properties: { query: { type: 'string' } }, required: ['query'] } },
  ];
  const writePlan = planCalls([{ kind: 'add', path: 'new.ts', content: 'export {};' }], geminiTools);
  assert.equal(writePlan.calls[0]!.name, 'write_file');
  assert.equal(writePlan.calls[0]!.args.file_path, 'new.ts');
  const cursorTools = [
    { type: 'function', name: 'run_terminal_cmd', parameters: { type: 'object', properties: { command: { type: 'string' } }, required: ['command'] } },
    { type: 'function', name: 'glob', parameters: { type: 'object', properties: { pattern: { type: 'string' }, dir_path: { type: 'string' } }, required: ['pattern'] } },
  ];
  const run = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: 'run npm test' }], tools: cursorTools });
  assert.equal(run.toolCalls[0]!.name, 'run_terminal_cmd');
});

test('harness detection and discovery cover Codex and additional CLIs', () => {
  assert.equal(detectHarnessFromHeaders({ originator: 'codex_exec', 'user-agent': 'codex_cli_rs/0.1' })?.id, 'codex');
  assert.equal(detectHarnessFromHeaders({ 'user-agent': 'claude-cli/2.0' })?.id, 'claude-code');
  assert.equal(detectHarnessFromHeaders({ 'user-agent': 'gemini-cli/0.1' })?.id, 'gemini-cli');
  assert.equal(detectHarnessFromHeaders({ 'user-agent': 'cursor-agent/1.0' })?.id, 'cursor');
  assert.equal(detectHarnessFromHeaders({ 'user-agent': 'cline/3.0' })?.id, 'cline');
  assert.equal(detectHarnessFromHeaders({ 'user-agent': 'aider/0.1' })?.id, 'aider');
  assert.equal(detectHarnessFromText('You are Claude Code, Anthropic\'s official CLI.')?.id, 'claude-code');
  assert.equal(detectHarnessFromText('You are a coding agent running in the Codex CLI, a terminal-based coding assistant.')?.id, 'codex');
  assert.equal(detectHarnessFromText('You are Gemini CLI.')?.id, 'gemini-cli');
  assert.equal(detectHarnessFromText('You are Cline, a coding assistant.')?.id, 'cline');
  assert.equal(detectHarnessFromText('You are Aider.')?.id, 'aider');
  assert.equal(detectHarnessFromText('You are Goose.')?.id, 'goose');
  assert.equal(detectHarnessFromText('You are Qwen Code.')?.id, 'qwen-code');
  assert.equal(discoverModelSwitch({ headers: { originator: 'codex_exec' } }).harness.id, 'codex');

  const home = mkdtempSync(join(tmpdir(), 'thaum-harness-'));
  try {
    mkdirSync(join(home, '.gemini'), { recursive: true });
    writeFileSync(join(home, '.gemini', 'settings.json'), JSON.stringify({ model: 'gemini-2.5-pro' }));
    const info = discoverModelSwitch({ home });
    assert.equal(info.harness.id, 'gemini-cli');
    assert.equal(info.models[0]?.id, 'gemini-2.5-pro');
    mkdirSync(join(home, '.aider'), { recursive: true });
    writeFileSync(join(home, '.aider.conf.yml'), 'model: openai/gpt-5\n');
    const aider = discoverModelSwitch({ home });
    assert.equal(aider.harness.id, 'aider');
    assert.ok(aider.models.some((m) => m.id === 'gpt-5'));
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test('Codex, Claude Code and Gemini HTTP routes work end-to-end', async () => {
  reset();
  const server: Server = createAppServer({ log: false, port: 0, host: '127.0.0.1' });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  try {
    const { port } = server.address() as AddressInfo;
    const base = `http://127.0.0.1:${port}`;
    // Codex Responses endpoint.
    const codexRes = await fetch(`${base}/v1/responses`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'user-agent': 'codex_cli_rs/0.1', originator: 'codex_exec' },
      body: JSON.stringify({
        model: 'symbolic-edit',
        instructions: 'You are a coding agent running in the Codex CLI, a terminal-based coding assistant.',
        input: [{ role: 'user', content: [{ type: 'input_text', text: DIFF }] }],
        tools: CODEX_TOOLS,
      }),
    });
    assert.equal(codexRes.status, 200);
    assert.equal(codexRes.headers.get('x-symbolic-harness'), 'codex');
    const codex = await codexRes.json() as any;
    assert.equal(codex.output.some((o: any) => o.type === 'custom_tool_call' && o.name === 'apply_patch'), true);

    // Claude Code count_tokens + Messages endpoint.
    const countRes = await fetch(`${base}/v1/messages/count_tokens`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'claude-x', system: 'You are Claude Code.', messages: [{ role: 'user', content: 'hello' }], tools: CLAUDE_TOOLS }),
    });
    assert.equal(countRes.status, 200);
    const counts = await countRes.json() as any;
    assert.ok(counts.input_tokens > 0);
    const claudeRes = await fetch(`${base}/v1/messages`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'user-agent': 'claude-cli/2.0' },
      body: JSON.stringify({ model: 'claude-x', max_tokens: 100, system: [{ type: 'text', text: 'You are Claude Code.' }], messages: [{ role: 'user', content: DIFF }], tools: CLAUDE_TOOLS }),
    });
    assert.equal(claudeRes.status, 200);
    assert.equal(claudeRes.headers.get('x-symbolic-harness'), 'claude-code');
    const claude = await claudeRes.json() as any;
    assert.equal(claude.content.some((b: any) => b.type === 'tool_use' && b.name === 'Edit'), true);

    // Gemini native endpoint.
    const geminiBody = {
      systemInstruction: { parts: [{ text: 'You are Gemini CLI.' }] },
      contents: [{ role: 'user', parts: [{ text: DIFF }] }],
      tools: [{
        functionDeclarations: [{
          name: 'replace',
          description: 'replace',
          parameters: {
            type: 'object',
            properties: { file_path: { type: 'string' }, old_string: { type: 'string' }, new_string: { type: 'string' }, expected_replacements: { type: 'integer' } },
            required: ['file_path', 'old_string', 'new_string', 'expected_replacements'],
          },
        }],
      }],
    };
    const geminiRes = await fetch(`${base}/v1beta/models/gemini-2.5-pro:generateContent`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'user-agent': 'gemini-cli/0.1' },
      body: JSON.stringify(geminiBody),
    });
    assert.equal(geminiRes.status, 200);
    const gemini = await geminiRes.json() as any;
    assert.equal(gemini.candidates[0].content.parts.some((p: any) => p.functionCall?.name === 'replace'), true);
    assert.equal(geminiRes.headers.get('x-symbolic-harness'), 'gemini-cli');

    const streamRes = await fetch(`${base}/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(geminiBody),
    });
    assert.equal(streamRes.status, 200);
    const streamText = await streamRes.text();
    assert.match(streamText, /^data: \{/);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});
