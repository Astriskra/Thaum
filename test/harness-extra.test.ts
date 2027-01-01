// Additional harness profiles: Oh My Pi (omp), CodeArts Agent CLI, Muse Code,
// Kimi Code and ZCode.

import test from 'node:test';
import assert from 'node:assert/strict';
import type { AddressInfo } from 'node:net';
import type { Server } from 'node:http';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  detectHarnessFromHeaders, detectHarnessFromText, discoverModelSwitch,
} from '../src/harness.js';
import { decide } from '../src/respond.js';
import { classifyToolName, planCalls, buildAskCalls } from '../src/tool-adapter.js';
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

const OMP_TOOLS = [
  { type: 'function', function: { name: 'read', parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] } } },
  { type: 'function', function: { name: 'edit', parameters: { type: 'object', properties: { path: { type: 'string' }, oldString: { type: 'string' }, newString: { type: 'string' } }, required: ['path', 'oldString', 'newString'] } } },
  { type: 'function', function: { name: 'write', parameters: { type: 'object', properties: { path: { type: 'string' }, content: { type: 'string' } }, required: ['path', 'content'] } } },
  { type: 'function', function: { name: 'bash', parameters: { type: 'object', properties: { command: { type: 'string' } }, required: ['command'] } } },
  { type: 'function', function: { name: 'glob', parameters: { type: 'object', properties: { pattern: { type: 'string' } }, required: ['pattern'] } } },
  { type: 'function', function: { name: 'grep', parameters: { type: 'object', properties: { pattern: { type: 'string' } }, required: ['pattern'] } } },
  { type: 'function', function: { name: 'web_search', parameters: { type: 'object', properties: { query: { type: 'string' } }, required: ['query'] } } },
  { type: 'function', function: { name: 'ask', parameters: { type: 'object', properties: { questions: { type: 'array', items: { type: 'object', properties: { question: { type: 'string' }, options: { type: 'array', items: { type: 'string' } } } } } }, required: ['questions'] } } },
];

const CODEARTS_TOOLS = [
  { type: 'function', name: 'read', parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] } },
  { type: 'function', name: 'edit', parameters: { type: 'object', properties: { file_path: { type: 'string' }, old_string: { type: 'string' }, new_string: { type: 'string' } }, required: ['file_path', 'old_string', 'new_string'] } },
  { type: 'function', name: 'write', parameters: { type: 'object', properties: { file_path: { type: 'string' }, content: { type: 'string' } }, required: ['file_path', 'content'] } },
  { type: 'function', name: 'bash', parameters: { type: 'object', properties: { command: { type: 'string' } }, required: ['command'] } },
  { type: 'function', name: 'glob', parameters: { type: 'object', properties: { pattern: { type: 'string' } }, required: ['pattern'] } },
  { type: 'function', name: 'grep', parameters: { type: 'object', properties: { pattern: { type: 'string' } }, required: ['pattern'] } },
  { type: 'function', name: 'webfetch', parameters: { type: 'object', properties: { url: { type: 'string' } }, required: ['url'] } },
  { type: 'function', name: 'question', parameters: { type: 'object', properties: { question: { type: 'string' }, options: { type: 'array', items: { type: 'string' } } }, required: ['question'] } },
];

const KIMI_TOOLS = [
  { type: 'function', name: 'Read', parameters: { type: 'object', properties: { file_path: { type: 'string' } }, required: ['file_path'] } },
  { type: 'function', name: 'WriteFile', parameters: { type: 'object', properties: { file_path: { type: 'string' }, content: { type: 'string' } }, required: ['file_path', 'content'] } },
  { type: 'function', name: 'StrReplaceFile', parameters: { type: 'object', properties: { file_path: { type: 'string' }, old_string: { type: 'string' }, new_string: { type: 'string' } }, required: ['file_path', 'old_string', 'new_string'] } },
  { type: 'function', name: 'Shell', parameters: { type: 'object', properties: { command: { type: 'string' } }, required: ['command'] } },
  { type: 'function', name: 'Glob', parameters: { type: 'object', properties: { pattern: { type: 'string' } }, required: ['pattern'] } },
  { type: 'function', name: 'Grep', parameters: { type: 'object', properties: { pattern: { type: 'string' } }, required: ['pattern'] } },
  { type: 'function', name: 'WebSearch', parameters: { type: 'object', properties: { query: { type: 'string' } }, required: ['query'] } },
  { type: 'function', name: 'FetchURL', parameters: { type: 'object', properties: { url: { type: 'string' } }, required: ['url'] } },
];

const ZCODE_TOOLS = [
  { type: 'function', name: 'Read', parameters: { type: 'object', properties: { file_path: { type: 'string' } }, required: ['file_path'] } },
  { type: 'function', name: 'Write', parameters: { type: 'object', properties: { file_path: { type: 'string' }, content: { type: 'string' } }, required: ['file_path', 'content'] } },
  { type: 'function', name: 'Edit', parameters: { type: 'object', properties: { file_path: { type: 'string' }, old_string: { type: 'string' }, new_string: { type: 'string' }, replace_all: { type: 'boolean' } }, required: ['file_path', 'old_string', 'new_string'] } },
  { type: 'function', name: 'Bash', parameters: { type: 'object', properties: { command: { type: 'string' } }, required: ['command'] } },
  { type: 'function', name: 'Glob', parameters: { type: 'object', properties: { pattern: { type: 'string' } }, required: ['pattern'] } },
  { type: 'function', name: 'Grep', parameters: { type: 'object', properties: { pattern: { type: 'string' } }, required: ['pattern'] } },
  { type: 'function', name: 'WebFetch', parameters: { type: 'object', properties: { url: { type: 'string' }, prompt: { type: 'string' } }, required: ['url', 'prompt'] } },
  { type: 'function', name: 'WebSearch', parameters: { type: 'object', properties: { query: { type: 'string' } }, required: ['query'] } },
  { type: 'function', name: 'TodoWrite', parameters: { type: 'object', properties: { todos: { type: 'array', items: { type: 'object' } } }, required: ['todos'] } },
  { type: 'function', name: 'TodoRead', parameters: { type: 'object', properties: {} } },
  {
    type: 'function', name: 'AskUserQuestion',
    parameters: {
      type: 'object',
      properties: {
        questions: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              question: { type: 'string' }, header: { type: 'string' }, multiSelect: { type: 'boolean' },
              options: { type: 'array', items: { type: 'object', properties: { label: { type: 'string' }, description: { type: 'string' } } } },
            },
            required: ['question', 'header', 'options', 'multiSelect'],
          },
        },
      },
      required: ['questions'],
    },
  },
];

test('Oh My Pi (omp) detection, YAML provider config and tool mapping', () => {
  reset();
  assert.equal(detectHarnessFromHeaders({ 'user-agent': 'omp/1.2.3' })?.id, 'oh-my-pi');
  assert.equal(detectHarnessFromText("You are omp's trusted coding assistant.")?.id, 'oh-my-pi');
  assert.equal(detectHarnessFromText('You are Oh My Pi (omp), a coding agent.')?.id, 'oh-my-pi');

  const home = mkdtempSync(join(tmpdir(), 'thaum-omp-'));
  try {
    mkdirSync(join(home, '.omp', 'agent'), { recursive: true });
    writeFileSync(join(home, '.omp', 'agent', 'models.yml'), [
      'model: local/qwen-coder',
      'providers:',
      '  local:',
      '    baseUrl: http://127.0.0.1:44088/v1',
      '    api: openai-completions',
      '    auth: none',
      '    models:',
      '      - id: qwen-coder',
      '      - id: other-model',
    ].join('\n'));
    const info = discoverModelSwitch({ home, headers: { 'user-agent': 'omp/1.2.3' } });
    assert.equal(info.harness.id, 'oh-my-pi');
    const qwen = info.models.find((m) => m.id === 'qwen-coder');
    assert.ok(qwen);
    assert.equal(qwen.symbolic, true, 'the provider baseUrl marks the symbolic model');
    assert.ok(info.models.some((m) => m.id === 'other-model'));
  } finally {
    rmSync(home, { recursive: true, force: true });
  }

  const result = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: DIFF }], tools: OMP_TOOLS });
  assert.equal(result.toolCalls[0]!.name, 'edit');
  assert.equal(result.toolCalls[0]!.args.oldString, 'const a = 1;\nconst b = 2;');
  const search = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: 'grep for TODO' }], tools: OMP_TOOLS });
  assert.equal(search.toolCalls[0]!.name, 'grep');
  const ask = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: 'run npm test' }], tools: OMP_TOOLS });
  assert.equal(ask.toolCalls[0]!.name, 'bash');
});

test('CodeArts Agent CLI detection, custom provider config and tool mapping', () => {
  reset();
  assert.equal(detectHarnessFromHeaders({ 'user-agent': 'codearts/26.11.200' })?.id, 'codearts');
  assert.equal(detectHarnessFromHeaders({ 'x-ot-client-version': '26.11.200' })?.id, 'codearts');
  assert.equal(detectHarnessFromText('You are CodeArts Agent CLI, a coding assistant.')?.id, 'codearts');

  const home = mkdtempSync(join(tmpdir(), 'thaum-codearts-'));
  try {
    mkdirSync(join(home, '.codeartsdoer'), { recursive: true });
    writeFileSync(join(home, '.codeartsdoer', 'codearts_cli.json'), JSON.stringify({
      provider: {
        local: {
          name: 'Local Symbolic',
          npm: '@ai-sdk/openai-compatible',
          api: 'https://example.invalid/v1',
          options: { apiKey: 'secret-not-printed', baseURL: 'http://127.0.0.1:44088/v1' },
          models: {
            'my-model': { id: 'my-model', name: 'My Model', tool_call: true },
          },
        },
      },
    }));
    const info = discoverModelSwitch({ home, headers: { 'user-agent': 'codearts/26.11.200' } });
    assert.equal(info.harness.id, 'codearts');
    const model = info.models.find((m) => m.id === 'my-model');
    assert.ok(model);
    assert.equal(model.symbolic, true);
    assert.equal(JSON.stringify(info).includes('secret-not-printed'), false);
  } finally {
    rmSync(home, { recursive: true, force: true });
  }

  const result = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: DIFF }], tools: CODEARTS_TOOLS });
  assert.equal(result.toolCalls[0]!.name, 'edit');
  assert.equal(result.toolCalls[0]!.args.file_path, 'src/app.js');
  const fetch = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: 'fetch https://example.com' }], tools: CODEARTS_TOOLS });
  assert.equal(fetch.toolCalls[0]!.name, 'webfetch');
});

test('Muse Code detection, settings endpoint and standard tool mapping', () => {
  reset();
  assert.equal(detectHarnessFromHeaders({ 'user-agent': 'Muse/1.0.1' })?.id, 'muse-code');
  assert.equal(detectHarnessFromText('You are Muse Code, a coding agent for the terminal.')?.id, 'muse-code');

  const home = mkdtempSync(join(tmpdir(), 'thaum-muse-'));
  try {
    mkdirSync(join(home, '.config', 'muse'), { recursive: true });
    writeFileSync(join(home, '.config', 'muse', 'settings.json'), JSON.stringify({
      schema_version: 1,
      provider: 'meta',
      model: 'muse-spark-1.3',
      endpoint_transport: { base_url: 'http://127.0.0.1:44088/v1', auth: 'bearer' },
    }));
    const info = discoverModelSwitch({ home, headers: { 'user-agent': 'Muse/1.0.1' } });
    assert.equal(info.harness.id, 'muse-code');
    const model = info.models.find((m) => m.id === 'muse-spark-1.3');
    assert.ok(model);
    assert.equal(model.symbolic, true);
  } finally {
    rmSync(home, { recursive: true, force: true });
  }

  const result = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: DIFF }], tools: ZCODE_TOOLS });
  assert.equal(result.toolCalls[0]!.name, 'Edit');
});

test('Kimi Code detection, TOML models and tool aliases', () => {
  reset();
  assert.equal(detectHarnessFromHeaders({ 'user-agent': 'kimi-code/2.4.1' })?.id, 'kimi-code');
  assert.equal(detectHarnessFromText("You are Kimi Code CLI, an interactive general AI agent running on a user's computer.")?.id, 'kimi-code');
  assert.equal(classifyToolName('StrReplaceFile'), 'edit');
  assert.equal(classifyToolName('WriteFile'), 'write');
  assert.equal(classifyToolName('FetchURL'), 'webfetch');
  assert.equal(classifyToolName('WebSearch'), 'websearch');

  const home = mkdtempSync(join(tmpdir(), 'thaum-kimi-'));
  try {
    mkdirSync(join(home, '.kimi-code'), { recursive: true });
    writeFileSync(join(home, '.kimi-code', 'config.toml'), [
      'default_model = "kimi-code/k3"',
      '[models."kimi-code/k3"]',
      'provider = "kimi"',
      'model = "k3"',
      'base_url = "http://127.0.0.1:44088/v1"',
    ].join('\n'));
    const info = discoverModelSwitch({ home, headers: { 'user-agent': 'kimi-code/2.4.1' } });
    assert.equal(info.harness.id, 'kimi-code');
    assert.ok(info.models.some((m) => m.id === 'k3' || m.id === 'kimi-code/k3'));
    assert.ok(info.models.some((m) => m.symbolic));
  } finally {
    rmSync(home, { recursive: true, force: true });
  }

  const result = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: DIFF }], tools: KIMI_TOOLS });
  assert.equal(result.toolCalls[0]!.name, 'StrReplaceFile');
  assert.equal(result.toolCalls[0]!.args.old_string, 'const a = 1;\nconst b = 2;');
  const writePlan = planCalls([{ kind: 'add', path: 'foo.ts', content: 'hello' }], KIMI_TOOLS);
  assert.equal(writePlan.calls[0]!.name, 'WriteFile');
  assert.equal(writePlan.calls[0]!.args.file_path, 'foo.ts');
  const fetch = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: 'fetch https://example.com' }], tools: KIMI_TOOLS });
  assert.equal(fetch.toolCalls[0]!.name, 'FetchURL');
});

test('ZCode detection, provider_config model rules and tool mapping', () => {
  reset();
  assert.equal(detectHarnessFromHeaders({ 'user-agent': 'zcode/4.2.0' })?.id, 'zcode');
  assert.equal(detectHarnessFromText('You are ZCode, an AI coding agent.')?.id, 'zcode');

  const home = mkdtempSync(join(tmpdir(), 'thaum-zcode-'));
  try {
    mkdirSync(join(home, '.zcode', 'v2'), { recursive: true });
    writeFileSync(join(home, '.zcode', 'v2', 'provider_config.json'), JSON.stringify({
      schemaVersion: 1,
      config: {
        providerConfigRules: {
          providerRules: [{
            providerId: 'local',
            providerName: 'Local Symbolic',
            config: {
              access: { type: 'api-key', apiKey: 'secret-not-printed' },
              api: { type: 'openai-chat-completions', baseUrl: 'http://127.0.0.1:44088/v1' },
              personalModelIds: ['zcode-model'],
            },
          }],
        },
        modelConfigRules: { providerModelRules: [], manualProviderModelRules: [] },
        defaultModelSelection: { providerId: 'local', modelId: 'zcode-model' },
      },
    }));
    const info = discoverModelSwitch({ home, headers: { 'user-agent': 'zcode/4.2.0' } });
    assert.equal(info.harness.id, 'zcode');
    const model = info.models.find((m) => m.id === 'zcode-model');
    assert.ok(model);
    assert.equal(model.symbolic, true);
    assert.equal(JSON.stringify(info).includes('secret-not-printed'), false);
  } finally {
    rmSync(home, { recursive: true, force: true });
  }

  const result = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: DIFF }], tools: ZCODE_TOOLS });
  assert.equal(result.toolCalls[0]!.name, 'Edit');
  assert.equal(result.toolCalls[0]!.args.file_path, 'src/app.js');
  const ask = buildAskCalls([{
    kind: 'file', header: 'Target', question: 'Which file?', multiple: false,
    options: [{ label: 'a.ts', description: 'first' }, { label: 'b.ts', description: 'second' }],
  }], ZCODE_TOOLS);
  assert.equal(ask.length, 1);
  assert.equal(ask[0]!.name, 'AskUserQuestion');
  assert.equal((ask[0]!.args.questions as Array<Record<string, unknown>>)[0]!.multiSelect, false);
  const todo = planCalls([{ kind: 'add', path: 'new.ts', content: 'export {};' }], ZCODE_TOOLS);
  assert.equal(todo.calls[0]!.name, 'Write');
});

test('new harness header identities work through the HTTP wire dialects', async () => {
  reset();
  const server: Server = createAppServer({ log: false, port: 0, host: '127.0.0.1' });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  try {
    const { port } = server.address() as AddressInfo;
    const base = `http://127.0.0.1:${port}`;
    const cases: Array<[string, string]> = [
      ['omp/1.2.3', 'oh-my-pi'],
      ['codearts/26.11.200', 'codearts'],
      ['Muse/1.0.1', 'muse-code'],
      ['kimi-code/2.4.1', 'kimi-code'],
      ['zcode/4.2.0', 'zcode'],
    ];
    for (const [ua, expected] of cases) {
      const res = await fetch(`${base}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'user-agent': ua },
        body: JSON.stringify({
          model: 'symbolic-edit',
          messages: [{ role: 'user', content: DIFF }],
          tools: [{
            type: 'function',
            function: {
              name: 'edit',
              parameters: {
                type: 'object',
                properties: { path: { type: 'string' }, oldString: { type: 'string' }, newString: { type: 'string' } },
                required: ['path', 'oldString', 'newString'],
              },
            },
          }],
        }),
      });
      assert.equal(res.status, 200);
      assert.equal(res.headers.get('x-symbolic-harness'), expected);
      const body = await res.json() as { choices: Array<{ message: { tool_calls?: Array<{ function: { name: string } }> } }> };
      assert.equal(body.choices[0]!.message.tool_calls?.[0]!.function.name, 'edit');
    }
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});
