// Natural-language bulk deletion: "Delete all files except main.rs" must plan
// real file paths, never treat the quantifier "all" as a filename, and a
// successful shell delete result must be acknowledged as an applied change.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseIntent } from '../src/intents.js';
import { decide } from '../src/respond.js';
import { resetPending } from '../src/pending.js';
import { resetDialogue } from '../src/dialogue.js';
import { readVerdict } from '../src/verdict.js';

const fn = (name: string, props: string[], required: string[] = props): Record<string, any> => ({
  type: 'function',
  function: {
    name,
    parameters: {
      type: 'object',
      properties: Object.fromEntries(props.map((p) => [p, {}])),
      required,
    },
  },
});

const TOOLS = [
  fn('bash', ['command']),
  fn('question', ['questions']),
  fn('read', ['path']),
];

function withFixture<T>(run: (root: string) => T): T {
  const root = mkdtempSync(join(tmpdir(), 'thaum-bulk-delete-'));
  try {
    writeFileSync(join(root, 'main.rs'), 'fn main() {}\n');
    writeFileSync(join(root, 'old.txt'), 'old\n');
    mkdirSync(join(root, 'src'), { recursive: true });
    writeFileSync(join(root, 'src', 'lib.rs'), 'lib\n');
    mkdirSync(join(root, '.git'), { recursive: true });
    writeFileSync(join(root, '.git', 'HEAD'), 'ref: refs/heads/main\n');
    return run(root);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

test('bulk delete expands to explicit paths and excludes main.rs', () => {
  withFixture((root) => {
    const intent = parseIntent('Delete all files except main.rs', { root });
    assert.equal(intent.intent, 'delete-file');
    assert.equal(intent.reply, null);
    const paths = intent.ops.map((o) => (o.kind === 'delete' ? o.path : '')).sort();
    assert.deepEqual(paths, ['old.txt', 'src/lib.rs']);
    assert.ok(!paths.includes('all'));
    assert.ok(!paths.includes('.git/HEAD'));
  });
});

test('a quantifier is never accepted as a delete path', () => {
  for (const phrase of ['delete file all', 'delete everything', 'delete file *.ts']) {
    const intent = parseIntent(phrase, { root: process.cwd() });
    assert.equal(intent.ops.length, 0, phrase);
    assert.ok(intent.reply && /did not delete/i.test(intent.reply), phrase);
  }
});

test('confirmation lists real files and Apply emits file-specific commands, not rm all', () => {
  withFixture((root) => {
    resetPending();
    resetDialogue();
    const sessionId = 'bulk-delete-flow';
    const user = { role: 'user', content: 'Delete all files except main.rs' };
    const first = decide({
      model: 'symbolic-edit', tools: TOOLS, messages: [user],
    }, { root, projectRoot: root, sessionId });
    assert.equal(first.mode, 'tools');
    assert.equal(first.meta.format, 'confirm');
    const ask = first.toolCalls[0]!;
    assert.equal(ask.name, 'question');
    const question = (ask.args as any).questions[0];
    assert.match(question.question, /delete old\.txt/);
    assert.match(question.question, /delete src\/lib\.rs/);
    assert.doesNotMatch(question.question, /delete all\b/);
    assert.deepEqual(question.options.map((o: any) => o.label), ['Apply', 'Cancel']);

    const answered = decide({
      model: 'symbolic-edit',
      tools: TOOLS,
      messages: [
        user,
        { role: 'assistant', content: null, tool_calls: [{ id: ask.id, type: 'function', function: { name: ask.name, arguments: JSON.stringify(ask.args) } }] },
        { role: 'tool', tool_call_id: ask.id, content: `User has answered your questions: "${question.question}"="Apply"` },
      ],
    }, { root, projectRoot: root, sessionId });
    assert.equal(answered.mode, 'tools');
    const commands = answered.toolCalls.map((c) => String((c.args as any).command));
    assert.ok(commands.some((c) => c === "rm -f -- 'old.txt'"), JSON.stringify(commands));
    assert.ok(commands.some((c) => c === "rm -f -- 'src/lib.rs'"), JSON.stringify(commands));
    assert.ok(!commands.some((c) => c === "rm -f -- 'all'"), JSON.stringify(commands));

    const calls = answered.toolCalls;
    const after = decide({
      model: 'symbolic-edit',
      tools: TOOLS,
      messages: [
        user,
        { role: 'assistant', content: null, tool_calls: [{ id: ask.id, type: 'function', function: { name: ask.name, arguments: JSON.stringify(ask.args) } }] },
        { role: 'tool', tool_call_id: ask.id, content: `User has answered your questions: "${question.question}"="Apply"` },
        { role: 'assistant', content: null, tool_calls: calls.map((c) => ({ id: c.id, type: 'function', function: { name: c.name, arguments: JSON.stringify(c.args) } })) },
        ...calls.map((c) => ({ role: 'tool', tool_call_id: c.id, content: '(no output, exit code 0)' })),
      ],
    }, { root, projectRoot: root, sessionId });
    assert.match(after.text, /Applied 2 changes/);
    assert.match(after.text, /old\.txt/);
    assert.match(after.text, /src\/lib\.rs/);
    assert.doesNotMatch(after.text, /No changes were applied/);
    assert.doesNotMatch(after.text, /Nothing in the last message needed an edit/);
  });
});

test('exit codes are read as shell-edit verdicts', () => {
  assert.equal(readVerdict({ content: '(no output, exit code 0)' }, 'edit', 'c', 'bash', 'old.txt').verdict, 'ok');
  assert.equal(readVerdict({ content: '(no output, exit code 2)' }, 'edit', 'c', 'bash', 'old.txt').verdict, 'failed');
  assert.equal(readVerdict({ content: '' }, 'edit', 'c', 'bash', 'old.txt').verdict, 'unknown');
});
