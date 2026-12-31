// Deterministic test failure reporting and test-after-edit regression revert.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { decide, classifyTestOutput } from '../src/respond.js';
import { CallIdPrefix, callIdKind, requestPhaseOf } from '../src/turn-phase.js';

const fn = (name: string, props: string[]): Record<string, any> => ({
  type: 'function',
  function: { name, parameters: { type: 'object', properties: Object.fromEntries(props.map((p) => [p, {}])) } },
});
const TOOLS = [
  fn('edit', ['path', 'oldString', 'newString']),
  fn('bash', ['command']),
];
const DIFF = '--- a/src/app.js\n+++ b/src/app.js\n@@ -1 +1 @@\n-old\n+new\n';

function tempRoot(): string {
  const root = mkdtempSync(join(tmpdir(), 'thaum-testfail-'));
  mkdirSync(join(root, 'src'), { recursive: true });
  writeFileSync(join(root, 'package.json'), JSON.stringify({ scripts: { test: 'node --test' } }));
  return root;
}

const callMsg = (call: { id: string; name: string; args: unknown }) => ({
  role: 'assistant', content: null,
  tool_calls: [{ id: call.id, type: 'function', function: { name: call.name, arguments: JSON.stringify(call.args) } }],
});
const resultMsg = (id: string, content: string, extra: Record<string, unknown> = {}) => ({
  role: 'tool', tool_call_id: id, content, ...extra,
});

function directTestMessages(content: string, extra: Record<string, unknown> = {}, command = 'npm test') {
  const call = { id: 'call_test', name: 'bash', args: { command } };
  return [
    { role: 'user', content: `run ${command}` },
    callMsg(call),
    resultMsg(call.id, content, extra),
  ];
}

test('classifyTestOutput extracts failing node:test names and failure counts', () => {
  const out = classifyTestOutput('✖ parser > rejects bad input\nℹ tests 3\nℹ pass 2\nℹ fail 1\nℹ skipped 0');
  assert.equal(out.status, 'failed');
  assert.deepEqual(out.failedTests, ['parser > rejects bad input']);
  assert.equal(out.counts?.failed, 1);
  assert.equal(out.counts?.passed, 2);
  assert.equal(classifyTestOutput('ℹ pass 3\nℹ fail 0').status, 'passed');
  assert.equal(classifyTestOutput('ℹ fail 0, 0 failed, 3 passed').status, 'passed');
});

test('cargo test, go test and rustc --test outputs are recognized generically', () => {
  const cargoFail = classifyTestOutput([
    'running 1 test',
    'test tests::parser_rejects_bad ... FAILED',
    'failures:',
    '    tests::parser_rejects_bad',
    'test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s',
  ].join('\n'));
  assert.equal(cargoFail.status, 'failed');
  assert.deepEqual(cargoFail.failedTests, ['tests::parser_rejects_bad']);
  assert.equal(cargoFail.counts?.failed, 1);
  assert.equal(cargoFail.counts?.passed, 0);

  const cargoPass = classifyTestOutput([
    'running 1 test',
    'test tests::ok ... ok',
    'test result: ok. 1 passed; 0 failed; 0 ignored; finished in 0.00s',
  ].join('\n'));
  assert.equal(cargoPass.status, 'passed');

  const goFail = classifyTestOutput([
    '--- FAIL: TestParser (0.00s)',
    '    parser_test.go:12: got 1, want 2',
    'FAIL',
    'FAIL\texample.com/demo\t0.123s',
  ].join('\n'));
  assert.equal(goFail.status, 'failed');
  assert.ok(goFail.failedTests?.includes('TestParser'));
  assert.equal(goFail.counts?.failed, 1);

  const goPass = classifyTestOutput('ok  \texample.com/demo\t0.123s');
  assert.equal(goPass.status, 'passed');

  const cfg = { testAfterEdit: false, prefer: 'auto', defaultPath: '', keepTrailingWs: false };
  for (const [command, output, expectedName] of [
    ['cargo test', cargoFail.summary, 'tests::parser_rejects_bad'],
    ['go test ./...', '--- FAIL: TestParser (0.00s)\nFAIL', 'TestParser'],
    ['rustc --test src/lib.rs && ./lib', 'test tests::parser_rejects_bad ... FAILED\nFAILED', 'tests::parser_rejects_bad'],
  ] as const) {
    const direct = decide({
      model: 'symbolic-edit', tools: TOOLS,
      messages: directTestMessages(output, {}, command),
    }, cfg);
    assert.match(direct.text, new RegExp(`Tests failed \\(\\\`${command.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\\`\\)`));
    assert.match(direct.text, new RegExp(expectedName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')));
  }
});

test('direct user-requested test runs report failures and unknown outcomes', () => {
  const cfg = { testAfterEdit: false, prefer: 'auto', defaultPath: '', keepTrailingWs: false };
  const failed = decide({ model: 'symbolic-edit', tools: TOOLS, messages: directTestMessages('✖ parser > rejects bad input\nℹ fail 1\nℹ pass 2') }, cfg);
  assert.equal(failed.mode, 'text');
  assert.match(failed.text, /Tests failed \(`npm test`\)/);
  assert.match(failed.text, /parser > rejects bad input/);
  assert.doesNotMatch(failed.text, /Nothing was applied|reported an error/);

  const flagged = decide({ model: 'symbolic-edit', tools: TOOLS, messages: directTestMessages('not ok 1 - broken\n1 failing', { isError: true }) }, cfg);
  assert.match(flagged.text, /Tests failed \(`npm test`\)/);
  assert.doesNotMatch(flagged.text, /couldn't run bash/);

  const passed = decide({ model: 'symbolic-edit', tools: TOOLS, messages: directTestMessages('ok 1 - works\n1 passing') }, cfg);
  assert.match(passed.text, /Tests passed \(`npm test`\)/);

  const unknown = decide({ model: 'symbolic-edit', tools: TOOLS, messages: directTestMessages('running in quiet mode') }, cfg);
  assert.match(unknown.text, /Tests ran \(outcome unknown\) \(`npm test`\)/);
  assert.doesNotMatch(unknown.text, /Tests passed|Tests failed/);
});

test('test-after-edit fails closed on a failed pre-existing baseline and does not revert', () => {
  const root = tempRoot();
  try {
    const cfg = { root, testAfterEdit: true, keepTrailingWs: false, defaultPath: '', prefer: 'auto' };
    const user = { role: 'user', content: DIFF };
    const baselineTurn = decide({ model: 'symbolic-edit', tools: TOOLS, messages: [user] }, cfg);
    const baselineCall = baselineTurn.toolCalls[0]!;
    assert.equal(callIdKind(baselineCall.id), 'testBaseline');
    assert.equal(requestPhaseOf(baselineTurn.meta.format, baselineTurn.mode), 'test');

    const messages = [
      user,
      callMsg(baselineCall),
      resultMsg(baselineCall.id, 'not ok 1 - preexisting\n1 failing'),
    ];
    const editTurn = decide({ model: 'symbolic-edit', tools: TOOLS, messages }, cfg);
    assert.equal(editTurn.mode, 'tools');
    const editCall = editTurn.toolCalls[0]!;
    assert.equal(editCall.name, 'edit');
    messages.push(callMsg(editCall), resultMsg(editCall.id, 'File edited successfully.'));

    const postTurn = decide({ model: 'symbolic-edit', tools: TOOLS, messages }, cfg);
    assert.equal(postTurn.mode, 'tools');
    assert.equal(postTurn.meta.format, 'test-run');
    const postCall = postTurn.toolCalls[0]!;
    messages.push(callMsg(postCall), resultMsg(postCall.id, 'not ok 1 - preexisting\n1 failing'));

    const final = decide({ model: 'symbolic-edit', tools: TOOLS, messages }, cfg);
    assert.equal(final.mode, 'text');
    assert.equal(final.meta.format, 'terminal');
    assert.match(final.text, /Tests failed/);
    assert.match(final.text, /Baseline tests were failed before the edit/);
    assert.match(final.text, /edit was left in place/);
    assert.equal(final.toolCalls.length, 0);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('auto-revert reports a failed inverse honestly and leaves the edit in place', () => {
  const root = tempRoot();
  try {
    const cfg = { root, testAfterEdit: true, keepTrailingWs: false, defaultPath: '', prefer: 'auto' };
    const user = { role: 'user', content: DIFF };
    const base = decide({ model: 'symbolic-edit', tools: TOOLS, messages: [user] }, cfg);
    const baseCall = base.toolCalls[0]!;
    const messages = [user, callMsg(baseCall), resultMsg(baseCall.id, 'ok 1 - works\n1 passing')];
    const edit = decide({ model: 'symbolic-edit', tools: TOOLS, messages }, cfg);
    const editCall = edit.toolCalls[0]!;
    messages.push(callMsg(editCall), resultMsg(editCall.id, 'File edited successfully.'));
    const post = decide({ model: 'symbolic-edit', tools: TOOLS, messages }, cfg);
    const postCall = post.toolCalls[0]!;
    messages.push(callMsg(postCall), resultMsg(postCall.id, 'not ok 1 - broken\n1 failing'));

    const revert = decide({ model: 'symbolic-edit', tools: TOOLS, messages }, cfg);
    assert.equal(revert.mode, 'tools');
    assert.equal(revert.meta.format, 'test-revert');
    const revertCall = revert.toolCalls[0]!;
    assert.ok(revertCall.id.startsWith(CallIdPrefix.testRevert));
    assert.equal(callIdKind(revertCall.id), 'testRevert');
    assert.equal(revertCall.name, 'edit');
    assert.equal((revertCall.args as any).oldString, 'new');
    assert.equal((revertCall.args as any).newString, 'old');

    messages.push(callMsg(revertCall), resultMsg(revertCall.id, 'Error: oldString not found in file'));
    const final = decide({ model: 'symbolic-edit', tools: TOOLS, messages }, cfg);
    assert.equal(final.mode, 'text');
    assert.match(final.text, /Tests failed/);
    assert.match(final.text, /tried to revert the edit/);
    assert.match(final.text, /oldString not found/);
    assert.match(final.text, /still in place/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
