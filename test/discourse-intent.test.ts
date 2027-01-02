// Regression tests for discourse/lead-in instruction routing and the new
// title generator cases surfaced by the screenshots.

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { parseIntent } from '../src/intents.js';
import { isChangesQuestion } from '../src/changes.js';
import { buildConversationTitle } from '../src/title.js';
import { generate, displayWidth } from '../src/title-frontier.js';

test('readiness lead-ins route to a helpful edit-ready reply instead of failing on "Now"/"edit"', () => {
  for (const s of ['Now we can edit files', 'now we can edit files', 'we can edit files']) {
    const r = parseIntent(s);
    assert.equal(r.intent, 'edit-ready', s);
    assert.match(r.reply ?? '', /which file|edit|diff/i, s);
    assert.doesNotMatch(r.reply ?? '', /didn't understand|could not parse/i, s);
  }
  const title = buildConversationTitle([{ role: 'user', content: 'Now we can edit files' }]);
  assert.equal(title, 'Edit files');
  assert.ok(displayWidth(title) <= 48);
});

test('leading filename + changed-files request routes to working-changes and a clean title', () => {
  const root = mkdtempSync(join(tmpdir(), 'thaum-discourse-changes-'));
  const r = parseIntent('text.txt please check files changed?', { root });
  assert.equal(r.intent, 'working-changes');
  assert.match(r.reply ?? '', /No git or jj repository/i);
  assert.equal(buildConversationTitle([{ role: 'user', content: 'text.txt please check files changed?' }]), 'Check changed files');
  for (const s of [
    'please check files changed?', 'check files changed?', 'check files changed',
    'text.txt please check files changed?', '请帮我检查文件改动', '哪些文件改了', '看看文件改动',
  ]) {
    assert.equal(isChangesQuestion(s), true, s);
  }
  for (const s of ['apply this diff', 'read src/a.ts', 'what is the value of CONST?']) {
    assert.equal(isChangesQuestion(s), false, s);
  }
});

test('Chinese imperative without a diff gets a localized clarification and keeps technical tokens in the title', () => {
  const r = parseIntent('请帮我修改 auth 登录逻辑');
  assert.equal(r.intent, 'edit-ready');
  assert.match(r.reply ?? '', /auth|修改|diff/u);
  assert.doesNotMatch(r.reply ?? '', /没太听懂|didn't understand/i);
  const title = buildConversationTitle([{ role: 'user', content: '请帮我修改 auth 登录逻辑' }]);
  assert.equal(title, '修改 auth 登录逻辑');
  assert.match(title, /auth/);
  assert.ok(displayWidth(title) <= 48);
  // Interrogative Chinese requests are not mistaken for imperative edits.
  const question = parseIntent('请帮我看看 src/cli.ts 为什么报错');
  assert.notEqual(question.intent, 'edit-ready');
});

test('title generator handles discourse, vocative and Chinese prompts with invariants', () => {
  const cases: Array<[string, string]> = [
    ['Now we can edit files', 'Edit files'],
    ['Now we can delete all files', 'Delete all files'],
    ["Let's fix all bugs", 'Fix all bugs'],
    ['text.txt please check files changed?', 'Check changed files'],
    ['请帮我修改 auth 登录逻辑', '修改 auth 登录逻辑'],
    ['请帮我修改 login 接口', '修改 login 接口'],
  ];
  for (const [input, expected] of cases) {
    const out = generate(input);
    assert.equal(out.title, expected, input);
    assert.ok(displayWidth(out.title) <= 48, input);
    assert.equal(out.title, generate(input).title, `deterministic: ${input}`);
    assert.ok(!/[<>`\u0000-\u001F]/.test(out.title), `inert: ${input}`);
  }
});
