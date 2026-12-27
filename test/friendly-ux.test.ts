// Friendly user-visible surfaces: shared CLI error phrasing, terminal log
// prefixes, HTTP validation hints and thinking-block readability.

import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAppServer } from '../src/server.js';
import { packageRoot } from '../src/paths.js';
import { friendlyCliFailure, friendlySnag, logText } from '../src/voice.js';
import { buildThinking } from '../src/thinking.js';
import { decide } from '../src/respond.js';
import type { AddressInfo } from 'node:net';
import type { Server } from 'node:http';

test('friendlyCliFailure keeps concrete details and adds a warm lead and hint', () => {
  const usage = friendlyCliFailure('--pick needs a value', { code: 2 });
  assert.match(usage, /^thaum: I need one small thing to continue/);
  assert.match(usage, /--pick needs a value/);
  assert.match(usage, /Try: .*--pick/);

  const review = friendlyCliFailure('review found problems; re-run with --force');
  assert.match(review, /^thaum: /);
  assert.match(review, /review found problems/);
  assert.match(review, /Try: .*--force/);
});

test('friendlySnag turns raw errors into plain language and strips stack frames', () => {
  const stack = new Error('boom\n    at Object.<anonymous> (/tmp/app.js:1:1)\n    at Module._compile (/tmp/mod.js:2:2)');
  const snag = friendlySnag(stack);
  assert.match(snag.detail, /boom/);
  assert.doesNotMatch(snag.detail, /at Object|Module\._compile/);
  assert.match(snag.hint, /log|switch/i);

  const missing = Object.assign(new Error("ENOENT: no such file or directory, open 'nope.txt'"), { code: 'ENOENT' });
  const missingSnag = friendlySnag(missing, 'reading nope.txt');
  assert.match(missingSnag.detail, /wasn't there/);
  assert.match(missingSnag.detail, /nope\.txt/);
  assert.match(missingSnag.hint, /Check the path/);
});

test('logText keeps the stable symbolic prefix and gives warnings/errors a human label', () => {
  // Pass an explicit non-TTY stream so the test does not depend on the runner's terminal.
  const stream = { isTTY: false } as any;
  const ok = logText('ok', 'Thaum 1.0.0 listening on http://127.0.0.1:8787/v1', stream);
  assert.ok(ok.startsWith('[symbolic] '));
  assert.match(ok, /Thaum 1\.0\.0 listening on/);
  const err = logText('error', 'boom', stream);
  assert.ok(err.startsWith('[symbolic] '));
  assert.match(err, /oops: boom/);
});

test('thinking medium stays warm and concise for a normal diff', () => {
  const editTool = {
    type: 'function',
    name: 'edit',
    parameters: { type: 'object', properties: { path: {}, oldString: {}, newString: {} } },
  };
  const diff = '--- a/src/app.js\n+++ b/src/app.js\n@@ -1,2 +1,2 @@\n const a = 1;\n-const b = 2;\n+const b = 3;\n';
  const result = decide({ model: 'symbolic-edit', messages: [{ role: 'user', content: diff }], tools: [editTool] });
  const text = buildThinking(result, { variant: 'medium' })!;
  assert.ok(text.length < 550, `medium thinking should stay concise, got ${text.length}`);
  assert.match(text, /I'm handing off 1 tool call/);
  assert.match(text, /The harness runs them for you/);
});

test('CLI friendly errors: missing file and unknown command', { skip: !existsSync(join(packageRoot(), 'dist', 'src', 'cli.js')) }, () => {
  const root = packageRoot();
  const cli = join(root, 'dist', 'src', 'cli.js');
  const missing = spawnSync(process.execPath, [cli, 'normalize', join(tmpdir(), 'thaum-missing-xyz-123.diff')], { encoding: 'utf8', cwd: root });
  assert.notEqual(missing.status, 0);
  assert.match(missing.stderr, /I couldn't finish that/);
  assert.match(missing.stderr, /couldn't find/);
  assert.match(missing.stderr, /Try: /);
  assert.doesNotMatch(missing.stderr, /at .*\(.*:\d+:\d+\)/);

  const unknown = spawnSync(process.execPath, [cli, 'no-such-command'], { encoding: 'utf8', cwd: root });
  assert.notEqual(unknown.status, 0);
  assert.match(unknown.stderr, /unknown command/);
  assert.match(unknown.stderr, /Try: /);
  assert.match(unknown.stderr, /thaum --help/);
});

test('HTTP validation errors carry a helpful next step', async () => {
  const server: Server = createAppServer({ log: false, port: 0, host: '127.0.0.1' });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  const dir = mkdtempSync(join(tmpdir(), 'thaum-friendly-http-'));
  try {
    const badJson = await fetch(`${base}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: '{not json',
    });
    assert.equal(badJson.status, 400);
    const badBody: any = await badJson.json();
    assert.match(badBody.error.message, /Invalid JSON body/);
    assert.match(badBody.error.message, /try again/i);

    const noQuestion = await fetch(`${base}/ask`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({}),
    });
    assert.equal(noQuestion.status, 400);
    const askBody: any = await noQuestion.json();
    assert.match(askBody.error.message, /question is required/);
    assert.match(askBody.error.message, /pass a non-empty/);

    const wrongRoute = await fetch(`${base}/nope`);
    assert.equal(wrongRoute.status, 404);
    const routeBody: any = await wrongRoute.json();
    assert.match(routeBody.error.message, /Unknown route \/nope/);
    assert.match(routeBody.error.message, /GET \//);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    rmSync(dir, { recursive: true, force: true });
  }
});
