// Wiring tests for the causal facade: JSON round-trip, CLI and MCP surfaces.

import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { packageRoot } from '../src/paths.js';
import { createAppServer } from '../src/server.js';
import { readMetrics } from '../src/metrics.js';
import {
  scmToJson, scmFromJson, runCausalQuery, type Scm,
} from '../src/causal.js';

const K = (...parts: string[]): string => parts.join('\u001f');

const confounder: Scm = {
  name: 'confounder',
  variables: [
    { name: 'C', values: ['0', '1'] },
    { name: 'X', values: ['0', '1'] },
    { name: 'Y', values: ['0', '1'] },
  ],
  noises: [
    { name: 'uC', values: ['0', '1'], mass: { '0': '1/2', '1': '1/2' } },
    { name: 'uX', values: ['0', '1'], mass: { '0': '1/2', '1': '1/2' } },
  ],
  equations: [
    { variable: 'C', parents: [], noise: 'uC', table: { [K('0')]: '0', [K('1')]: '1' } },
    {
      variable: 'X',
      parents: ['C'],
      noise: 'uX',
      table: { [K('0', '0')]: '0', [K('0', '1')]: '1', [K('1', '0')]: '1', [K('1', '1')]: '1' },
    },
    {
      variable: 'Y',
      parents: ['X', 'C'],
      table: { [K('0', '0')]: '0', [K('0', '1')]: '0', [K('1', '0')]: '1', [K('1', '1')]: '0' },
    },
  ],
};

test('SCM JSON round-trips and the query facade returns JSON-safe exact fractions', () => {
  const json = scmToJson(confounder);
  const round = JSON.parse(JSON.stringify(json));
  const back = scmFromJson(round);
  assert.equal(back.ok, true);
  if (!back.ok) return;
  assert.deepEqual(scmToJson(back.scm), json);

  const obs = runCausalQuery({ scm: round, kind: 'observe', y: 'Y', evidence: { X: '1' } });
  assert.equal(obs.ok, true);
  assert.equal((obs.distribution as any)['1'].p, '1/3');
  const cut = runCausalQuery({ scm: round, kind: 'intervene', do: { X: '1' }, y: 'Y' });
  assert.equal(cut.ok, true);
  assert.equal((cut.distribution as any)['1'].p, '1/2');
  const id = runCausalQuery({ scm: round, kind: 'identify', x: 'X', y: 'Y', value: '1' });
  assert.equal(id.ok, true);
  assert.equal(id.method, 'backdoor');
  assert.deepEqual(id.adjustmentSet, ['C']);
  assert.equal((id.distribution as any)['1'].p, '1/2');

  const cf = runCausalQuery({ scm: round, kind: 'counterfactual', y: 'Y', evidence: { Y: '1' }, do: { X: '0' } });
  assert.equal(cf.ok, true);
  assert.equal((cf.distribution as any)['0'].p, '1/1');
  assert.equal((cf.worlds as any[])[0].weight.includes('/'), true);

  const rule = runCausalQuery({ scm: round, kind: 'do-calculus', rule: 2, x: ['X'], y: ['Y'], z: ['C'] });
  assert.equal(rule.ok, true);
  assert.equal(rule.applies, true);
  assert.equal(rule.rule, 2);

  assert.equal(runCausalQuery({ scm: round, kind: 'nope' }).ok, false);
  assert.equal(runCausalQuery({ scm: {}, kind: 'observe', y: 'Y' }).ok, false);
  assert.equal(runCausalQuery(null).ok, false);
});

test('CLI causal command reads an SCM file and prints exact JSON', () => {
  const dir = mkdtempSync(join(tmpdir(), 'thaum-causal-'));
  const model = join(dir, 'model.json');
  writeFileSync(model, JSON.stringify(scmToJson(confounder)));
  const cli = join(packageRoot(), 'dist', 'src', 'cli.js');
  const run = spawnSync(process.execPath, [
    cli, 'causal', model, '--kind', 'identify', '--x', 'X', '--y', 'Y', '--value', '1',
  ], { encoding: 'utf8', cwd: packageRoot() });
  assert.equal(run.status, 0, run.stderr);
  const parsed = JSON.parse(run.stdout);
  assert.equal(parsed.ok, true);
  assert.equal(parsed.method, 'backdoor');
  assert.equal(parsed.distribution['1'].p, '1/2');
});

test('MCP causal_query tool is registered, read-only and returns errors honestly', () => {
  const mcp = join(packageRoot(), 'dist', 'src', 'mcp.js');
  const requests = [
    { jsonrpc: '2.0', id: 1, method: 'tools/list' },
    {
      jsonrpc: '2.0', id: 2, method: 'tools/call',
      params: { name: 'causal_query', arguments: { scm: scmToJson(confounder), kind: 'observe', y: 'Y', evidence: { X: '1' } } },
    },
    {
      jsonrpc: '2.0', id: 3, method: 'tools/call',
      params: { name: 'causal_query', arguments: { scm: {}, kind: 'observe', y: 'Y' } },
    },
  ];
  const run = spawnSync(process.execPath, [mcp], {
    input: `${requests.map((r) => JSON.stringify(r)).join('\n')}\n`,
    encoding: 'utf8', cwd: packageRoot(),
  });
  assert.equal(run.status, 0, run.stderr);
  const lines = run.stdout.split('\n').filter((l) => l.trim()).map((l) => JSON.parse(l));
  const list = lines.find((l) => l.id === 1);
  const tool = list.result.tools.find((t: any) => t.name === 'causal_query');
  assert.ok(tool);
  assert.equal(tool.annotations.readOnlyHint, true);
  assert.equal(tool.inputSchema.required.includes('scm'), true);
  const ok = lines.find((l) => l.id === 2);
  assert.equal(ok.error, undefined);
  assert.equal(ok.result.isError, undefined);
  assert.equal(ok.result.structuredContent.ok, true);
  assert.equal(ok.result.structuredContent.distribution['1'].p, '1/3');
  const bad = lines.find((l) => l.id === 3);
  assert.equal(bad.result.isError, true);
  assert.equal(bad.result.structuredContent.ok, false);
});

test('POST /causal returns exact JSON, rejects bad models and records a causal_query metric', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'thaum-causal-http-'));
  const server = createAppServer({ log: false, port: 0, host: '127.0.0.1', root: dir });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  try {
    const address = server.address() as { port: number };
    const base = `http://127.0.0.1:${address.port}`;
    const response = await fetch(`${base}/v1/causal`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scm: scmToJson(confounder), kind: 'observe', y: 'Y', evidence: { X: '1' } }),
    });
    assert.equal(response.status, 200);
    const json = await response.json() as any;
    assert.equal(json.ok, true);
    assert.equal(json.distribution['1'].p, '1/3');

    const bad = await fetch(`${base}/causal`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scm: {}, kind: 'observe', y: 'Y' }),
    });
    assert.equal(bad.status, 400);
    const badJson = await bad.json() as any;
    assert.equal(badJson.ok, false);

    const rows = readMetrics(dir).filter((r) => r.name === 'causal_query');
    assert.ok(rows.length >= 1, 'a causal_query row is persisted');
    assert.equal(rows[0]!.tags.method, 'observe');
    assert.equal(rows[0]!.tags.ok, '1');
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});
