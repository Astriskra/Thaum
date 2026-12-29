import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  UNIFORM_PRIOR, betaPosterior, clearVerdictCache, compareRationals, decide,
  formatRational, measure, measureFromCounts, posteriorHeader, posteriorJson,
  rat, repairBucket, tag, verdictsFromMetricsFile, type VerdictRow,
} from '../src/posterior.js';
import { decide as decideResponse } from '../src/respond.js';

const fn = (name: string, props: string[], required: string[] = []): Record<string, any> => ({
  type: 'function',
  function: { name, parameters: { type: 'object', properties: Object.fromEntries(props.map((p: string) => [p, {}])), required } },
});

const TOOLS = [
  fn('edit', ['path', 'oldString', 'newString'], ['path', 'oldString', 'newString']),
  fn('read', ['path'], ['path']),
];

const DIFF = [
  '--- a/src/app.js',
  '+++ b/src/app.js',
  '@@ -1,2 +1,2 @@',
  ' const a = 1;',
  '-const b = 2;',
  '+const b = 3;',
].join('\n');

const assistantCall = (call: { id: string; args: unknown }, name: string): Record<string, any> => ({
  role: 'assistant',
  content: null,
  tool_calls: [{ id: call.id, type: 'function', function: { name, arguments: JSON.stringify(call.args) } }],
});

const req = (messages: any[]) => ({ model: 'symbolic-edit', messages, tools: TOOLS });

test('beta posterior is exact rational arithmetic with add-one smoothing', () => {
  const p = betaPosterior({ successes: 17n, trials: 23n }, UNIFORM_PRIOR);
  assert.deepEqual(p, { num: 18n, den: 25n });
  assert.equal(formatRational(p), '0.72');
  assert.equal(formatRational({ num: 1n, den: 3n }), '0.3333');
  assert.equal(formatRational(rat(-1n, 2n)), '-0.5');
  assert.equal(compareRationals(rat(31n, 42n), rat(21n, 32n)), 1);
  assert.throws(() => rat(1n, 0n));
});

test('measure refuses to print a probability from too little evidence', () => {
  const batch = {
    file: 'f', missing: false, digest: 'abc', badLines: 0,
    rows: [{ outcome: 'ok', kind: 'edit', reason: 'not_found' } as VerdictRow],
  };
  const post = measure('repair|kind=edit|reason=not_found', batch,
    (r) => repairBucket(r.kind, r.reason), { minTrials: 5 });
  assert.equal(post.status, 'unknown');
  assert.equal(decide(post).action, 'unknown');
});

test('posterior and decision are deterministic and thresholded', () => {
  const bucket = repairBucket('edit', 'not_found');
  const rows: VerdictRow[] = [
    ...Array.from({ length: 40 }, (): VerdictRow => ({ outcome: 'ok', kind: 'edit', reason: 'not_found' })),
    ...Array.from({ length: 5 }, (): VerdictRow => ({ outcome: 'failed', kind: 'edit', reason: 'not_found' })),
  ];
  const batch = { file: 'f', missing: false, digest: 'd', badLines: 0, rows };
  const bucketOf = (r: VerdictRow) => repairBucket(r.kind, r.reason);
  const a = measure(bucket, batch, bucketOf);
  assert.deepEqual(a, measure(bucket, batch, bucketOf));
  assert.equal(a.status, 'measured');
  if (a.status !== 'measured') return;
  assert.deepEqual(a.p, { num: 41n, den: 47n });
  assert.equal(decide(a).action, 'auto');
  assert.match(posteriorHeader(a), /p=41\/47;n=45;s=40/);
  assert.match(posteriorHeader(a, decide(a)), /decision=auto/);
});

test('decline and ask bands behave as the policy claims', () => {
  const rows: VerdictRow[] = Array.from({ length: 20 }, (): VerdictRow =>
    ({ outcome: 'failed', kind: 'edit', reason: 'not_found' }));
  const low = measure('repair|kind=edit|reason=not_found',
    { file: 'f', missing: false, digest: 'd', badLines: 0, rows },
    (r) => repairBucket(r.kind, r.reason));
  assert.equal(decide(low).action, 'decline');
  const mid = measureFromCounts('repair|kind=edit|reason=not_found', { successes: 10n, trials: 25n });
  assert.equal(decide(mid).action, 'ask');
});

test('a damaged ledger line is counted, never silently dropped', () => {
  const dir = mkdtempSync(join(tmpdir(), 'posterior-'));
  const file = join(dir, 'metrics.jsonl');
  writeFileSync(file, [
    JSON.stringify({ event: 'tool_verdict', outcome: 'ok', kind: 'edit', reason: 'not_found' }),
    '{not json',
    JSON.stringify({ event: 'other', outcome: 'ok' }),
    JSON.stringify({ event: 'tool_verdict' }),
  ].join('\n'));
  const batch = verdictsFromMetricsFile(file);
  assert.equal(batch.rows.length, 1);
  assert.equal(batch.badLines, 2);
  assert.equal(batch.missing, false);
  assert.match(String(batch.digest), /^[0-9a-f]{16}$/);
});

test('the real metrics ledger shape is read too', () => {
  const dir = mkdtempSync(join(tmpdir(), 'posterior-real-'));
  const file = join(dir, 'metrics.jsonl');
  writeFileSync(file, [
    JSON.stringify({ seq: 1, name: 'tool_verdict', tags: { verdict: 'ok', kind: 'edit', reason: 'not_found' }, hash: 'h1' }),
    JSON.stringify({ seq: 2, name: 'tool_verdict', tags: { verdict: 'failed', kind: 'edit', reason: 'ambiguous' }, hash: 'h2' }),
    JSON.stringify({ seq: 3, name: 'response', tags: { format: 'terminal' }, hash: 'h3' }),
  ].join('\n'));
  const batch = verdictsFromMetricsFile(file);
  assert.equal(batch.rows.length, 2);
  assert.equal(batch.badLines, 0);
  assert.deepEqual(batch.rows[0], { outcome: 'ok', kind: 'edit', reason: 'not_found' });
  assert.deepEqual(batch.rows[1], { outcome: 'failed', kind: 'edit', reason: 'ambiguous' });
});

test('a missing ledger is an honest unknown, not a fabricated prior', () => {
  const batch = verdictsFromMetricsFile(join(tmpdir(), 'absent-metrics.jsonl'));
  assert.equal(batch.missing, true);
  assert.equal(batch.digest, null);
  const post = measure('repair|kind=edit|reason=not_found', batch,
    () => 'repair|kind=edit|reason=not_found');
  assert.equal(post.status, 'unknown');
  if (post.status === 'unknown') assert.match(post.reason, /no recorded verdicts/);
});

test('buckets are fixed-vocabulary, lowercased, and never contain paths', () => {
  assert.equal(tag('Not Found'), 'not_found');
  assert.equal(repairBucket('edit', 'not_found'), 'repair|kind=edit|reason=not_found');
  assert.equal(repairBucket(undefined, undefined), 'repair|kind=other|reason=other');
});

test('posterior metadata serializes without leaking bigint errors', () => {
  const post = measureFromCounts('repair|kind=edit|reason=not_found', { successes: 10n, trials: 25n });
  const json = JSON.parse(JSON.stringify({ posterior: post }));
  assert.equal(json.posterior.status, 'measured');
  assert.equal(json.posterior.p, '11/27');
  assert.equal(json.posterior.counts.trials, '25');
  assert.equal(posteriorJson(post).status, 'measured');
});

test('failed edit repair is declined when the ledger measures failure', () => {
  clearVerdictCache();
  const root = mkdtempSync(join(tmpdir(), 'posterior-gate-'));
  mkdirSync(join(root, '.thaum'), { recursive: true });
  const lines = Array.from({ length: 20 }, (_, i) => JSON.stringify({
    seq: i, name: 'tool_verdict', tags: { verdict: 'failed', kind: 'edit', reason: 'not_found' },
  }));
  writeFileSync(join(root, '.thaum', 'metrics.jsonl'), `${lines.join('\n')}\n`);
  const edit = { id: 'call_edit', name: 'edit', args: { path: 'src/app.js', oldString: 'const b = 2;', newString: 'const b = 3;' } };
  const messages = [
    { role: 'user', content: DIFF },
    assistantCall(edit, 'edit'),
    { role: 'tool', tool_call_id: edit.id, content: 'Error: oldString not found in file' },
  ];
  const result = decideResponse(req(messages), { prefer: 'auto', defaultPath: '', keepTrailingWs: false, root });
  assert.equal(result.mode, 'text');
  assert.equal(result.meta.format, 'repair-declined');
  assert.match(result.text, /Nothing was applied/);
  assert.match(result.text, /ledger shows this failure shape rarely repairs/);
  assert.match(result.text, /skipped the re-read/);
  assert.match(String(result.meta.posteriorHeader), /decision=decline/);
  assert.equal((result.meta.posterior as any).status, 'measured');
  assert.equal((result.meta.posterior as any).counts.trials, 20n);
  assert.ok(result.meta.warnings.some((w) => /declined/.test(w)));
  assert.doesNotThrow(() => JSON.stringify(result.meta));
});

test('failed edit repair keeps the deterministic read when the posterior is high', () => {
  clearVerdictCache();
  const root = mkdtempSync(join(tmpdir(), 'posterior-gate-auto-'));
  mkdirSync(join(root, '.thaum'), { recursive: true });
  const ok = Array.from({ length: 40 }, (_, i) => JSON.stringify({
    seq: i, name: 'tool_verdict', tags: { verdict: 'ok', kind: 'edit', reason: 'not_found' },
  }));
  const bad = Array.from({ length: 5 }, (_, i) => JSON.stringify({
    seq: 40 + i, name: 'tool_verdict', tags: { verdict: 'failed', kind: 'edit', reason: 'not_found' },
  }));
  writeFileSync(join(root, '.thaum', 'metrics.jsonl'), `${[...ok, ...bad].join('\n')}\n`);
  const edit = { id: 'call_edit2', name: 'edit', args: { path: 'src/app.js', oldString: 'const b = 2;', newString: 'const b = 3;' } };
  const messages = [
    { role: 'user', content: DIFF },
    assistantCall(edit, 'edit'),
    { role: 'tool', tool_call_id: edit.id, content: 'Error: oldString not found in file' },
  ];
  const result = decideResponse(req(messages), { prefer: 'auto', defaultPath: '', keepTrailingWs: false, root });
  assert.equal(result.mode, 'tools');
  assert.equal(result.meta.format, 'repair-read');
  assert.equal(result.toolCalls[0]!.name, 'read');
  assert.match(String(result.meta.posteriorHeader), /p=41\/47;n=45;s=40;decision=auto/);
});
