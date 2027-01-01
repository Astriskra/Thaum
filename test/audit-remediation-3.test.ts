// Regression coverage for the identity, protocol and lifecycle audit:
// history ownership, journal crash windows, intent routing edges, protocol
// contracts, exact HMM stability and hunk-resolution proof boundaries.

import test from 'node:test';
import assert from 'node:assert/strict';
import {
  mkdtempSync, writeFileSync, readFileSync, appendFileSync, readdirSync, rmSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';

import { config } from '../src/config.js';
import {
  resetHistory, rememberApplied, recordLandings, recordApplyOutcome, confirmAllPending,
  confirmApplied, lastApplied, lastConfirmed, recentConfirmed, historySize, undoTargets,
} from '../src/history.js';
import {
  appendJournal, auditJournal, journalDir, journalEntries, readHead, readJournal, chainHead,
} from '../src/journal.js';
import { parseIntent, parseReplace } from '../src/intents.js';
import { classifyInput, inputClassOf } from '../src/input-class.js';
import { inputLocale } from '../src/i18n.js';
import {
  chatToResponses, chatToAnthropic, anthropicSseFrames, responsesToChat, responsesToolChoice,
} from '../src/interop.js';
import { hmmForward, hmmStep, hmmViterbi, type HmmModel } from '../src/hmm.js';
import { hungarianMinCost } from '../src/hungarian.js';
import { indexOf } from '../src/file-index.js';
import { resolveHunk, appendRewrite } from '../src/hunk-resolution.js';
import { hunkOld, hunkNew } from '../src/diff-parser.js';
import type { Hunk, Op } from '../src/types.js';

const tempDir = (prefix = 'thaum-audit3-'): string => mkdtempSync(join(tmpdir(), prefix));
const opOn = (path: string): Op => ({
  kind: 'update', path,
  hunks: [{ changes: [{ type: 'del', text: 'old' }, { type: 'add', text: 'new' }], header: null, startOld: null, startNew: null }],
});

/* -------------------------------- history -------------------------------- */

test('H1: confirmAllPending never promotes a failed patch into undo history', () => {
  resetHistory();
  const op = opOn('src/a.ts');
  rememberApplied('failed patch', [op]);
  recordLandings('failed patch', [{ id: 'call_fail', ops: [op] }]);
  const failed = recordApplyOutcome({
    okCalls: [],
    failedCalls: [{ id: 'call_fail', path: 'src/a.ts', reason: 'permission denied' }],
  });
  assert.equal(failed!.result, 'failed');
  assert.equal(failed!.status, 'planned');
  confirmAllPending(null);
  const still = lastApplied()!;
  assert.equal(still.status, 'planned');
  assert.equal(still.result, 'failed');
  assert.equal(recentConfirmed().length, 0, 'failed patch is not an undo target');
  assert.equal(undoTargets(still).outcome, 'unknown');
});

test('H2: foreign acknowledged call IDs do not confirm a table-backed patch; legacy table-less confirmation still works', () => {
  resetHistory();
  const op = opOn('src/a.ts');
  rememberApplied('table-backed patch', [op]);
  recordLandings('table-backed patch', [{ id: 'call_owned', ops: [op] }]);
  const foreign = recordApplyOutcome({ patchText: 'table-backed patch', okCalls: ['call_not_mine'] });
  assert.equal(foreign!.status, 'planned');
  assert.equal(foreign!.result, 'planned');
  assert.ok(foreign!.errors?.some((e) => /does not belong/.test(e)));
  assert.equal(recentConfirmed().length, 0);

  resetHistory();
  const legacyOp = opOn('src/legacy.ts');
  rememberApplied('legacy patch', [legacyOp]);
  const legacy = recordApplyOutcome({ patchText: 'legacy patch', okCalls: ['call_legacy_ok'] });
  assert.equal(legacy!.status, 'confirmed');
  assert.equal(legacy!.result, 'applied');
  assert.equal(legacy!.landedOutcome, 'all');
});

test('H3: repeated intent payloads create separate history records and join by call id', () => {
  resetHistory();
  const a = opOn('src/a.ts');
  const b = opOn('src/b.ts');
  rememberApplied('undo', [a]);
  recordLandings('undo', [{ id: 'call_a', ops: [a] }]);
  assert.equal(recordApplyOutcome({ okCalls: ['call_a'] })!.status, 'confirmed');
  rememberApplied('undo', [b]);
  recordLandings('undo', [{ id: 'call_b', ops: [b] }]);
  const second = recordApplyOutcome({ okCalls: ['call_b'] })!;
  assert.equal(historySize(), 2, 'identical command text is not overwritten');
  assert.equal(second.ops[0]!.path, 'src/b.ts');
  assert.equal(lastConfirmed()!.ops[0]!.path, 'src/b.ts');

  resetHistory();
  rememberApplied('undo', [a], { planId: 'plan-1' });
  recordLandings('undo', [{ id: 'call_p1', ops: [a] }], { planId: 'plan-1' });
  rememberApplied('undo', [b], { planId: 'plan-2' });
  recordLandings('undo', [{ id: 'call_p2', ops: [b] }], { planId: 'plan-2' });
  assert.equal(historySize(), 2);
  assert.equal(recordApplyOutcome({ okCalls: ['call_p2'], planId: 'plan-2' })!.ops[0]!.path, 'src/b.ts');
  assert.equal(lastConfirmed()!.planId, 'plan-2');
});

test('H4: reuse only copies a confirmed patch, never a planned or failed one', () => {
  resetHistory();
  const op = opOn('src/a.ts');
  rememberApplied('a patch', [op]);
  const plannedOnly = parseIntent('apply the same edit to src/b.ts');
  assert.equal(plannedOnly.intent, 'reuse-previous-edit');
  assert.equal(plannedOnly.ops.length, 0);
  assert.match(plannedOnly.reply || '', /no previous edit/);
  confirmApplied('a patch');
  const reused = parseIntent('apply the same edit to src/b.ts');
  assert.equal(reused.ops.length, 1);
  assert.equal(reused.ops[0]!.kind === 'update' ? reused.ops[0]!.path : null, 'src/b.ts');
});

test('H5: history persistence is atomic and reloads; corrupt files reset without crashing', () => {
  const dir = tempDir();
  const prevFile = config.historyFile;
  config.historyFile = join(dir, 'history.json');
  try {
    resetHistory();
    rememberApplied('atomic patch', [opOn('src/a.ts')]);
    const names = readdirSync(dir);
    assert.ok(names.includes('history.json'));
    assert.equal(names.some((n) => n.endsWith('.tmp')), false);
    const loaded = JSON.parse(readFileSync(config.historyFile, 'utf8'));
    assert.equal(loaded.version, 1);
    assert.equal(loaded.entries.length, 1);
    resetHistory();
    assert.equal(historySize(), 1, 'history reloads from the persisted file');
    writeFileSync(config.historyFile, '{broken');
    resetHistory();
    assert.equal(historySize(), 0);
  } finally {
    config.historyFile = prevFile;
    resetHistory();
    rmSync(dir, { recursive: true, force: true });
  }
});

/* -------------------------------- journal -------------------------------- */

test('J1: a durable row landed before head.json is reconciled instead of bricking append', () => {
  const root = tempDir();
  try {
    appendJournal(root, { txn: 't', i: 0 });
    const head = readHead(root)!;
    const body = { txn: 't', i: 1, prev: head.hash };
    const hash = createHash('sha256').update(head.hash + JSON.stringify(body)).digest('hex');
    appendFileSync(join(journalDir(root), 'journal.jsonl'), `${JSON.stringify({ ...body, hash })}\n`);
    // head.json is still the old one; the next append must adopt the verified tail.
    const h3 = appendJournal(root, { txn: 't', i: 2 });
    assert.match(h3, /^[0-9a-f]{64}$/);
    const audit = auditJournal(root);
    assert.equal(audit.ok, true, JSON.stringify(audit));
    const rows = journalEntries(root);
    assert.equal(rows.length, 3);
    assert.equal(rows[2]!.prev, hash, 'new row extends the reconciled durable row');
    assert.equal(chainHead(root), h3);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('J2: a crash between rotate and head reset is reconciled when the active file is gone', () => {
  const root = tempDir();
  const prevRows = config.journalSegmentRows;
  config.journalSegmentRows = 2;
  try {
    appendJournal(root, { txn: 't', i: 0 });
    const h2 = appendJournal(root, { txn: 't', i: 1 });
    // Normal rotation wrote head active=0; simulate crash before that head write.
    writeFileSync(
      join(journalDir(root), 'head.json'),
      `${JSON.stringify({ version: 1, active: 2, entries: 2, hash: h2 })}\n`,
    );
    const h3 = appendJournal(root, { txn: 't', i: 2 });
    const audit = auditJournal(root);
    assert.equal(audit.ok, true, JSON.stringify(audit));
    assert.equal(journalEntries(root).length, 3);
    assert.equal(readHead(root)!.hash, h3);
  } finally {
    config.journalSegmentRows = prevRows;
    rmSync(root, { recursive: true, force: true });
  }
});

test('J4: journal read cache returns isolated row objects', () => {
  const root = tempDir();
  try {
    appendJournal(root, { txn: 't', i: 0 });
    const first = journalEntries(root);
    (first[0] as any).txn = 'POISONED';
    const second = journalEntries(root);
    assert.equal(second[0]!.txn, 't');
    assert.equal(readJournal(root).errors.length, 0);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

/* -------------------------------- intents -------------------------------- */

test('I1: missing project root disables only replace, not calc/read/fetch/todo', () => {
  const opts = { rootUnavailable: true };
  const calc = parseIntent('calc 2 + 2', opts);
  assert.equal(calc.intent, 'calc');
  assert.match(calc.reply || '', /4/);
  const read = parseIntent('read src/app.js', opts);
  assert.equal(read.directTool?.kind, 'read');
  assert.equal(read.directTool?.values.path, 'src/app.js');
  const fetched = parseIntent('fetch https://example.com/a', opts);
  assert.equal(fetched.directTool?.kind, 'webfetch');
  const todo = parseIntent('todo read tests; fix parser', opts);
  assert.equal(todo.directTool?.kind, 'todo');
  const replace = parseIntent('replace "a" with "b"', opts);
  assert.equal(replace.intent, 'no-project');
});

test('I2: unquoted replace stops at the first line; quoted multiline replacement still works', () => {
  const prose = parseIntent('replace old with new\nThanks!', { root: process.cwd() });
  assert.equal(prose.intent, 'replace-text');
  const hunk = (prose.ops[0] as any).hunks[0] as Hunk;
  assert.equal(hunkNew(hunk), 'new', 'trailing prose is not part of replacement text');
  const multiline = parseReplace('replace "old" with "line1\nline2" in f.ts', process.cwd());
  assert.ok(multiline);
  assert.equal(hunkNew((multiline!.ops[0] as any).hunks[0]), 'line1\nline2');
  const pathPunct = parseIntent('replace "old" with "new" in src/a.js.', { root: process.cwd() });
  assert.equal((pathPunct.ops[0] as any).path, 'src/a.js');
});

test('I3: multiline todo lists keep every line; bare todo still shows help', () => {
  const multi = parseIntent('todo read tests\nfix parser\nrun npm test');
  assert.equal(multi.intent, 'todo');
  const todos = (multi.directTool?.values.todos || []) as Array<{ content: string }>;
  assert.deepEqual(todos.map((t) => t.content), ['read tests', 'fix parser', 'run npm test']);
  const bare = parseIntent('todo');
  assert.equal(bare.intent, 'todo-help');
  const withItems = parseIntent('todo\nfix parser');
  assert.equal(withItems.intent, 'todo');
  assert.deepEqual(((withItems.directTool?.values.todos || []) as Array<{ content: string }>).map((t) => t.content), ['fix parser']);
});

test('I4/I6: trailing sentence punctuation is stripped from unquoted paths/scopes; flags and ? are safe', () => {
  assert.equal(parseIntent('read src/a.js.').directTool?.values.path, 'src/a.js');
  const created = parseIntent('create file src/x.js.');
  assert.equal(created.ops[0]!.kind === 'add' ? created.ops[0]!.path : null, 'src/x.js');
  assert.equal(parseIntent('ls -la').directTool?.values.path, '.');
  const rep = parseIntent('replace "old" with "new" in src/a.js.', { root: process.cwd() });
  assert.equal((rep.ops[0] as any).path, 'src/a.js');
  const sym = parseIntent('replace "old" with "new" in function parseIntent.', { root: process.cwd() });
  assert.deepEqual((sym.ops[0] as any).scope, { symbol: { kind: 'function', name: 'parseIntent' } });
  const fetch = parseIntent('fetch https://example.com/search?');
  assert.equal(fetch.directTool?.values.url, 'https://example.com/search?');
});

test('I5: polite command prefixes route to commands, not the non-reasoning refusal', () => {
  const root = tempDir();
  try {
    assert.equal(parseIntent('can you read src/a.js').directTool?.kind, 'read');
    assert.equal(parseIntent('would you create file src/x.js', { root }).ops[0]!.kind, 'add');
    const replace = parseIntent('could you replace "old" with "new" in src/a.js', { root });
    assert.equal(replace.intent, 'replace-text');
    const explain = parseIntent('can you explain this parser?');
    assert.equal(explain.intent, 'question');
    assert.match(explain.reply || '', /symbolic endpoint/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

/* -------------------------------- protocol -------------------------------- */

test('X1: Anthropic tool_use streaming emits input_json_delta and not an inline input', () => {
  const message = chatToAnthropic({
    mode: 'tools', text: '',
    toolCalls: [{ id: 'call_1', name: 'edit', args: { path: 'a.ts', oldString: 'a', newString: 'b' } }],
    meta: { inTokens: 3, outTokens: 4 },
  } as any, {}, {});
  const frames = anthropicSseFrames(message) as Array<[string, any]>;
  const starts = frames.filter(([n]) => n === 'content_block_start').map(([, d]) => d.content_block);
  const toolStart = starts.find((b) => b.type === 'tool_use');
  assert.ok(toolStart);
  assert.deepEqual(toolStart.input, {});
  const delta = frames.find(([n, d]) => n === 'content_block_delta' && d.delta?.type === 'input_json_delta');
  assert.ok(delta, 'input_json_delta frame is emitted');
  assert.deepEqual(JSON.parse(delta![1].delta.partial_json), { path: 'a.ts', oldString: 'a', newString: 'b' });
});

test('X2: all dialects include thinking tokens in output usage consistently', () => {
  const result = {
    mode: 'text', text: 'answer', toolCalls: [],
    thinking: 'reason',
    meta: { inTokens: 10, outTokens: 5, thinkingTokens: 7, cachedTokens: 0 },
  } as any;
  const responses = chatToResponses(result, {}, {});
  const anthropic = chatToAnthropic(result, {}, {});
  assert.equal(responses.usage.output_tokens, 12);
  assert.equal(responses.usage.output_tokens_details.reasoning_tokens, 7);
  assert.equal(responses.usage.total_tokens, 22);
  assert.equal(anthropic.usage.output_tokens, 12);
});

test('X3/X4: allowed_tools keeps its restriction and protocol IDs are deterministic', () => {
  const tools = [
    { type: 'function', name: 'edit', parameters: { type: 'object', properties: {} } },
    { type: 'function', name: 'bash', parameters: { type: 'object', properties: {} } },
  ];
  const chat = responsesToChat({
    model: 'm', messages: [{ role: 'user', content: 'hi' }], tools,
    tool_choice: { type: 'allowed_tools', tools: ['edit'] },
  });
  assert.deepEqual(chat.tools.map((t: any) => t.function.name), ['edit']);
  assert.deepEqual(responsesToolChoice({ type: 'allowed_tools', tools: ['edit'] }), { type: 'function', function: { name: 'edit' } });
  const result = {
    mode: 'text', text: 'same', toolCalls: [], meta: { inTokens: 1, outTokens: 1 },
  } as any;
  const a = chatToResponses(result, { model: 'm' }, {});
  const b = chatToResponses(result, { model: 'm' }, {});
  assert.equal(a.id, b.id);
  assert.deepEqual(a.output.map((x: any) => x.id), b.output.map((x: any) => x.id));
  const c = chatToAnthropic(result, { model: 'm' }, {});
  const d = chatToAnthropic(result, { model: 'm' }, {});
  assert.equal(c.id, d.id);
});

/* ---------------------------------- HMM ----------------------------------- */

test('M1/M2: forward likelihood is exact, scaling stays bounded, and invalid prior fails closed', () => {
  const model: HmmModel = {
    states: ['A', 'B'],
    observations: ['x', 'y'],
    initial: { A: '3/4', B: '1/4' },
    transition: { A: { A: '4/5', B: '1/5' }, B: { A: '1/2', B: '1/2' } },
    emission: { A: { x: '3/4', y: '1/4' }, B: { x: '1/4', y: '3/4' } },
  };
  const fwd = hmmForward(model, ['x', 'y']);
  assert.equal(fwd.ok, true);
  assert.equal(`${fwd.sequenceProbability!.num}/${fwd.sequenceProbability!.den}`, '73/320');
  const long = hmmForward(model, Array(300).fill('x'));
  assert.equal(long.ok, true, 'long sequence stays computable');
  const vit = hmmViterbi(model, ['x', 'y']);
  assert.equal(vit.ok, true);
  assert.ok(vit.probability && vit.probability.num > 0n);
  const badPrior = hmmStep(model, { A: '1/2', B: '1/4' }, 'x');
  assert.equal(badPrior.ok, false);
  assert.match(badPrior.reason || '', /sums to 3\/4/);
  const extraStates = hmmStep(model, { A: '1/2', B: '1/2', C: '1/2' }, 'x');
  assert.equal(extraStates.ok, false);
});

/* ---------------------------- hunk resolution ----------------------------- */

test('R1: pre-image already-applied requires a unique post-image occurrence', () => {
  const current = 'wrapper {\n  return;\n}\nwrapper {\n  return;\n}\n';
  const hunk: Hunk = {
    header: null, startOld: null, startNew: null,
    changes: [{ type: 'del', text: 'doOld();' }, { type: 'add', text: 'return;' }],
  };
  const res = resolveHunk(indexOf(current), hunk, { bases: ['before\ndoOld();\n'] });
  assert.notEqual(res.kind, 'already-applied');
  assert.equal(res.kind, 'stale');
});

test('R2: quotient proof fails closed when placements exceed the proof budget', () => {
  const text = Array(600).fill('same').join('\n');
  const hunk: Hunk = {
    header: null, startOld: null, startNew: null,
    changes: [{ type: 'del', text: 'same' }, { type: 'add', text: 'changed' }],
  };
  const res = resolveHunk(indexOf(text), hunk, {});
  assert.equal(res.kind, 'ambiguous');
  if (res.kind === 'ambiguous') assert.match(res.reason, /too many placements|matches/);
});

test('R3: appendRewrite avoids an empty oldString even when the file ends with blank lines', () => {
  const hunk: Hunk = {
    header: null, startOld: null, startNew: null, atEof: true,
    changes: [{ type: 'add', text: 'tail' }],
  };
  const rw = appendRewrite('a\n\n', hunk);
  assert.ok(rw);
  assert.notEqual(rw!.old, '');
  assert.equal(hunkOld({ ...hunk, changes: rw!.changes }), rw!.old);
  assert.equal(hunkNew({ ...hunk, changes: rw!.changes }), rw!.new);
  const blank = appendRewrite('\n', hunk);
  assert.ok(blank);
  assert.equal(blank!.append, true, 'empty old is only allowed when append is explicitly flagged');
});

/* ----------------------------- input / i18n ------------------------------- */

test('L1/C1: English commands with Chinese paths stay English; prose --- is not a patch; Move to is', () => {
  assert.equal(inputLocale('read 文档.md'), 'en');
  assert.equal(inputLocale('读 src/app.ts'), 'zhcn');
  assert.equal(inputClassOf(classifyInput('--- this is prose about a thing')), 'command');
  assert.equal(inputClassOf(classifyInput('*** Begin Patch\n*** Update File: a.ts\n*** Move to: b.ts\n*** End Patch')), 'patch');
  assert.equal(inputClassOf(classifyInput('--- a/x.ts\n+++ b/x.ts\n@@ -1 +1 @@\n-a\n+b')), 'patch');
});

test('Hungarian exactness agrees with brute-force enumeration on small matrices', () => {
  const matrices: bigint[][][] = [
    [[1n, 4n, 3n], [2n, 0n, 5n], [3n, 2n, 2n]],
    [[0n, 2n, 5n, 1n], [3n, 1n, 0n, 4n], [2n, 4n, 3n, 0n]],
    [[5n]],
  ];
  const permute = (n: number, m: number, row = 0, used: boolean[] = [], cols: number[] = []): number[][] => {
    if (row === n) return [cols.slice()];
    const out: number[][] = [];
    for (let c = 0; c < m; c += 1) {
      if (used[c]) continue;
      used[c] = true;
      cols.push(c);
      out.push(...permute(n, m, row + 1, used, cols));
      cols.pop();
      used[c] = false;
    }
    return out;
  };
  for (const cost of matrices) {
    const n = cost.length;
    const m = cost[0]!.length;
    const best = permute(n, m).reduce((min, cols) => {
      const total = cols.reduce((sum, col, row) => sum + cost[row]![col]!, 0n);
      return total < min ? total : min;
    }, 10n ** 9n);
    const got = hungarianMinCost(cost);
    assert.ok(got);
    assert.equal(got!.cost, best);
    assert.equal(got!.assignment.length, n);
    assert.equal(new Set(got!.assignment).size, n);
  }
});
