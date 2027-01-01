// Regression tests for direct ambiguity feedback, historical-warning
// suppression and terminal request-log formatting.

import test from 'node:test';
import assert from 'node:assert/strict';
import { decide } from '../src/respond.js';
import { parseAny } from '../src/diff-parser.js';
import { formatRequestLog } from '../src/server.js';

const EDIT_TOOL = {
  type: 'function',
  name: 'edit',
  parameters: {
    type: 'object',
    properties: { path: {}, oldString: {}, newString: {} },
  },
};

const AMBIGUOUS_UNIFIED = [
  '--- a/x.ts',
  '+++ b/x.ts',
  '@@ -1,2 +1,3 @@',
  ' // ... existing code ...',
  '+const b = 2;',
  ' // ... existing code ...',
].join('\n');

test('a recognized diff with an ambiguous ellipsis insertion gives direct feedback, not a parse error', () => {
  const result = decide({
    model: 'symbolic-edit',
    messages: [{ role: 'user', content: AMBIGUOUS_UNIFIED }],
    tools: [EDIT_TOOL],
  });
  assert.equal(result.mode, 'text');
  assert.equal(result.meta.format, 'unified');
  assert.equal(result.meta.intent, 'apply');
  assert.equal(result.meta.ops, 0);
  assert.match(result.text, /insertion point is ambiguous/i);
  assert.match(result.text, /unified diff/i);
  assert.doesNotMatch(result.text, /could not parse that as a diff/i);
  assert.doesNotMatch(result.text, /nl:unknown/);
  // Duplicate marker warnings are deduplicated; the generic no-op warning is omitted.
  const warnings = result.meta.warnings || [];
  assert.equal(new Set(warnings).size, warnings.length);
  assert.equal(warnings.some((w) => /recognized a diff shape but could not extract/i.test(w)), false);
  assert.ok(warnings.some((w) => /ellipsis-separated insertion/i.test(w)));
});

test('ambiguous apply_patch and search-replace markers keep their recognized format label', () => {
  const begin = [
    '*** Begin Patch',
    '*** Update File: x.ts',
    '@@',
    ' // ... existing code ...',
    '+const b = 2;',
    ' // ... existing code ...',
    '*** End Patch',
  ].join('\n');
  const beginResult = decide({
    model: 'symbolic-edit',
    messages: [{ role: 'user', content: begin }],
    tools: [EDIT_TOOL],
  });
  assert.equal(beginResult.meta.format, 'begin-patch');
  assert.match(beginResult.text, /insertion point is ambiguous/i);

  const search = [
    'File: x.ts',
    '<<<<<<< SEARCH',
    '// ... existing code ...',
    '=======',
    '// ... existing code ...',
    'const b = 2;',
    '>>>>>>> REPLACE',
  ].join('\n');
  const searchResult = decide({
    model: 'symbolic-edit',
    messages: [{ role: 'user', content: search }],
    tools: [EDIT_TOOL],
  });
  assert.equal(searchResult.meta.format, 'search-replace');
  assert.match(searchResult.text, /insertion point is ambiguous/i);
});

test('tool-result follow-up does not replay historical parse warnings in Notes or logs', () => {
  const diff = [
    '--- a/x.ts',
    '+++ b/x.ts',
    '@@ -1,2 +1,2 @@',
    ' const a = 1;   ',
    '-const b = 2;',
    '+const b = 3;',
  ].join('\n');
  const initial = decide({
    model: 'symbolic-edit',
    messages: [{ role: 'user', content: diff }],
    tools: [EDIT_TOOL],
  });
  assert.equal(initial.meta.format, 'unified');
  assert.ok((initial.meta.warnings || []).some((w) => /trimmed trailing spaces/i.test(w)));

  const call = {
    id: 'edit_abc123',
    type: 'function',
    function: {
      name: 'edit',
      arguments: JSON.stringify({ path: 'x.ts', oldString: 'const b = 2;', newString: 'const b = 3;' }),
    },
  };
  const followUp = decide({
    model: 'symbolic-edit',
    messages: [
      { role: 'user', content: diff },
      { role: 'assistant', content: null, tool_calls: [call] },
      { role: 'tool', tool_call_id: call.id, content: '{"ok":true}' },
    ],
    tools: [EDIT_TOOL],
  });
  assert.equal(followUp.meta.format, 'terminal');
  assert.deepEqual(followUp.meta.warnings || [], []);
  assert.doesNotMatch(followUp.text, /Notes:|trimmed trailing spaces/i);
});

test('request log formatting deduplicates warnings and keeps warning lines ordered and readable', () => {
  const entry = {
    route: '/v1/chat/completions',
    format: 'unified',
    ops: 1,
    calls: 2,
    inTokens: 120,
    outTokens: 30,
    ms: 42,
    warningCount: 2,
    warnings: ['first warning', 'first warning', 'second warning'],
  };
  const plain = formatRequestLog(entry, false);
  assert.equal(plain.length, 3);
  assert.match(plain[0]!, /^\[symbolic\] \/v1\/chat\/completions/);
  assert.match(plain[0]!, /fmt=unified · ops=1 · calls=2/);
  assert.match(plain[0]!, /warn=2/);
  assert.match(plain[1]!, /first warning/);
  assert.match(plain[2]!, /second warning/);

  const colored = formatRequestLog(entry, true);
  assert.equal(colored.length, 3);
  const plain0 = String(colored[0]!).replace(/\u001B\[[0-9;]*m/g, '');
  assert.match(plain0, /^\[symbolic\] ● chat\s+unified\s+120→30\s+42ms/);
  assert.match(plain0, /1 op · 2 calls · 2 warnings/);
  const plain1 = String(colored[1]!).replace(/\u001B\[[0-9;]*m/g, '');
  assert.match(plain1, /^\s+.*first warning/);
  const quiet = formatRequestLog({
    route: '/v1/chat/completions', format: 'title', ops: 0, calls: 0,
    inTokens: 0, outTokens: 0, tokensMeaningful: false, canned: true, ms: 2,
  }, true);
  assert.equal(quiet.length, 1);
  const quietPlain = String(quiet[0]!).replace(/\u001B\[[0-9;]*m/g, '');
  assert.match(quietPlain, /● chat\s+title\s+skip\s+2ms$/);
  assert.doesNotMatch(quietPlain, /ops=|calls=|0 op|0 call/);
});

test('parse warnings are deduplicated and specific ambiguity replaces the generic warning', () => {
  const parsed = parseAny(AMBIGUOUS_UNIFIED);
  assert.equal(parsed.format, 'unified');
  assert.equal(parsed.ops.length, 0);
  assert.equal(new Set(parsed.warnings).size, parsed.warnings.length);
  assert.ok(parsed.warnings.some((w) => /insertion point is ambiguous/i.test(w)));
  assert.equal(parsed.warnings.some((w) => /recognized a diff shape/i.test(w)), false);
});
