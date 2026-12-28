// Standalone phatic reactions and proportional unknown-input fallback.
//
// Positive reactions must stay short and never dump the full HELP panel.
// Embedded instructions, code, paths, diffs and questions about the words
// themselves must keep their normal task route. Replies are checked for
// discourse awareness, language/script mirroring and coarse intensity.

import test from 'node:test';
import assert from 'node:assert/strict';
import { parseReaction } from '../src/reactions.js';
import { decide } from '../src/respond.js';
import { classifyInput, inputClassOf } from '../src/input-class.js';
import { parseIntent, HELP } from '../src/intents.js';
import { resetDialogue } from '../src/dialogue.js';
import { resetPending } from '../src/pending.js';
import { resetHistory } from '../src/history.js';

const TOOLS = [{
  type: 'function',
  function: {
    name: 'edit',
    parameters: { type: 'object', properties: { path: {}, oldString: {}, newString: {} } },
  },
}];

function reset(): void {
  resetDialogue();
  resetPending();
  resetHistory();
}

function ask(text: string, history: Array<Record<string, any>> = [], opts: Record<string, any> = {}) {
  return decide({
    model: 'symbolic-edit',
    tools: opts.tools || [],
    messages: [...history, { role: 'user', content: text }],
  }, { sessionId: opts.sessionId || 'reaction-test', ...opts });
}

const HELP_MARKER = /Paste a diff and I turn it into edits|Accepted: unified diff/;

test('standalone reactions parse with category, intensity, case, repetition and punctuation', () => {
  const cases: Array<[string, string, string]> = [
    ['oh', 'surprise', 'en'],
    ['Oh', 'surprise', 'en'],
    ['oh?', 'surprise', 'en'],
    ['ohhh', 'surprise', 'en'],
    ['wow', 'surprise', 'en'],
    ['WOW', 'surprise', 'en'],
    ['wowww!', 'surprise', 'en'],
    ['oh no', 'alarm', 'en'],
    ['huh', 'confusion', 'en'],
    ['???', 'confusion', 'en'],
    ['ok', 'acknowledgement', 'en'],
    ['lol', 'amusement', 'en'],
    ['wait', 'interrupt', 'en'],
    ['啊？', 'confusion', 'zhcn'],
    ['哦', 'acknowledgement', 'zhcn'],
    ['嗯', 'acknowledgement', 'zhcn'],
    ['草', 'amusement', 'zhcn'],
    ['卧槽', 'surprise', 'zhcn'],
  ];
  for (const [text, kind, locale] of cases) {
    const r = parseReaction(text);
    assert.ok(r, `expected a reaction for ${JSON.stringify(text)}`);
    assert.equal(r!.kind, kind, text);
    assert.equal(r!.locale, locale, text);
  }
  assert.equal(parseReaction('word')?.kind, undefined, 'ordinary words are not reactions');
  assert.equal(parseReaction('wow')!.intensity, 1);
  assert.ok(parseReaction('WOW')!.intensity > parseReaction('wow')!.intensity, 'uppercase raises intensity');
  assert.equal(parseReaction('WOW')!.case, 'upper');
  assert.ok(parseReaction('ohhh')!.intensity > parseReaction('oh')!.intensity, 'repeated letters raise intensity');
  assert.ok(parseReaction('wowww!')!.intensity > parseReaction('wow')!.intensity);
  assert.ok(parseReaction('草草草')!.intensity > parseReaction('草')!.intensity, 'repeated Han characters raise intensity');
  assert.ok(parseReaction('wow!')!.intensity > parseReaction('wow')!.intensity, 'exclamation raises intensity');
  assert.equal(parseReaction('wow...')!.punctuation, 'ellipsis');
  assert.equal(parseReaction('wow?')!.punctuation, 'question');
  assert.equal(parseReaction('哦。')!.punctuation, 'period');
  assert.equal(parseReaction('???')!.intensity, 2);
});

test('embedded instructions and non-reaction lookalikes are never classified as reactions', () => {
  const negatives = [
    'oh, and also rename foo to bar',
    'wow, now fix the tests',
    'wait, do not edit that file',
    'read wow.txt',
    'What does "oh" mean?',
    'const wow = createWow()',
    '```ts\nconst oh = 1;\n```',
    '...',
  ];
  for (const text of negatives) {
    assert.equal(parseReaction(text), null, `must not parse as reaction: ${text}`);
    assert.notEqual(inputClassOf(classifyInput(text)), 'reaction', `must not classify as reaction: ${text}`);
  }
  // Embedded instruction still takes the task route, not the reaction branch.
  const rename = parseIntent('oh, and also rename foo to bar', { root: process.cwd() });
  assert.notEqual(rename.intent, 'reaction');
  assert.equal(rename.intent, 'move-file');
  assert.notEqual(parseIntent('wow, now fix the tests', {}).intent, 'reaction');
  // A file read keeps its direct tool even though the file name contains "wow".
  const read = parseIntent('read wow.txt', { root: process.cwd() });
  assert.equal(read.intent, 'read-file');
  assert.equal(read.directTool?.kind, 'read');
  // The question about the word itself stays a question, not a reaction.
  assert.equal(parseIntent('What does "oh" mean?', {}).intent, 'question');
  // A diff containing oh/wow stays a patch and never becomes a reaction.
  const diff = '--- a/x.ts\n+++ b/x.ts\n@@ -1 +1 @@\n-oh\n+wow';
  assert.equal(inputClassOf(classifyInput(diff)), 'patch');
  assert.equal(parseReaction(diff), null);
});

test('decide routes every positive reaction to a short nl:reaction reply, never the HELP dump', () => {
  const positives = [
    'oh', 'Oh', 'oh?', 'ohhh', 'wow', 'WOW', 'wowww!', 'oh no', 'huh', '???',
    'ok', 'lol', 'wait', '啊？', '哦', '嗯', '草', '卧槽',
  ];
  for (const text of positives) {
    reset();
    const r = ask(text, [], { sessionId: `pos-${text}` });
    assert.equal(r.mode, 'text', text);
    assert.equal(r.meta.format, 'nl:reaction', text);
    assert.equal(r.meta.intent, 'reaction', text);
    assert.equal(inputClassOf(r.meta.inputClass as any), 'reaction', text);
    assert.equal(r.meta.canned, true, text);
    assert.equal(r.meta.tokensMeaningful, false, text);
    assert.ok(r.text.length > 0 && r.text.length <= 120, `${text} reply should be proportional: ${r.text}`);
    assert.doesNotMatch(r.text, HELP_MARKER, `${text} must not dump help`);
    assert.ok((r.meta as any).reaction, `${text} carries parsed reaction metadata`);
  }
});

test('full help is reserved for explicit help/commands requests', () => {
  reset();
  const help = ask('help');
  assert.equal(help.meta.intent, 'help');
  assert.match(help.text, /Paste a diff and I turn it into edits/);
  reset();
  const commands = ask('commands');
  assert.equal(commands.meta.intent, 'help');
  assert.match(commands.text, /Paste a diff and I turn it into edits/);
  reset();
  const q = ask('?');
  assert.equal(q.meta.intent, 'reaction');
  assert.doesNotMatch(q.text, HELP_MARKER);
  assert.match(q.text, /lost you|Which part/i);
});

test('reaction replies are state-aware after help, explanation, edit success, edit failure and questions', () => {
  const contexts: Array<{ name: string; history: Array<Record<string, any>>; input: string; expect: RegExp }> = [
    { name: 'help', history: [{ role: 'assistant', content: HELP }], input: 'wow', expect: /whole manual/i },
    { name: 'explanation', history: [{ role: 'user', content: 'explain this' }, { role: 'assistant', content: 'Thaum is a deterministic symbolic engine.' }], input: 'oh', expect: /Which part/i },
    {
      name: 'edit-success',
      history: [
        { role: 'user', content: 'change it' },
        { role: 'assistant', content: null, tool_calls: [{ id: 'c1', type: 'function', function: { name: 'edit', arguments: '{}' } }] },
        { role: 'tool', tool_call_id: 'c1', content: 'applied' },
        { role: 'assistant', content: 'Applied 1 change.' },
      ],
      input: 'oh',
      expect: /Clean apply/i,
    },
    {
      name: 'edit-failure',
      history: [
        { role: 'user', content: 'change it' },
        { role: 'assistant', content: null, tool_calls: [{ id: 'c1', type: 'function', function: { name: 'edit', arguments: '{}' } }] },
        { role: 'tool', tool_call_id: 'c1', content: 'Error: oldString not found', isError: true },
        { role: 'assistant', content: 'Nothing was applied.' },
      ],
      input: 'oh',
      expect: /unpack the failure/i,
    },
    { name: 'question', history: [{ role: 'assistant', content: 'Do you want me to continue?' }], input: 'huh', expect: /Which option/i },
  ];
  const replies = new Set<string>();
  for (const c of contexts) {
    reset();
    const r = ask(c.input, c.history, { sessionId: `ctx-${c.name}`, tools: TOOLS });
    assert.equal(r.meta.format, 'nl:reaction', c.name);
    assert.match(r.text, c.expect, `${c.name}: ${r.text}`);
    assert.doesNotMatch(r.text, HELP_MARKER, c.name);
    assert.equal((r.meta as any).reactionContext.previousAct, c.name);
    replies.add(r.text);
  }
  assert.ok(replies.size >= 4, 'different previous acts produce distinct replies');
  // "wow" after a successful edit has its own short acknowledgement.
  reset();
  const success = ask('wow', contexts[2]!.history, { sessionId: 'ctx-wow-success', tools: TOOLS });
  assert.match(success.text, /Wow indeed/i);
});

test('reaction replies match the user language and script, including Chinese replies', () => {
  reset();
  const surprise = ask('啊？', [], { sessionId: 'zh-a' });
  assert.equal(surprise.text, '啊？怎么了');
  assert.equal((surprise.meta as any).reaction.locale, 'zhcn');
  reset();
  assert.match(ask('嗯', [], { sessionId: 'zh-b' }).text, /^嗯/);
  reset();
  assert.equal(ask('草', [], { sessionId: 'zh-c' }).text, '草');
  reset();
  assert.match(ask('wow', [], { sessionId: 'en-a' }).text, /^Oh/);
  reset();
  assert.match(ask('huh', [], { sessionId: 'en-b' }).text, /Which part/i);
});

test('case, repetition and punctuation change reply intensity coarsely', () => {
  reset();
  const wow = ask('wow', [], { sessionId: 'i1' }).text;
  reset();
  const WOW = ask('WOW', [], { sessionId: 'i2' }).text;
  reset();
  const wowBang = ask('wow!', [], { sessionId: 'i3' }).text;
  reset();
  const wowDots = ask('wow...', [], { sessionId: 'i4' }).text;
  reset();
  const wowQ = ask('wow?', [], { sessionId: 'i5' }).text;
  assert.notEqual(WOW, wow);
  assert.notEqual(wowBang, wow);
  assert.notEqual(wowDots, wow);
  assert.notEqual(wowQ, wow);
  reset();
  const grass = ask('草', [], { sessionId: 'i6' }).text;
  reset();
  const grass3 = ask('草草草', [], { sessionId: 'i7' }).text;
  assert.notEqual(grass3, grass);
});

test('consecutive reactions never loop into help and shorten as the chain grows', () => {
  reset();
  const sessionId = 'consecutive';
  const first = ask('oh', [], { sessionId });
  assert.equal(first.meta.format, 'nl:reaction');
  const second = ask('WOW', [{ role: 'user', content: 'oh' }, { role: 'assistant', content: first.text }], { sessionId });
  const third = ask('huh', [
    { role: 'user', content: 'oh' }, { role: 'assistant', content: first.text },
    { role: 'user', content: 'WOW' }, { role: 'assistant', content: second.text },
  ], { sessionId });
  for (const r of [first, second, third]) {
    assert.equal(r.meta.format, 'nl:reaction');
    assert.doesNotMatch(r.text, HELP_MARKER);
  }
  assert.equal((first.meta as any).reactionContext.consecutiveReactions, 0);
  assert.equal((second.meta as any).reactionContext.consecutiveReactions, 1);
  assert.equal((third.meta as any).reactionContext.consecutiveReactions, 2);
  assert.match(third.text, /Still here/);
});

test('a help turn recorded in dialogue state makes the next reaction help-aware via decide', () => {
  reset();
  const sessionId = 'dialogue-help';
  const first = ask('help', [], { sessionId });
  assert.equal(first.meta.intent, 'help');
  const next = ask('WOW', [{ role: 'user', content: 'help' }, { role: 'assistant', content: first.text }], { sessionId });
  assert.equal(next.meta.format, 'nl:reaction');
  assert.equal((next.meta as any).reactionContext.previousAct, 'help');
  assert.match(next.text, /whole manual/i);
  assert.doesNotMatch(next.text, HELP_MARKER);
});

test('unknown-input fallback is proportional and breaks the help/fallback loop', () => {
  reset();
  const help = ask('help', [], { sessionId: 'loop-help' });
  assert.match(help.text, /Paste a diff/);
  // Short unknown after help: focused question, not another manual.
  const afterHelp = ask('zzz', [{ role: 'user', content: 'help' }, { role: 'assistant', content: help.text }], { sessionId: 'loop-help' });
  assert.equal(afterHelp.meta.intent, 'unknown');
  assert.doesNotMatch(afterHelp.text, HELP_MARKER);
  assert.match(afterHelp.text, /\?/);
  assert.match(afterHelp.text, /already gave the long list|what are you trying to do/i);
  // The same holds on the tools path (open normal parseIntent fallback).
  reset();
  const withTools = ask('zzz', [{ role: 'assistant', content: HELP }], { sessionId: 'loop-tools', tools: TOOLS });
  assert.equal(withTools.meta.intent, 'unknown');
  assert.doesNotMatch(withTools.text, HELP_MARKER);
  assert.match(withTools.text, /\?/);
  // A longer unknown gets a brief parse failure plus targeted suggestions.
  reset();
  const long = ask('this is a much longer unknown request that contains no recognizable command or diff shape', [], { sessionId: 'long' });
  assert.equal(long.meta.intent, 'unknown');
  assert.doesNotMatch(long.text, HELP_MARKER);
  assert.match(long.text, /could not parse/i);
  assert.match(long.text, /read <path>/);
  // A bare short unknown on its own is a one-line clarification, not help.
  reset();
  const short = ask('zzz', [], { sessionId: 'short' });
  assert.doesNotMatch(short.text, HELP_MARKER);
  assert.match(short.text, /\?/);
});
