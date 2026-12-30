// Regression tests for context-free social inputs that must bypass the full
// history/token pipeline: apologies ("sorry") and keyboard mashing
// ("asdfghjkl"). They must be short canned reactions with zero token cost, and
// ordinary words or embedded instructions must never be hijacked.

import test from 'node:test';
import assert from 'node:assert/strict';
import { parseReaction, isKeyboardMash } from '../src/reactions.js';
import { decide } from '../src/respond.js';
import { inputClassOf } from '../src/input-class.js';
import { parseIntent, HELP } from '../src/intents.js';
import { tokenLogText } from '../src/server.js';
import { resetDialogue } from '../src/dialogue.js';
import { resetPending } from '../src/pending.js';
import { resetHistory } from '../src/history.js';

const HELP_MARKER = /Paste a diff and I turn it into edits|Accepted: unified diff/;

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
  }, { sessionId: opts.sessionId || 'social-fast-test', ...opts });
}

test('apology and keyboard-mashing inputs parse as standalone reactions with stable categories', () => {
  const cases: Array<[string, string]> = [
    ['sorry', 'apology'],
    ['Sorry!', 'apology'],
    ['sooo sorry', 'apology'],
    ['sorry about that', 'apology'],
    ['sorry for the trouble', 'apology'],
    ['my bad', 'apology'],
    ['apologies', 'apology'],
    ['asdfghjkl', 'mash'],
    ['asdfghjkl?', 'mash'],
    ['qwerty', 'mash'],
    ['zxcvbnm', 'mash'],
    ['asdf', 'mash'],
    ['uhh', 'confusion'],
    ['抱歉', 'apology'],
    ['不好意思', 'apology'],
  ];
  for (const [text, kind] of cases) {
    const r = parseReaction(text);
    assert.ok(r, `expected reaction for ${JSON.stringify(text)}`);
    assert.equal(r!.kind, kind, text);
    assert.equal(r!.locale, kind === 'apology' && /[\u3400-\u9fff]/.test(text) ? 'zhcn' : 'en', text);
  }
  assert.equal(parseReaction('sorry')!.intensity, 1, 'inherent double r does not inflate intensity');
  assert.ok(parseReaction('SORRY!')!.intensity > parseReaction('sorry')!.intensity);
  assert.equal(parseReaction('sorry, continue'), null, 'comma-separated task is not a standalone reaction');
  assert.equal(parseReaction('asdfghjkl rename foo to bar'), null, 'embedded instruction is not a reaction');
  assert.equal(parseReaction('sorry.txt'), null, 'path-like text is not a reaction');
  assert.equal(parseReaction('were'), null, 'ordinary word containing keyboard-row letters is not mash');
  assert.equal(parseReaction('type'), null);
  assert.equal(isKeyboardMash('asdfghjkl'), true);
  assert.equal(isKeyboardMash('were'), false);
});

test('apology and keyboard mashing take the canned zero-token fast path, never HELP', () => {
  const inputs = ['sorry', 'Sorry!', 'sorry about that', 'asdfghjkl', 'asdfghjkl?', 'qwerty', 'uhh', '抱歉'];
  for (const text of inputs) {
    reset();
    const r = ask(text, [], { sessionId: `fast-${text}` });
    assert.equal(r.mode, 'text', text);
    assert.equal(r.meta.format, 'nl:reaction', text);
    assert.equal(r.meta.intent, 'reaction', text);
    assert.equal(inputClassOf(r.meta.inputClass as any), 'reaction', text);
    assert.equal(r.meta.canned, true, text);
    assert.equal(r.meta.tokensMeaningful, false, text);
    assert.equal(r.meta.inTokens, 0, text);
    assert.equal(r.meta.outTokens, 0, text);
    assert.equal(r.meta.semantic, undefined, text);
    assert.ok(r.text.length > 0 && r.text.length <= 140, `${text} reply proportional: ${r.text}`);
    assert.doesNotMatch(r.text, HELP_MARKER, `${text} must not dump help`);
  }
  // A large prior context must not be counted for these context-free turns.
  reset();
  const history = [
    { role: 'assistant', content: 'x'.repeat(200_000) },
    { role: 'user', content: 'sorry' },
    { role: 'assistant', content: 'No need to apologize.' },
  ];
  const mash = ask('asdfghjkl', history, { sessionId: 'large-context-mash' });
  assert.equal(mash.meta.format, 'nl:reaction');
  assert.equal(mash.meta.canned, true);
  assert.equal(mash.meta.inTokens, 0);
  assert.match(mash.text, /keyboard slip/i);
  assert.doesNotMatch(mash.text, HELP_MARKER);
});

test('apology and keyboard mashing replies are state-aware and short after help or failure', () => {
  reset();
  const standaloneApology = ask('sorry', [], { sessionId: 'sorry-alone' });
  assert.equal(standaloneApology.meta.format, 'nl:reaction');
  assert.equal(standaloneApology.meta.inTokens, 0);
  assert.match(standaloneApology.text, /Sorry for what|what happened/i);
  assert.doesNotMatch(standaloneApology.text, /No need to apologize|No worries|All good/i,
    'without a known reason, do not absolve the user unprompted');

  reset();
  const standaloneZh = ask('抱歉', [], { sessionId: 'sorry-zh-alone' });
  assert.equal(standaloneZh.meta.format, 'nl:reaction');
  assert.equal(standaloneZh.meta.inTokens, 0);
  assert.match(standaloneZh.text, /为什么|怎么了|什么|怎么/);
  assert.doesNotMatch(standaloneZh.text, /^(?:没事|没关系|不用道歉)/,
    'Chinese standalone apology asks why instead of forgiving by default');

  reset();
  const afterHelp = ask('sorry', [{ role: 'assistant', content: HELP }], { sessionId: 'sorry-help' });
  assert.equal(afterHelp.meta.format, 'nl:reaction');
  assert.equal(afterHelp.meta.inTokens, 0);
  assert.match(afterHelp.text, /No worries|whole manual|wall of text/i);
  assert.doesNotMatch(afterHelp.text, HELP_MARKER);

  reset();
  const failureHistory = [
    { role: 'assistant', content: null, tool_calls: [{ id: 'c1', type: 'function', function: { name: 'edit', arguments: '{}' } }] },
    { role: 'tool', tool_call_id: 'c1', content: 'Error: oldString not found', isError: true },
    { role: 'assistant', content: 'Nothing was applied.' },
  ];
  const afterFailure = ask('asdfghjkl', failureHistory, { sessionId: 'mash-fail' });
  assert.equal(afterFailure.meta.format, 'nl:reaction');
  assert.equal(afterFailure.meta.inTokens, 0);
  assert.match(afterFailure.text, /failure|failed/i);
  assert.doesNotMatch(afterFailure.text, HELP_MARKER);

  // An interjection followed by a real instruction still reaches the command.
  reset();
  assert.equal(parseIntent('sorry, undo', {}).intent, 'undo');
  const undo = ask('sorry, undo', [], { sessionId: 'sorry-undo' });
  assert.notEqual(undo.meta.intent, 'reaction');
  assert.equal(undo.meta.format === 'nl:reaction', false);
});

test('unmeasured canned responses report skip tokens rather than a measured zero', () => {
  assert.equal(tokenLogText({ inTokens: 0, outTokens: 0, tokensMeaningful: false, canned: true }), 'in~skip out~skip');
  assert.equal(tokenLogText({ inTokens: 0, outTokens: 0, canned: true }), 'in~skip out~skip');
  assert.equal(tokenLogText({ inTokens: 12, outTokens: 4, tokensMeaningful: true }), 'in~12 out~4');
});
