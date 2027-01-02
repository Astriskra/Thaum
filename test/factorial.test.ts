// Exact factorial support in the deterministic arithmetic evaluator.

import test from 'node:test';
import assert from 'node:assert/strict';
import { calcExpression, evaluateArithmeticExpr } from '../src/calc.js';
import { parseIntent } from '../src/intents.js';
import { normalizeText } from '../src/normalize.js';

const calc = (input: string): string => String(parseIntent(normalizeText(input)).reply ?? '');

test('factorial: bare and natural-language factorials evaluate exactly', () => {
  assert.equal(calc('5!'), '5! = 120');
  assert.equal(calc('0!'), '0! = 1');
  assert.equal(calc('1!'), '1! = 1');
  assert.equal(calc('10!'), '10! = 3628800');
  assert.equal(calc('what is 5!'), '5! = 120');
  assert.equal(parseIntent(normalizeText('5!')).intent, 'calc');
  assert.deepEqual(calcExpression('5!'), {
    kind: 'expr', expr: '5!', rhs: null, terminator: null, equation: false,
  });
});

test('factorial: precedence, parentheses and unary minus are deterministic', () => {
  assert.equal(calc('(2+3)!'), '(2 + 3)! = 120');
  assert.equal(calc('-5!'), '-5! = -120');
  assert.equal(calc('2^3!'), '2 ^ 3! = 64');
  assert.equal(calc('3!^2'), '3! ^ 2 = 36');
  assert.equal(calc('5! + 1'), '5! + 1 = 121');
  assert.equal(calc('5! = 120'), '5! = 120 ✓ (claimed 120, matches)');
});

test('factorial: equation mismatch and domain errors are explicit', () => {
  const wrong = parseIntent(normalizeText('5! = 121'));
  assert.equal(wrong.intent, 'calc-error');
  assert.match(String(wrong.reply), /Equation check failed/);
  assert.match(String(wrong.reply), /claimed value "121"/);

  for (const bad of ['(-1)!', '2.5!', '(1/2)!']) {
    const shape = calcExpression(bad);
    assert.ok(shape, `${bad} should reach the evaluator`);
    const result = evaluateArithmeticExpr(shape!);
    assert.equal(result.ok, false);
    if (!result.ok) {
      assert.equal(result.reason, 'factorial');
      assert.match(result.text, /non-negative integers/i);
    }
  }
  const prefix = evaluateArithmeticExpr(calcExpression('!5')!);
  assert.equal(prefix.ok, false);
  if (!prefix.ok) assert.equal(prefix.reason, 'malformed');
});

test('factorial: oversized results fail fast with a limit, not a hang or wrong value', () => {
  const shape = calcExpression('10000!');
  assert.ok(shape);
  const started = Date.now();
  const result = evaluateArithmeticExpr(shape!);
  assert.equal(result.ok, false);
  if (!result.ok) assert.equal(result.reason, 'limit');
  assert.ok(Date.now() - started < 200, 'the projected-bit bound rejects before multiplying');
  assert.equal(calc('10000!').includes('too large'), true);
});
