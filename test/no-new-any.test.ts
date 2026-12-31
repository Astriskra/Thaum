import test from 'node:test';
import assert from 'node:assert/strict';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { checkExplicitAny, EXPLICIT_ANY_BASELINE } from '../src/any-policy.js';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');

test('no new explicit-any casts beyond the recorded baseline', () => {
  const result = checkExplicitAny(ROOT, EXPLICIT_ANY_BASELINE);
  assert.equal(result.ok, true, result.message);
  assert.equal(result.found <= result.baseline, true);
});

test('the explicit-any gate can fail when the baseline is exceeded', () => {
  const strict = checkExplicitAny(ROOT, 0);
  assert.equal(strict.ok, false);
  assert.match(strict.message, /explicit-any policy failed/);
});
