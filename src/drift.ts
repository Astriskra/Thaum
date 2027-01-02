// Deterministic token-level explanation of a stale anchor.
//
// The report is a display-level measurement: it uses the language profile's
// lexer, an exact LCS edit script, and no model. The certificate hashes its
// summary/ratio so an emitted drift claim is tamper-evident.

import { detectProfile, lexLine } from './lang-profile.js';
import { record, observe } from './metrics.js';

export interface DriftEdit {
  kind: 'equal' | 'insert' | 'delete' | 'replace';
  expected?: string;
  actual?: string;
}

export interface DriftReport {
  /** 0..1 token similarity (Dice coefficient over the edit-script matches). */
  ratio: number;
  edits: DriftEdit[];
  summary: string;
}

function tokens(text: string, path?: string): string[] {
  const profile = detectProfile(path, text);
  const out: string[] = [];
  for (const line of text.split('\n')) {
    const lexed = lexLine(line, profile);
    if (lexed) out.push(...lexed);
    else out.push(...line.split(/\s+/).filter(Boolean));
    out.push('\n');
  }
  return out;
}

// Scratch buffer was previously module-global and safe only because this
// module is synchronous. Allocate per call instead (bounded by the 2000-token
// cap) so reentrant callers cannot observe overwritten rows.
const MAX_DRIFT_TOKENS = 2000;

function lcsEdits(a: readonly string[], b: readonly string[]): DriftEdit[] {
  const n = a.length;
  const m = b.length;
  if (n === 0 || m === 0) {
    return [
      ...a.map((expected) => ({ kind: 'delete' as const, expected })),
      ...b.map((actual) => ({ kind: 'insert' as const, actual })),
    ];
  }
  // The greedy reconstruction always matches a common prefix first, so
  // trimming it preserves the exact edit script while shrinking the DP.
  let prefix = 0;
  while (prefix < n && prefix < m && a[prefix] === b[prefix]) prefix += 1;
  const edits: DriftEdit[] = [];
  for (let k = 0; k < prefix; k += 1) {
    edits.push({ kind: 'equal', expected: a[k], actual: b[k] });
  }
  const tailA = a.slice(prefix);
  const tailB = b.slice(prefix);
  const rn = tailA.length;
  const rm = tailB.length;
  if (rn === 0 || rm === 0) {
    for (const expected of tailA) edits.push({ kind: 'delete', expected });
    for (const actual of tailB) edits.push({ kind: 'insert', actual });
    return edits;
  }
  const stride = rm + 1;
  const dp = new Uint32Array((rn + 1) * stride);
  for (let i = rn - 1; i >= 0; i -= 1) {
    for (let j = rm - 1; j >= 0; j -= 1) {
      dp[i * stride + j] = tailA[i] === tailB[j]
        ? dp[(i + 1) * stride + (j + 1)]! + 1
        : Math.max(dp[(i + 1) * stride + j]!, dp[i * stride + (j + 1)]!);
    }
  }
  let i = 0;
  let j = 0;
  while (i < rn && j < rm) {
    if (tailA[i] === tailB[j]) {
      edits.push({ kind: 'equal', expected: tailA[i], actual: tailB[j] });
      i += 1;
      j += 1;
    } else if (dp[(i + 1) * stride + j]! >= dp[i * stride + (j + 1)]!) {
      edits.push({ kind: 'delete', expected: tailA[i] });
      i += 1;
    } else {
      edits.push({ kind: 'insert', actual: tailB[j] });
      j += 1;
    }
  }
  while (i < rn) edits.push({ kind: 'delete', expected: tailA[i++] });
  while (j < rm) edits.push({ kind: 'insert', actual: tailB[j++] });
  return edits;
}

/** Explain token drift between the expected and actual region (bounded, deterministic). */
export function explainDrift(expected: string, actual: string, path?: string, maxTokens = MAX_DRIFT_TOKENS): DriftReport {
  const boundedMax = Math.max(1, Math.min(MAX_DRIFT_TOKENS, Math.floor(Number(maxTokens) || MAX_DRIFT_TOKENS)));
  if (expected === actual) {
    return { ratio: 1, edits: [], summary: 'no token drift' };
  }
  if (expected.length + actual.length > 200_000) {
    return { ratio: 0, edits: [], summary: 'drift too large to explain token-by-token' };
  }
  const a = tokens(expected, path);
  const b = tokens(actual, path);
  if (a.length > boundedMax || b.length > boundedMax) {
    return { ratio: 0, edits: [], summary: 'drift too large to explain token-by-token' };
  }
  const edits = lcsEdits(a, b);
  const matches = edits.filter((e) => e.kind === 'equal').length;
  const ratio = (2 * matches) / Math.max(1, a.length + b.length);
  const parts: string[] = [];
  for (let k = 0; k < edits.length && parts.length < 3; k += 1) {
    const e = edits[k]!;
    if (e.kind === 'equal') continue;
    if (e.kind === 'delete' && edits[k + 1]?.kind === 'insert') {
      parts.push(`"${e.expected}" -> "${edits[k + 1]!.actual}"`);
      k += 1;
    } else if (e.kind === 'delete') {
      parts.push(`"${e.expected}" removed`);
    } else {
      parts.push(`"${e.actual}" added`);
    }
  }
  const result = { ratio, edits, summary: parts.join('; ') || 'no token drift' };
  try {
    record('drift.explained');
    observe('drift.ratio', ratio);
  } catch { /* metrics must not affect the report */ }
  return result;
}
