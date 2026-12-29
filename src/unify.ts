// Token-level unification for hunk anchors.
//
// The string tiers in anchors.ts can be defeated by a reformat: indentation
// changes, a line is re-wrapped, tabs become spaces. Tokens do not move unless
// the program changed, so comparing token sequences is a stronger, still
// deterministic, notion of "the same code".
//
// A line is lexed into identifiers, numbers, string literals, multi-character
// operators and single punctuation characters. Whitespace is not a token; it is
// captured separately as the line's indentation, so an added line can be
// re-rendered in the file's own style.
//
// This is unification with one kind of binder: whitespace/indentation is free,
// token literals are rigid. No inference, no heuristics about meaning.

import type { LangProfile } from './types.js';
import { lexLine } from './lang-profile.js';
import { hungarianMinCost } from './hungarian.js';

const OPERATORS = [
  '>>>=', '...', '===', '!==', '**=', '<<=', '>>=', '>>>', '&&=', '||=', '??=',
  '=>', '->', '<=', '>=', '==', '!=', '&&', '||', '+=', '-=', '*=', '/=', '%=',
  '&=', '|=', '^=', '<<', '>>', '**', '??', '?.', '::', '++', '--',
];

const OPERATORS_BY_FIRST = new Map<string, string[]>();
for (const op of OPERATORS) {
  const first = op[0];
  const list = OPERATORS_BY_FIRST.get(first);
  if (list) list.push(op);
  else OPERATORS_BY_FIRST.set(first, [op]);
}

// DNA of the lexer, fast path first: ASCII classes are plain char-code tests.
// Whitespace keeps the regex fallback for the non-ASCII spaces `\s` includes.
const isSpace = (ch: string): boolean => {
  const c = ch.charCodeAt(0);
  return c === 32 || c === 9 || c === 10 || c === 13 || c === 11 || c === 12
    || (c > 127 && /\s/.test(ch));
};
const isIdentStart = (ch: string): boolean => {
  const c = ch.charCodeAt(0);
  return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95 || c === 36;
};
const isIdentPart = (ch: string): boolean => {
  const c = ch.charCodeAt(0);
  return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || (c >= 48 && c <= 57) || c === 95 || c === 36;
};
const isDigit = (ch: string): boolean => {
  const c = ch.charCodeAt(0);
  return c >= 48 && c <= 57;
};
const isNumberPart = (ch: string): boolean => {
  const c = ch.charCodeAt(0);
  return (c >= 48 && c <= 57) || (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95 || c === 46;
};

/** The indent bindings captured from the file line a diff line replaces. */
export interface IndentBindings {
  diffIndent?: string;
  indent?: string;
}

/** Lex one line into rigid tokens. Whitespace is dropped. */
export function tokenizeLine(line: unknown, profile?: LangProfile | null): string[] {
  if (profile) {
    const tokens = lexLine(line, profile);
    if (tokens) return tokens;
  }
  const s = String(line ?? '');
  const tokens: string[] = [];
  let i = 0;
  while (i < s.length) {
    const ch = s[i];
    if (isSpace(ch)) { i += 1; continue; }

    // String literals stay one token, so `'a b'` and `'ab'` never unify.
    if (ch === '"' || ch === "'" || ch === '`') {
      const quote = ch;
      let j = i + 1;
      while (j < s.length) {
        if (s[j] === '\\') { j += 2; continue; }
        if (s[j] === quote) { j += 1; break; }
        j += 1;
      }
      tokens.push(s.slice(i, j));
      i = j;
      continue;
    }

    if (isIdentStart(ch)) {
      let j = i + 1;
      while (j < s.length && isIdentPart(s[j])) j += 1;
      tokens.push(s.slice(i, j));
      i = j;
      continue;
    }

    if (isDigit(ch)) {
      let j = i + 1;
      while (j < s.length && isNumberPart(s[j])) j += 1;
      tokens.push(s.slice(i, j));
      i = j;
      continue;
    }

    let op: string | null = null;
    const candidates = OPERATORS_BY_FIRST.get(ch);
    if (candidates) {
      for (const candidate of candidates) {
        if (s.startsWith(candidate, i)) { op = candidate; break; }
      }
    }
    if (op) { tokens.push(op); i += op.length; continue; }

    tokens.push(ch);
    i += 1;
  }
  return tokens;
}

/** A stable key for a line's token sequence. */
export function tokenKey(line: unknown, profile?: LangProfile | null): string {
  return tokenizeLine(line, profile).join('\u0001');
}

/** Do two line blocks have identical token sequences, line for line? */
export function tokenMatches(
  patternLines: readonly string[],
  targetLines: readonly string[],
  profile?: LangProfile | null,
): boolean {
  if (patternLines.length !== targetLines.length) return false;
  for (let i = 0; i < patternLines.length; i += 1) {
    if (tokenKey(patternLines[i], profile) !== tokenKey(targetLines[i], profile)) return false;
  }
  return true;
}

/** Line indices where `patternLines` unifies with a window of `lines`. */
export function findTokenMatches(
  lines: readonly string[],
  patternLines: readonly string[],
  profile?: LangProfile | null,
): number[] {
  const out: number[] = [];
  const n = patternLines.length;
  if (!n || n > lines.length) return out;
  // Key each line once (pattern and haystack), then compare strings. Re-lexing
  // the target window at every offset was O(lines x pattern) line lexes.
  const want = patternLines.map((l) => tokenKey(l, profile));
  const hay = lines.map((l) => tokenKey(l, profile));
  for (let i = 0; i + n <= hay.length; i += 1) {
    let ok = true;
    for (let j = 0; j < n; j += 1) {
      if (hay[i + j] !== want[j]) { ok = false; break; }
    }
    if (ok) out.push(i);
  }
  return out;
}

/** Leading whitespace of a line (the captured indentation binder). */
export function indentOf(line: unknown): string {
  return (String(line).match(/^[ \t]*/) || [''])[0];
}

/** Levenshtein distance over token arrays (integer DP, deterministic). */
export function tokenEditDistance(a: readonly string[], b: readonly string[]): number {
  const n = a.length;
  const m = b.length;
  if (!n) return m;
  if (!m) return n;
  let prev = Array.from({ length: m + 1 }, (_, j) => j);
  for (let i = 1; i <= n; i += 1) {
    const cur = new Array<number>(m + 1);
    cur[0] = i;
    for (let j = 1; j <= m; j += 1) {
      cur[j] = Math.min(
        prev[j]! + 1,
        cur[j - 1]! + 1,
        prev[j - 1]! + (a[i - 1] === b[j - 1] ? 0 : 1),
      );
    }
    prev = cur;
  }
  return prev[m]!;
}

export interface TokenAlignment {
  /** pattern line i corresponds to target line assignment[i]. */
  mapping: number[];
  cost: number;
  permuted: boolean;
}

/**
 * Align two equal-length line blocks by exact min-cost token assignment.
 * Identity/equal token lines have cost 0; mismatched lines cost 1 + token
 * edit distance so a swap is chosen only when it strictly lowers total cost.
 */
export function alignTokenLines(
  patternLines: readonly string[],
  targetLines: readonly string[],
  profile?: LangProfile | null,
): TokenAlignment | null {
  if (patternLines.length !== targetLines.length) return null;
  const n = patternLines.length;
  if (!n) return { mapping: [], cost: 0, permuted: false };
  const pTokens = patternLines.map((l) => tokenizeLine(l, profile));
  const tTokens = targetLines.map((l) => tokenizeLine(l, profile));
  const pKeys = patternLines.map((l) => tokenKey(l, profile));
  const tKeys = targetLines.map((l) => tokenKey(l, profile));
  const matrix: bigint[][] = [];
  for (let i = 0; i < n; i += 1) {
    const row: bigint[] = [];
    for (let j = 0; j < n; j += 1) {
      if (pKeys[i] === tKeys[j]) row.push(0n);
      else row.push(BigInt(1 + tokenEditDistance(pTokens[i]!, tTokens[j]!)));
    }
    matrix.push(row);
  }
  const result = hungarianMinCost(matrix);
  if (!result) return null;
  const permuted = result.assignment.some((j, i) => j !== i);
  return { mapping: result.assignment, cost: Number(result.cost), permuted };
}

export interface PermutedTokenMatch {
  start: number;
  mapping: number[];
  cost: number;
  permuted: boolean;
}

/**
 * Windows whose line multiset matches the pattern's token keys but whose line
 * order differs; aligned by Hungarian assignment. Only permuted windows are
 * returned, ordered by start line.
 */
export function findPermutedTokenMatches(
  lines: readonly string[],
  patternLines: readonly string[],
  profile?: LangProfile | null,
  maxWindows = 64,
): PermutedTokenMatch[] {
  const n = patternLines.length;
  if (!n || n > lines.length) return [];
  const want = patternLines.map((l) => tokenKey(l, profile));
  const hay = lines.map((l) => tokenKey(l, profile));
  const wantCounts = new Map<string, number>();
  for (const k of want) wantCounts.set(k, (wantCounts.get(k) ?? 0) + 1);
  const out: PermutedTokenMatch[] = [];
  for (let start = 0; start + n <= hay.length && out.length < maxWindows; start += 1) {
    const counts = new Map<string, number>();
    let ok = true;
    for (let j = 0; j < n; j += 1) {
      const k = hay[start + j]!;
      const c = (counts.get(k) ?? 0) + 1;
      if (c > (wantCounts.get(k) ?? 0)) { ok = false; break; }
      counts.set(k, c);
    }
    if (!ok) continue;
    const aligned = alignTokenLines(patternLines, lines.slice(start, start + n), profile);
    if (!aligned || !aligned.permuted) continue;
    out.push({ start, mapping: aligned.mapping, cost: aligned.cost, permuted: true });
  }
  return out;
}

/**
 * Re-render a diff line in the target's indentation.
 * `bindings.indent` is the indentation captured from the file line that the
 * diff's own indentation replaces; the relative indent of the new line is kept.
 */
export function renderWithIndent(diffLine: string, bindings?: IndentBindings | null): string {
  const own = indentOf(diffLine);
  const base = bindings?.diffIndent ?? '';
  const target = bindings?.indent ?? '';
  if (base && own.startsWith(base)) return target + diffLine.slice(base.length);
  return target + String(diffLine).replace(/^[ \t]*/, '');
}
