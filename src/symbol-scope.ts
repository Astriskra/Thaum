// Symbol-scoped occurrence lookup backed by the existing language providers.
//
// When a caller asks for replacements inside one declaration (`in function
// parseIntent`, `in class Foo`), this module returns only proof-backed
// references inside that declaration's span. If no provider or symbol matches,
// callers fall back to their heuristic path and label it honestly.

import { defaultRegistry } from './lang-provider.js';
import { record } from './metrics.js';

export interface ScopedMatch {
  path: string;
  start: number;
  end: number;
  line: number;
  scope: string;
  kind?: string;
}

function lineOf(text: string, offset: number): number {
  let line = 1;
  for (let i = 0; i < offset && i < text.length; i += 1) {
    if (text[i] === '\n') line += 1;
  }
  return line;
}

/** References to `needle` inside the named declaration in one file. */
export function referencesInSymbol(
  path: string,
  text: string,
  needle: string,
  symbol: string,
): { matches: ScopedMatch[]; reason?: string; kind?: string; startLine?: number; endLine?: number } {
  const provider = defaultRegistry().forFile(path);
  if (!provider) {
    try { record('scope.heuristic'); } catch { /* metrics are best effort */ }
    return { matches: [], reason: 'no symbol provider for this language' };
  }
  const analysis = provider.analyze([{ path, text }]);
  const span = analysis.symbols.find((s) => s.name === symbol);
  if (!span) {
    try { record('scope.unresolved'); } catch { /* metrics are best effort */ }
    return { matches: [], reason: `symbol ${symbol} not found` };
  }
  const matches: ScopedMatch[] = [];
  for (const ref of analysis.references) {
    if (ref.kind !== 'reference' && ref.kind !== 'shorthand') continue;
    if (ref.start < span.start || ref.end > span.end) continue;
    if (text.slice(ref.start, ref.end) !== needle) continue;
    matches.push({
      path,
      start: ref.start,
      end: ref.end,
      line: ref.line || lineOf(text, ref.start),
      scope: symbol,
      kind: span.kind,
    });
  }
  matches.sort((a, b) => a.start - b.start);
  try { record(matches.length ? 'scope.resolved' : 'scope.unresolved'); } catch { /* metrics are best effort */ }
  return {
    matches,
    kind: span.kind,
    startLine: span.line || lineOf(text, span.start),
    endLine: lineOf(text, Math.max(span.start, span.end - 1)),
  };
}

/** Build an exact, scoped replace op if the provider proves exactly one match. */
export function scopedReplaceResult(
  path: string,
  text: string,
  needle: string,
  replacement: string,
  symbol: string,
): {
  ok: boolean;
  matches: ScopedMatch[];
  nextText?: string;
  reason?: string;
  scope?: { symbol: string; kind: string; startLine: number; endLine: number };
} {
  const found = referencesInSymbol(path, text, needle, symbol);
  if (found.reason) return { ok: false, matches: [], reason: found.reason };
  if (!found.matches.length) {
    return { ok: false, matches: [], reason: `no occurrence of "${needle}" inside ${found.kind || 'symbol'} ${symbol}` };
  }
  const scope = found.kind && found.startLine !== undefined && found.endLine !== undefined
    ? { symbol, kind: found.kind, startLine: found.startLine, endLine: found.endLine }
    : undefined;
  if (found.matches.length !== 1) {
    return {
      ok: false,
      matches: found.matches,
      reason: `${found.matches.length} occurrences of "${needle}" inside ${found.kind || 'symbol'} ${symbol}; ask which one`,
      ...(scope ? { scope } : {}),
    };
  }
  const match = found.matches[0]!;
  const nextText = `${text.slice(0, match.start)}${replacement}${text.slice(match.end)}`;
  return { ok: true, matches: found.matches, nextText, ...(scope ? { scope } : {}) };
}
