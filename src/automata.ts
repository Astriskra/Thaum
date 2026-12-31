// Regular-language shell path-policy containment.
//
// A glob/path pattern becomes an NFA; acceptance uses subset simulation with a
// bounded state budget. Anything that cannot be decided within the budget — or
// any shell expansion metacharacter — is `unknown`, and shell policy fails
// closed on `unknown`. `*` and `?` do not cross `/`; `**` may cross segments.

import { resolve, relative, isAbsolute, sep } from 'node:path';

export type TransitionChar = string | 'any' | 'seg';

export interface Nfa {
  states: number;
  start: number;
  accepts: Set<number>;
  transitions: Array<Array<{ ch: TransitionChar; to: number }>>;
}

function newState(transitions: Nfa['transitions']): number {
  transitions.push([]);
  return transitions.length - 1;
}

/**
 * Turn a glob (`*`, `?`, `**`, literal chars) into a Thompson-style NFA.
 * Note: a slash after `**` is literal, so `**\/x` requires a directory
 * separator before `x`; use the root `base/**` policy for containment.
 */
export function globToNfa(pattern: string): Nfa {
  const transitions: Nfa['transitions'] = [];
  const start = newState(transitions);
  let cur = start;
  const chars = [...String(pattern)];
  for (let i = 0; i < chars.length; i += 1) {
    const ch = chars[i]!;
    if (ch === '*') {
      if (chars[i + 1] === '*') {
        // `**` crosses directory separators: any sequence (including empty).
        transitions[cur]!.push({ ch: 'any', to: cur });
        i += 1;
      } else {
        // `*` stays within one path segment.
        transitions[cur]!.push({ ch: 'seg', to: cur });
      }
      continue;
    }
    const next = newState(transitions);
    if (ch === '?') transitions[cur]!.push({ ch: 'seg', to: next });
    else transitions[cur]!.push({ ch, to: next });
    cur = next;
  }
  return { states: transitions.length, start, accepts: new Set([cur]), transitions };
}

const COMPILED_NFA = new Map<string, Nfa>();
const COMPILED_NFA_LIMIT = 128;

/** Bounded deterministic cache of compiled glob patterns. */
export function compiledGlob(pattern: string): Nfa {
  const key = String(pattern);
  const hit = COMPILED_NFA.get(key);
  if (hit) return hit;
  const nfa = globToNfa(key);
  if (COMPILED_NFA.size >= COMPILED_NFA_LIMIT) {
    const oldest = COMPILED_NFA.keys().next().value as string | undefined;
    if (oldest !== undefined) COMPILED_NFA.delete(oldest);
  }
  COMPILED_NFA.set(key, nfa);
  return nfa;
}

function step(nfa: Nfa, states: Set<number>, ch: string): Set<number> {
  const next: number[] = [];
  for (const s of states) {
    for (const tr of nfa.transitions[s] ?? []) {
      if (tr.ch === 'any' || (tr.ch === 'seg' && ch !== '/') || tr.ch === ch) next.push(tr.to);
    }
  }
  return new Set(next);
}

export const DEFAULT_NFA_BUDGET = 4096;

/**
 * Decide NFA acceptance with a bounded number of explored states. Returns
 * `unknown` when the budget is exhausted (fail closed at callers).
 */
export function nfaAccepts(
  nfa: Nfa,
  input: string,
  budget: number = DEFAULT_NFA_BUDGET,
): boolean | 'unknown' {
  const limit = Math.max(1, Math.floor(Number(budget) || DEFAULT_NFA_BUDGET));
  let states = new Set<number>([nfa.start]);
  let explored = states.size;
  if (explored > limit) return 'unknown';
  for (const ch of input) {
    states = step(nfa, states, ch);
    explored += Math.max(1, states.size);
    if (explored > limit) return 'unknown';
    if (!states.size) return false;
  }
  for (const s of states) if (nfa.accepts.has(s)) return true;
  return false;
}

export type Containment = 'inside' | 'outside' | 'unknown';

const META = process.platform === 'win32'
  ? /[*?[\]{}$`~\r\n]/
  : /[*?[\]{}$`~\\\r\n]/;

export interface PathContainmentResult {
  verdict: Containment;
  reason: string;
}

/**
 * Decide whether a touched path is provably inside `root`. Shell-expansion
 * metacharacters are undecidable without execution and therefore `unknown`
 * (fail closed); a `..` escape is outside.
 */
export function pathContainmentVerdict(path: string, root: string): PathContainmentResult {
  const raw = String(path ?? '');
  if (!raw) return { verdict: 'unknown', reason: 'empty path' };
  if (META.test(raw)) return { verdict: 'unknown', reason: 'path contains shell-expansion metacharacters or escapes' };
  if (raw.includes('\0')) return { verdict: 'unknown', reason: 'path contains NUL' };
  const base = resolve(root);
  const abs = resolve(base, raw);
  const rel = relative(base, abs);
  if (rel === '') return { verdict: 'inside', reason: 'path is the root itself' };
  if (rel.startsWith('..') || isAbsolute(rel)) {
    return { verdict: 'outside', reason: `resolved path escapes root (${rel.split(sep).slice(0, 2).join('/')})` };
  }
  const baseNorm = base.replace(/\\/g, '/');
  const normalized = abs.replace(/\\/g, '/');
  const basePrefix = baseNorm.endsWith('/') ? baseNorm : `${baseNorm}/`;
  // `base/**` is provably equivalent to the prefix test below.
  if (normalized === baseNorm || normalized.startsWith(basePrefix)) {
    return { verdict: 'inside', reason: 'path is under the root prefix (exact base/** equivalence)' };
  }
  // Fallback for unusual lexical shapes: cached NFA cross-check.
  const policy = compiledGlob(`${baseNorm}/**`);
  const accepted = nfaAccepts(policy, normalized);
  if (accepted === 'unknown') {
    return { verdict: 'unknown', reason: 'root path automaton exceeded its state budget' };
  }
  if (!accepted) {
    return { verdict: 'unknown', reason: 'lexical containment was not accepted by the root automaton' };
  }
  return { verdict: 'inside', reason: 'accepted by root path automaton' };
}
