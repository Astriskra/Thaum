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
  if (hit) {
    COMPILED_NFA.delete(key);
    COMPILED_NFA.set(key, hit);
    return hit;
  }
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

/** Glob acceptance with a bounded NFA simulation. */
export function globMatches(pattern: string, input: string, budget: number = DEFAULT_NFA_BUDGET): boolean | 'unknown' {
  return nfaAccepts(compiledGlob(pattern), String(input ?? ''), budget);
}

function transitionMatches(ch: TransitionChar, literal: string): boolean {
  if (ch === 'any') return true;
  if (ch === 'seg') return literal !== '/';
  return ch === literal;
}

function compatibleTransition(a: TransitionChar, b: TransitionChar): boolean {
  if (a === 'any' || b === 'any') return true;
  if (a === 'seg' && b === 'seg') return true;
  if (a === 'seg') return typeof b === 'string' ? b !== '/' : false;
  if (b === 'seg') return typeof a === 'string' ? a !== '/' : false;
  return a === b;
}

/**
 * Do two glob languages share at least one string? Bounded product search over
 * the two NFAs; returns 'unknown' when the pair budget is exhausted.
 */
export function globIntersects(
  a: string,
  b: string,
  budget: number = DEFAULT_NFA_BUDGET,
): boolean | 'unknown' {
  const na = globToNfa(String(a ?? ''));
  const nb = globToNfa(String(b ?? ''));
  const limit = Math.max(1, Math.floor(Number(budget) || DEFAULT_NFA_BUDGET));
  const seen = new Set<string>();
  const queue: Array<[number, number]> = [[na.start, nb.start]];
  const key = (x: number, y: number) => `${x},${y}`;
  seen.add(key(na.start, nb.start));
  for (let head = 0; head < queue.length; head += 1) {
    const [x, y] = queue[head]!;
    if (na.accepts.has(x) && nb.accepts.has(y)) return true;
    for (const ta of na.transitions[x] ?? []) {
      for (const tb of nb.transitions[y] ?? []) {
        if (!compatibleTransition(ta.ch, tb.ch)) continue;
        const k = key(ta.to, tb.to);
        if (seen.has(k)) continue;
        if (seen.size >= limit) return 'unknown';
        seen.add(k);
        queue.push([ta.to, tb.to]);
      }
    }
  }
  return false;
}

interface Dfa {
  start: string;
  accepts: Set<string>;
  transitions: Map<string, Map<string, string>>;
}

function alphabetFor(...nfas: Nfa[]): string[] {
  const literals = new Set<string>();
  for (const nfa of nfas) {
    for (const row of nfa.transitions) {
      for (const tr of row) if (typeof tr.ch === 'string') literals.add(tr.ch);
    }
  }
  const out = [...literals].sort();
  if (!literals.has('/')) out.push('/');
  const candidates = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_';
  let other = '';
  for (const ch of candidates) if (!literals.has(ch) && ch !== '/') { other = ch; break; }
  if (!other) other = '\u0001';
  out.push(other);
  return out;
}

function subsetStep(nfa: Nfa, states: readonly number[], literal: string): number[] {
  const next = new Set<number>();
  for (const s of states) {
    for (const tr of nfa.transitions[s] ?? []) {
      if (transitionMatches(tr.ch, literal)) next.add(tr.to);
    }
  }
  return [...next].sort((a, b) => a - b);
}

function determinize(nfa: Nfa, alphabet: readonly string[], budget: number): Dfa | null {
  const key = (states: readonly number[]) => states.join(',');
  const startStates = [nfa.start];
  const startKey = key(startStates);
  const transitions = new Map<string, Map<string, string>>();
  const accepts = new Set<string>();
  const queue: number[][] = [startStates];
  const seen = new Set<string>([startKey]);
  for (let head = 0; head < queue.length; head += 1) {
    const states = queue[head]!;
    const k = key(states);
    if (states.some((s) => nfa.accepts.has(s))) accepts.add(k);
    const row = new Map<string, string>();
    for (const ch of alphabet) {
      const next = subsetStep(nfa, states, ch);
      const nk = key(next);
      row.set(ch, nk);
      if (next.length && !seen.has(nk)) {
        if (seen.size >= budget) return null;
        seen.add(nk);
        queue.push(next);
      }
    }
    transitions.set(k, row);
  }
  return { start: startKey, accepts, transitions };
}

/**
 * Language containment: is every string matched by `inner` also matched by
 * `outer`? On-the-fly product search over NFA subset states with an antichain
 * of maximal-difficulty pairs; returns 'unknown' when the budget is exhausted
 * rather than guessing. Does not determinize either automaton up front.
 */
export function globContains(
  outer: string,
  inner: string,
  budget: number = DEFAULT_NFA_BUDGET,
): boolean | 'unknown' {
  const nOuter = globToNfa(String(outer ?? ''));
  const nInner = globToNfa(String(inner ?? ''));
  const limit = Math.max(1, Math.floor(Number(budget) || DEFAULT_NFA_BUDGET));
  const alphabet = alphabetFor(nOuter, nInner);
  const key = (a: readonly number[], b: readonly number[]) => `${a.join(',')}\u0000${b.join(',')}`;
  const subset = (x: readonly number[], y: readonly number[]): boolean => {
    if (x.length > y.length) return false;
    let j = 0;
    for (const v of x) {
      while (j < y.length && y[j]! < v) j += 1;
      if (j >= y.length || y[j] !== v) return false;
      j += 1;
    }
    return true;
  };
  const queue: Array<{ a: number[]; b: number[] }> = [{ a: [nInner.start], b: [nOuter.start] }];
  const seen = new Set<string>([key(queue[0]!.a, queue[0]!.b)]);
  // Antichain of maximal-difficulty visited pairs: a larger inner subset and a
  // smaller outer subset is more promising for finding a counterexample. Any
  // counterexample suffix from an easier pair is also one from the harder pair,
  // so a visited harder pair subsumes the easier one.
  const hard: Array<{ a: number[]; b: number[] }> = [{ a: queue[0]!.a, b: queue[0]!.b }];
  for (let head = 0; head < queue.length; head += 1) {
    const { a, b } = queue[head]!;
    if (a.some((s) => nInner.accepts.has(s)) && !b.some((s) => nOuter.accepts.has(s))) return false;
    for (const ch of alphabet) {
      const na = subsetStep(nInner, a, ch);
      if (!na.length) continue;
      const nb = subsetStep(nOuter, b, ch);
      const k = key(na, nb);
      if (seen.has(k)) continue;
      // Skip when an existing harder pair covers this easier one:
      // harder.inner ⊇ new.inner and harder.outer ⊆ new.outer.
      if (hard.some((h) => subset(na, h.a) && subset(h.b, nb))) continue;
      if (seen.size >= limit) return 'unknown';
      seen.add(k);
      for (let i = hard.length - 1; i >= 0; i -= 1) {
        const h = hard[i]!;
        // Remove an easier pair covered by the new harder pair.
        if (subset(h.a, na) && subset(nb, h.b)) hard.splice(i, 1);
      }
      hard.push({ a: na, b: nb });
      queue.push({ a: na, b: nb });
    }
  }
  return true;
}
void determinize;
void globIntersects;

/** Equivalence of two glob languages, bounded and fail-closed. */
export function globEquivalent(
  a: string,
  b: string,
  budget: number = DEFAULT_NFA_BUDGET,
): boolean | 'unknown' {
  const ab = globContains(a, b, budget);
  if (ab === 'unknown') return 'unknown';
  const ba = globContains(b, a, budget);
  if (ba === 'unknown') return 'unknown';
  return ab && ba;
}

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
    if (states.size > explored) explored = states.size;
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
  /** Resolved absolute path when lexical resolution was possible. */
  abs?: string;
}

/**
 * Shared lexical containment decision. `rejectMeta` keeps shell-policy
 * containment fail-closed on expansion metacharacters; filesystem callers that
 * accept literal shell-looking names can disable that check and add realpath
 * verification themselves.
 */
export function resolveContainedPath(
  path: string,
  root: string,
  opts: { rejectMeta?: boolean } = {},
): PathContainmentResult {
  const raw = String(path ?? '');
  if (!raw) return { verdict: 'unknown', reason: 'empty path' };
  if (opts.rejectMeta !== false && META.test(raw)) {
    return { verdict: 'unknown', reason: 'path contains shell-expansion metacharacters or escapes' };
  }
  if (raw.includes('\0')) return { verdict: 'unknown', reason: 'path contains NUL' };
  const base = resolve(root);
  const abs = resolve(base, raw);
  const rel = relative(base, abs);
  if (rel === '') return { verdict: 'inside', reason: 'path is the root itself', abs };
  if (rel === '..' || rel.startsWith(`..${sep}`) || isAbsolute(rel)) {
    return { verdict: 'outside', reason: `resolved path escapes root (${rel.split(sep).slice(0, 2).join('/')})`, abs };
  }
  const baseNorm = base.replace(/\\/g, '/');
  const normalized = abs.replace(/\\/g, '/');
  const basePrefix = baseNorm.endsWith('/') ? baseNorm : `${baseNorm}/`;
  // `base/**` is provably equivalent to the prefix test below; no glob
  // interpolation of the root is needed.
  if (normalized === baseNorm || normalized.startsWith(basePrefix)) {
    return { verdict: 'inside', reason: 'path is under the root prefix (exact base/** equivalence)', abs };
  }
  return { verdict: 'unknown', reason: 'resolved path is not under the declared root prefix', abs };
}

/**
 * Decide whether a touched path is provably inside `root`. Shell-expansion
 * metacharacters are undecidable without execution and therefore `unknown`
 * (fail closed); a `..` escape is outside.
 */
export function pathContainmentVerdict(path: string, root: string): PathContainmentResult {
  return resolveContainedPath(path, root, { rejectMeta: true });
}
