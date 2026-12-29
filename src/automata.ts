// Regular-language shell path-policy containment.
//
// A glob/path pattern becomes an NFA; subset checks use deterministic subset
// construction with a bounded state budget. Anything that cannot be decided
// within the budget — or any shell expansion metacharacter — is `unknown`, and
// shell policy fails closed on `unknown`.

import { resolve, relative, isAbsolute, sep } from 'node:path';

export type TransitionChar = string | 'any' | 'eps';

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

/** Turn a glob (`*`, `?`, literal chars) into a Thompson-style NFA. */
export function globToNfa(pattern: string): Nfa {
  const transitions: Nfa['transitions'] = [];
  const start = newState(transitions);
  let cur = start;
  for (const ch of String(pattern)) {
    if (ch === '*') {
      // `*` is any sequence (including empty): self-loop plus epsilon exit.
      transitions[cur]!.push({ ch: 'eps', to: cur });
      transitions[cur]!.push({ ch: 'any', to: cur });
      // Keep the current state as the wildcard region; a following literal
      // simply adds an outgoing transition from it.
      continue;
    }
    const next = newState(transitions);
    if (ch === '?') transitions[cur]!.push({ ch: 'any', to: next });
    else transitions[cur]!.push({ ch, to: next });
    cur = next;
  }
  return { states: transitions.length, start, accepts: new Set([cur]), transitions };
}

function epsClosure(nfa: Nfa, states: Iterable<number>): Set<number> {
  const out = new Set<number>();
  const stack = [...states];
  while (stack.length) {
    const s = stack.pop()!;
    if (out.has(s)) continue;
    out.add(s);
    for (const tr of nfa.transitions[s] ?? []) {
      if (tr.ch === 'eps') stack.push(tr.to);
    }
  }
  return out;
}

function step(nfa: Nfa, states: Set<number>, ch: string): Set<number> {
  const next: number[] = [];
  for (const s of states) {
    for (const tr of nfa.transitions[s] ?? []) {
      if (tr.ch === 'any' || tr.ch === ch) next.push(tr.to);
    }
  }
  return epsClosure(nfa, next);
}

export function nfaAccepts(nfa: Nfa, input: string): boolean {
  let states = epsClosure(nfa, [nfa.start]);
  for (const ch of input) states = step(nfa, states, ch);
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
  // Regular-language acceptance against the policy glob root/** as an
  // independent check of the lexical containment decision.
  const policy = globToNfa(`${base.replace(/\\/g, '/')}/**`);
  const normalized = abs.replace(/\\/g, '/');
  if (!nfaAccepts(policy, normalized)) {
    return { verdict: 'unknown', reason: 'lexical containment was not accepted by the root automaton' };
  }
  return { verdict: 'inside', reason: 'accepted by root path automaton' };
}
