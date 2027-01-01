// Exact Dempster–Shafer evidence for placements.
//
// A single noisy-channel posterior pretends that every source of evidence is a
// likelihood on one sample space. That is false for heterogeneous signals: a
// `@@` header prior, a content tier, an enclosing-scope match and a journal
// pre-image do not share a likelihood. Dempster–Shafer lets each source state
// only what it actually knows as a basic mass assignment; the unassigned mass
// m(Θ) is the honest "I don't know". Belief and plausibility bound every
// conclusion from both sides, and exact rational arithmetic keeps the whole
// calculation checkable. Conflict is never silently divided away.

import {
  rat, addR, subR, mulR, divR, formatRational,
  type Rational,
} from './posterior.js';
import { proven, unknown, nonEmptyEvidence, type Claim, type EvidenceRef } from './claim.js';

export const THETA = '\u0000Θ';
export type Key = string;
export type MassMap = ReadonlyMap<Key, Rational>;

/** A normalized basic mass assignment plus the conflict accumulated to form it. */
export interface Mass {
  readonly m: MassMap;
  /** cumulative conflict carried through combinations — diagnostic only */
  readonly conflict: Rational;
  /** K of the most recent combination — what Dempster's rule normalized by */
  readonly lastConflict?: Rational;
  /** Evidence sources that contributed mass; duplicate sources warn on combine. */
  readonly sources?: readonly string[];
  /** Non-fatal combination warning, e.g. evidence counted twice. */
  readonly warning?: string;
}

export const ZERO = rat(0n, 1n);
export const ONE = rat(1n, 1n);

/** Sorted ids joined by an escaped private separator; Θ alone means "any placement". */
export function keyOf(ids: readonly string[]): Key {
  const clean = [...new Set(ids.map(String).filter((s) => s.length > 0))].sort();
  return clean.length
    ? `\u0001${clean.map((id) => id.replace(/\u0001/g, '\u0001\u0001')).join('\u0001')}`
    : THETA;
}

export function idsOf(key: Key): string[] {
  if (key === THETA) return [];
  if (!key.startsWith('\u0001')) return key.split('\u0001').filter(Boolean);
  const body = key.slice(1);
  const out: string[] = [];
  let cur = '';
  for (let i = 0; i < body.length; i += 1) {
    const ch = body[i]!;
    if (ch !== '\u0001') { cur += ch; continue; }
    if (body[i + 1] === '\u0001') { cur += '\u0001'; i += 1; continue; }
    out.push(cur);
    cur = '';
  }
  out.push(cur);
  return out.filter((id) => id.length > 0);
}

export function universal(key: Key): boolean {
  return key === THETA;
}

/** No evidence at all: m(Θ) = 1. */
export function vacuous(): Mass {
  return { m: new Map([[THETA, ONE]]), conflict: ZERO };
}

/** A deterministic seed: all committed mass is placed on one set of ids. */
export function focused(ids: readonly string[], w: Rational = ONE, source?: string): Mass {
  const clean = [...new Set(ids.map(String).filter(Boolean))].sort();
  if (!clean.length) return vacuous();
  const normalized = rat(w.num, w.den);
  const weight = normalized.num < 0n ? ZERO : (normalized.num > normalized.den ? ONE : normalized);
  if (weight.num <= 0n) return vacuous();
  const rows: Array<[Key, Rational]> = [[keyOf(clean), weight]];
  const rest = subR(ONE, weight);
  if (rest.num > 0n) rows.push([THETA, rest]);
  return {
    m: new Map(rows),
    conflict: ZERO,
    ...(source ? { sources: [source] } : {}),
  };
}

function intersectKeys(a: Key, b: Key): Key | null {
  if (a === THETA) return b;
  if (b === THETA) return a;
  if (a === b) return a;
  const aset = new Set(idsOf(a));
  const common = idsOf(b).filter((id) => aset.has(id));
  return common.length ? keyOf(common) : null;
}

function normalizeMap(acc: Map<Key, Rational>): Map<Key, Rational> {
  let total = ZERO;
  for (const v of acc.values()) total = addR(total, v);
  if (total.num <= 0n) return new Map([[THETA, ONE]]);
  const out = new Map<Key, Rational>();
  for (const [k, v] of acc) {
    if (v.num > 0n) out.set(k, divR(v, total));
  }
  return out.size ? out : new Map([[THETA, ONE]]);
}

/**
 * Dempster's rule of combination, exact. Returns normalized mass and the raw
 * conflict mass K. Total conflict is refused as vacuous mass with conflict 1;
 * callers must never divide by 1-K silently.
 */
export function combine(a: Mass, b: Mass): { mass: Mass; conflict: Rational; pairwiseK: Rational } {
  const acc = new Map<Key, Rational>();
  let K = ZERO;
  for (const [ka, ma] of a.m) {
    if (ma.num <= 0n) continue;
    for (const [kb, mb] of b.m) {
      if (mb.num <= 0n) continue;
      const p = mulR(ma, mb);
      if (p.num <= 0n) continue;
      const inter = intersectKeys(ka, kb);
      if (inter === null) { K = addR(K, p); continue; }
      acc.set(inter, addR(acc.get(inter) ?? ZERO, p));
    }
  }
  const cumulative = addR(addR(a.conflict, b.conflict), K);
  const sourcesA = a.sources ?? [];
  const sourcesB = b.sources ?? [];
  const shared = [...new Set(sourcesA.filter((s) => sourcesB.includes(s)))].sort();
  const sources = [...new Set([...sourcesA, ...sourcesB])].sort();
  const prevWarning = [a.warning, b.warning].filter(Boolean).join('; ');
  const warningParts = [
    ...(prevWarning ? [prevWarning] : []),
    ...(shared.length ? [`evidence counted twice: ${shared.join(', ')}`] : []),
  ];
  const extra = {
    ...(sources.length ? { sources } : {}),
    ...(warningParts.length ? { warning: warningParts.join('; ') } : {}),
  };
  // Dempster's rule normalizes by 1-K for THIS combination only; cumulative
  // input conflict is diagnostic and must not trigger a false total-conflict.
  const norm = addR(ONE, { num: -K.num, den: K.den });
  if (norm.num <= 0n) {
    return {
      mass: { m: new Map([[THETA, ONE]]), conflict: cumulative, lastConflict: K, ...extra },
      conflict: K,
      pairwiseK: K,
    };
  }
  return {
    mass: { m: normalizeMap(acc), conflict: cumulative, lastConflict: K, ...extra },
    conflict: K,
    pairwiseK: K,
  };
}

/** Belief in singleton `c`: mass assigned exactly to {c}. */
export function belief(m: Mass, c: string): Rational {
  return m.m.get(keyOf([c])) ?? m.m.get(c) ?? ZERO;
}

/** Plausibility in singleton `c`: all mass whose focal set contains c. */
export function plausibility(m: Mass, c: string): Rational {
  let sum = ZERO;
  for (const [key, value] of m.m) {
    if (key === THETA || idsOf(key).includes(c)) sum = addR(sum, value);
  }
  return sum;
}

/** Uncommitted mass m(Θ). */
export function vacuity(m: Mass): Rational {
  return m.m.get(THETA) ?? ZERO;
}

/** All candidate ids appearing in any focal set (never Θ itself). */
export function candidateIds(m: Mass): string[] {
  const set = new Set<string>();
  for (const key of m.m.keys()) for (const id of idsOf(key)) set.add(id);
  return [...set].sort();
}

export interface DecisionOptions {
  minBelief: Rational;
  maxConflict: Rational;
  /** Above this uncommitted mass the result is unknown; default 1 (all vacuous). */
  maxVacuity?: Rational;
  /** Require top belief to strictly dominate every rival's plausibility; default true. */
  requireDominance?: boolean;
  /** Optional extra evidence refs attached to a proven decision. */
  evidence?: readonly EvidenceRef[];
  about?: readonly string[];
}

export interface Decision {
  /** The certified placement; null whenever the claim is not proven. */
  top: string | null;
  /** Leading candidate id for diagnostics even when top is refused. */
  candidate: string | null;
  interval: { bel: Rational; pl: Rational };
  /** Exact width of the top belief interval (pl − bel). */
  intervalWidth: Rational;
  /** Cumulative conflict carried by the mass (diagnostic and thresholded). */
  conflict: Rational;
  /** Conflict of the most recent combination (normalization hazard). */
  lastConflict?: Rational;
  vacuity: Rational;
  sources?: readonly string[];
  warning?: string;
  /** Candidate intervals used to choose the top, deterministic order. */
  candidates: Array<{ id: string; bel: Rational; pl: Rational }>;
  claim: Claim<string>;
}

/**
 * Turn a mass assignment into the existing six-state Claim. `proven` requires
 * belief ≥ minBelief, plausibility above belief's uncertainty window, low
 * conflict, not-too-vacuous mass, and names the exact belief/plausibility
 * evidence. Every refusal remains `unknown` with a concrete reason.
 */
export function decide(m: Mass, o: DecisionOptions): Decision {
  const checkOption = (name: string, value: Rational): Rational => {
    const p = rat(value.num, value.den);
    if (p.num < 0n || p.num > p.den) throw new RangeError(`${name} must be within [0, 1]`);
    return p;
  };
  const minBelief = checkOption('minBelief', o.minBelief);
  const maxConflict = checkOption('maxConflict', o.maxConflict);
  const maxVacuity = checkOption('maxVacuity', o.maxVacuity ?? ONE);
  const cumulative = m.conflict;
  const lastConflict = m.lastConflict ?? cumulative;
  const vac = vacuity(m);
  const ids = candidateIds(m);
  const candidates = ids.map((id) => ({ id, bel: belief(m, id), pl: plausibility(m, id) }))
    .sort((a, b) => {
      const cmpPl = a.pl.num * b.pl.den - b.pl.num * a.pl.den;
      if (cmpPl !== 0n) return cmpPl > 0n ? -1 : 1;
      const cmpBel = a.bel.num * b.bel.den - b.bel.num * a.bel.den;
      if (cmpBel !== 0n) return cmpBel > 0n ? -1 : 1;
      return a.id.localeCompare(b.id);
    });
  const top = candidates[0] ?? null;
  const interval = top ? { bel: top.bel, pl: top.pl } : { bel: ZERO, pl: ZERO };
  const intervalWidth = subR(interval.pl, interval.bel);
  const about = o.about ? [...o.about] : [];
  const claimOpts = { about };
  const common = {
    interval,
    intervalWidth,
    conflict: cumulative,
    lastConflict,
    vacuity: vac,
    candidates,
    ...(m.sources?.length ? { sources: m.sources } : {}),
    ...(m.warning ? { warning: m.warning } : {}),
  };
  const conflictExceeded = cumulative.num * maxConflict.den > maxConflict.num * cumulative.den
    || lastConflict.num * maxConflict.den > maxConflict.num * lastConflict.den;

  if (vac.num * maxVacuity.den > maxVacuity.num * vac.den) {
    return {
      ...common, top: null, candidate: top?.id ?? null,
      claim: unknown<string>('no evidence: the mass is entirely vacuous', claimOpts),
    };
  }
  if (conflictExceeded) {
    return {
      ...common, top: null, candidate: top?.id ?? null,
      claim: unknown<string>(
        `conflicting evidence (cumulative ${formatRational(cumulative)}, last combination ${formatRational(lastConflict)}; threshold ${formatRational(maxConflict)})`,
        claimOpts,
      ),
    };
  }
  if (!top) {
    return {
      ...common, top: null, candidate: null,
      claim: unknown<string>(vac.num === vac.den ? 'no evidence: the mass is entirely vacuous' : 'no candidate placement has any committed mass', claimOpts),
    };
  }
  if (top.bel.num * minBelief.den < minBelief.num * top.bel.den) {
    return {
      ...common, top: null, candidate: top.id,
      claim: unknown<string>(
        `top candidate ${top.id} is plausible (${formatRational(top.pl)}) but only believed at ${formatRational(top.bel)} (< ${formatRational(minBelief)})`,
        claimOpts,
      ),
    };
  }
  const requireDominance = o.requireDominance !== false;
  const rival = candidates.slice(1).reduce((maxPl, c) => (
    c.pl.num * maxPl.den > maxPl.num * c.pl.den ? c.pl : maxPl
  ), ZERO);
  if (requireDominance && rival.num > 0n && top.bel.num * rival.den <= rival.num * top.bel.den) {
    return {
      ...common, top: null, candidate: top.id,
      claim: unknown<string>(
        `top candidate ${top.id} is not dominant: bel ${formatRational(top.bel)} ≤ rival pl ${formatRational(rival)}`,
        claimOpts,
      ),
    };
  }
  const evidence = nonEmptyEvidence([
    ...(o.evidence ?? []),
    {
      kind: 'belief',
      id: top.id,
      note: `bel ${formatRational(top.bel)}, pl ${formatRational(top.pl)}, width ${formatRational(intervalWidth)}, conflict ${formatRational(cumulative)}, lastConflict ${formatRational(lastConflict)}, vacuous ${formatRational(vac)}${m.warning ? `, warning ${m.warning}` : ''}`,
    },
  ], 'belief decision');
  return {
    ...common, top: top.id, candidate: top.id,
    claim: proven(top.id, evidence, claimOpts),
  };
}

/** JSON-safe view for diagnostics and tests (bigints become strings). */
export function decisionJson(d: Decision): Record<string, unknown> {
  return {
    top: d.top,
    candidate: d.candidate,
    interval: { bel: `${d.interval.bel.num}/${d.interval.bel.den}`, pl: `${d.interval.pl.num}/${d.interval.pl.den}` },
    intervalWidth: `${d.intervalWidth.num}/${d.intervalWidth.den}`,
    conflict: `${d.conflict.num}/${d.conflict.den}`,
    ...(d.lastConflict ? { lastConflict: `${d.lastConflict.num}/${d.lastConflict.den}` } : {}),
    vacuity: `${d.vacuity.num}/${d.vacuity.den}`,
    ...(d.sources?.length ? { sources: d.sources } : {}),
    ...(d.warning ? { warning: d.warning } : {}),
    claim: { status: d.claim.status, reason: d.claim.reason ?? null, evidence: d.claim.evidence },
    candidates: d.candidates.map((c) => ({
      id: c.id,
      bel: `${c.bel.num}/${c.bel.den}`,
      pl: `${c.pl.num}/${c.pl.den}`,
    })),
  };
}
