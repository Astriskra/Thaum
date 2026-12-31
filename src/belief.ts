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
  rat, addR, mulR, divR, formatRational,
  type Rational,
} from './posterior.js';
import { proven, unknown, type Claim, type EvidenceRef } from './claim.js';

export const THETA = '*';
export type Key = string;
export type MassMap = ReadonlyMap<Key, Rational>;

/** A normalized basic mass assignment plus the conflict accumulated to form it. */
export interface Mass {
  readonly m: MassMap;
  /** cumulative conflict carried through combinations — diagnostic only */
  readonly conflict: Rational;
  /** K of the most recent combination — what Dempster's rule normalized by */
  readonly lastConflict?: Rational;
}

export const ZERO = rat(0n, 1n);
export const ONE = rat(1n, 1n);

/** Sorted ids joined by a private separator; Θ alone means "any placement". */
export function keyOf(ids: readonly string[]): Key {
  const clean = [...new Set(ids.map(String).filter((s) => s.length > 0))].sort();
  return clean.length ? clean.join('\u0001') : THETA;
}

export function idsOf(key: Key): string[] {
  return key === THETA ? [] : key.split('\u0001').filter(Boolean);
}

export function universal(key: Key): boolean {
  return key === THETA;
}

/** No evidence at all: m(Θ) = 1. */
export function vacuous(): Mass {
  return { m: new Map([[THETA, ONE]]), conflict: ZERO };
}

/** A deterministic seed: all committed mass is placed on one set of ids. */
export function focused(ids: readonly string[], w: Rational = ONE): Mass {
  const clean = [...new Set(ids.map(String).filter(Boolean))].sort();
  if (!clean.length) return vacuous();
  const weight = w.num < 0n ? ZERO : (w.num > w.den ? ONE : w);
  if (weight.num <= 0n) return vacuous();
  const rows: Array<[Key, Rational]> = [[keyOf(clean), weight]];
  const rest = addR(ONE, { num: -weight.num, den: weight.den });
  if (rest.num > 0n) rows.push([THETA, rest]);
  return { m: new Map(rows), conflict: ZERO };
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
export function combine(a: Mass, b: Mass): { mass: Mass; conflict: Rational } {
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
  // Dempster's rule normalizes by 1-K for THIS combination only; cumulative
  // input conflict is diagnostic and must not trigger a false total-conflict.
  const norm = addR(ONE, { num: -K.num, den: K.den });
  if (norm.num <= 0n) {
    return {
      mass: { m: new Map([[THETA, ONE]]), conflict: cumulative, lastConflict: K },
      conflict: K,
    };
  }
  return {
    mass: { m: normalizeMap(acc), conflict: cumulative, lastConflict: K },
    conflict: K,
  };
}

/** Belief in singleton `c`: mass assigned exactly to {c}. */
export function belief(m: Mass, c: string): Rational {
  return m.m.get(keyOf([c])) ?? ZERO;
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
  /** Optional extra evidence refs attached to a proven decision. */
  evidence?: readonly EvidenceRef[];
  about?: readonly string[];
}

export interface Decision {
  top: string | null;
  interval: { bel: Rational; pl: Rational };
  conflict: Rational;
  vacuity: Rational;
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
  const conflict = m.lastConflict ?? m.conflict;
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
  const about = o.about ? [...o.about] : [];
  const claimOpts = { about };
  const maxVacuity = o.maxVacuity ?? ONE;

  if (vac.num * maxVacuity.den >= maxVacuity.num * vac.den) {
    return {
      top: null, interval, conflict, vacuity: vac, candidates,
      claim: unknown<string>('no evidence: the mass is entirely vacuous', claimOpts),
    };
  }
  if (conflict.num * o.maxConflict.den >= o.maxConflict.num * conflict.den) {
    return {
      top: top?.id ?? null, interval, conflict, vacuity: vac, candidates,
      claim: unknown<string>(`conflicting evidence (conflict ${formatRational(conflict)} >= ${formatRational(o.maxConflict)})`, claimOpts),
    };
  }
  if (!top) {
    return {
      top: null, interval, conflict, vacuity: vac, candidates,
      claim: unknown<string>('no candidate placement has any committed mass', claimOpts),
    };
  }
  if (top.bel.num * o.minBelief.den < o.minBelief.num * top.bel.den) {
    return {
      top: top.id, interval, conflict, vacuity: vac, candidates,
      claim: unknown<string>(
        `top candidate ${top.id} is plausible (${formatRational(top.pl)}) but only believed at ${formatRational(top.bel)} (< ${formatRational(o.minBelief)})`,
        claimOpts,
      ),
    };
  }
  const evidence: EvidenceRef[] = [
    ...(o.evidence ?? []),
    {
      kind: 'belief',
      id: top.id,
      note: `bel ${formatRational(top.bel)}, pl ${formatRational(top.pl)}, conflict ${formatRational(conflict)}, vacuous ${formatRational(vac)}`,
    },
  ];
  return {
    top: top.id, interval, conflict, vacuity: vac, candidates,
    claim: proven(top.id, evidence, claimOpts),
  };
}

/** JSON-safe view for diagnostics and tests (bigints become strings). */
export function decisionJson(d: Decision): Record<string, unknown> {
  return {
    top: d.top,
    interval: { bel: `${d.interval.bel.num}/${d.interval.bel.den}`, pl: `${d.interval.pl.num}/${d.interval.pl.den}` },
    conflict: `${d.conflict.num}/${d.conflict.den}`,
    vacuity: `${d.vacuity.num}/${d.vacuity.den}`,
    claim: { status: d.claim.status, reason: d.claim.reason ?? null, evidence: d.claim.evidence },
    candidates: d.candidates.map((c) => ({
      id: c.id,
      bel: `${c.bel.num}/${c.bel.den}`,
      pl: `${c.pl.num}/${c.pl.den}`,
    })),
  };
}
