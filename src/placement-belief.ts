// Multi-source placement belief: one frame, heterogeneous evidence.
//
// Content tiers, an @@ header prior, a noisy-channel alignment distribution and
// a journal pre-image do not live on a common likelihood. Each contributes a
// basic mass assignment over candidate line placements; Dempster's rule yields
// belief/plausibility intervals and an explicit conflict mass instead of one
// model's posterior being mislabelled as joint truth.

import {
  rat, addR, subR, mulR, divR, compareRationals, formatRational,
  type Rational,
} from './posterior.js';
import {
  focused, vacuous, combine, decide, belief, plausibility, vacuity,
  type Mass, type Decision,
} from './belief.js';
import type { LocateResult } from './types.js';

export interface BelPolicyShape {
  startOld?: number | null;
  driftWindow?: number;
}

export interface BellPlacementInput {
  /** Unique 0-based line placements from the content tier. */
  placements: readonly number[];
  /** Content tier kind: exact/loose/collapsed/unified/fuzzy/alignment/none. */
  tier: string;
  /** 1-based @@ header line, when present. */
  startOld?: number | null;
  driftWindow?: number;
  /** Noisy-channel alignment distribution over 0-based line starts. */
  alignment?: ReadonlyArray<{ start: number; p: Rational }>;
  /** Pre-image text placements when the journal supplies one. */
  basePlacements?: readonly number[];
  /** Optional evidence about the outer scope matching the same candidate set. */
  scopeMatches?: readonly number[];
}

export interface PlacementEvidence {
  mass: Mass;
  decision: Decision;
  conflict: Rational;
  vacuity: Rational;
  sources: string[];
  conflictReason?: string;
  top?: string;
  belief?: Rational;
  plausibility?: Rational;
}

const LINE = (n: number): string => `line:${n}`;

function tierWeight(tier: string): Rational | null {
  switch (String(tier || '').toLowerCase()) {
    case 'exact': return rat(4n, 5n);
    case 'loose': return rat(3n, 4n);
    case 'collapsed': return rat(2n, 3n);
    case 'unified': return rat(3n, 5n);
    case 'fuzzy': return rat(1n, 2n);
    case 'alignment': return rat(3n, 5n);
    default: return null;
  }
}

function distributionMass(
  entries: ReadonlyArray<{ id: string; weight: Rational }>,
  alpha: Rational,
): Mass {
  // Normalize total weight first; then commit alpha across singleton sets and
  // leave 1-alpha uncommitted. This is a valid BPA, not a joint likelihood.
  let total = rat(0n, 1n);
  for (const e of entries) if (e.weight.num > 0n) total = addR(total, e.weight);
  if (total.num <= 0n) return vacuous();
  const m = new Map<string, Rational>();
  let committed = rat(0n, 1n);
  for (const e of entries) {
    if (e.weight.num <= 0n) continue;
    const share = mulR(alpha, divR(e.weight, total));
    if (share.num <= 0n) continue;
    const prev = m.get(e.id) ?? rat(0n, 1n);
    m.set(e.id, addR(prev, share));
    committed = addR(committed, share);
  }
  const rest = subR(rat(1n, 1n), committed);
  if (rest.num > 0n) m.set('*', rest);
  return { m, conflict: rat(0n, 1n) };
}

/**
 * Build and combine the placement BPAs. Never throws for ordinary inputs; an
 * invalid/empty frame stays vacuous (unknown), never a guess.
 */
export function placementBelief(input: BellPlacementInput): PlacementEvidence {
  const placements = [...new Set(input.placements.filter((n) => Number.isInteger(n) && n >= 0))].sort((a, b) => a - b);
  const weight = tierWeight(input.tier);
  const sources: string[] = [];
  let mass: Mass = vacuous();
  let conflict = rat(0n, 1n);
  const maxConflict = rat(1n, 4n);

  if (placements.length && weight) {
    sources.push(`content:${String(input.tier).toLowerCase()}`);
    mass = combine(mass, focused(placements.map(LINE), weight)).mass;
    conflict = mass.conflict;
  }

  if (input.alignment && input.alignment.length) {
    sources.push('alignment:noisy-channel');
    const dist = distributionMass(
      input.alignment.filter((c) => c.p.num > 0n).map((c) => ({ id: LINE(c.start), weight: c.p })),
      rat(3n, 5n),
    );
    // Do not combine once conflict is already above threshold: report it
    // instead of silently dividing by a vanishing 1-K.
    if (compareRationals(conflict, maxConflict) < 0) {
      const next = combine(mass, dist);
      mass = next.mass;
      conflict = next.conflict;
    }
  }

  if (input.scopeMatches && input.scopeMatches.length) {
    sources.push('scope:enclosing');
    const scope = focused(input.scopeMatches.map(LINE), rat(1n, 2n));
    if (compareRationals(conflict, maxConflict) < 0) {
      const next = combine(mass, scope);
      mass = next.mass;
      conflict = next.conflict;
    }
  }

  if (Number.isFinite(input.startOld)) {
    const priorLine = Math.max(0, Number(input.startOld) - 1);
    const window = Number.isFinite(input.driftWindow) ? Number(input.driftWindow) : 200;
    const near = placements.filter((p) => Math.abs(p - priorLine) <= window);
    sources.push(`prior:header@${priorLine + 1}`);
    // If no content placement is within the drift window, the prior votes for
    // its own line, which intersects no content placement -> honest conflict.
    const target = near.length ? near : [priorLine];
    const prior = focused(target.map(LINE), rat(3n, 5n));
    if (compareRationals(conflict, maxConflict) < 0) {
      const next = combine(mass, prior);
      mass = next.mass;
      conflict = next.conflict;
    }
  }

  if (input.basePlacements && input.basePlacements.length) {
    sources.push('journal:pre-image');
    const priorLine = input.basePlacements[0]!;
    const window = Number.isFinite(input.driftWindow) ? Number(input.driftWindow) : 200;
    const near = placements.filter((p) => Math.abs(p - priorLine) <= window);
    if (near.length) {
      const base = focused(near.map(LINE), rat(1n, 2n));
      if (compareRationals(conflict, maxConflict) < 0) {
        const next = combine(mass, base);
        mass = next.mass;
        conflict = next.conflict;
      }
    }
  }

  const hasEvidence = placements.length > 0 || (input.alignment?.length ?? 0) > 0;
  const evidenceEmpty = !hasEvidence && conflict.num === 0n;
  const effectiveMass: Mass = evidenceEmpty ? vacuous() : { ...mass, conflict };
  const decision = decide(effectiveMass, {
    minBelief: rat(4n, 5n),
    maxConflict,
  });
  const topRaw = decision.top;
  let conflictReason: string | undefined;
  if (compareRationals(conflict, maxConflict) >= 0) {
    conflictReason = `placement evidence conflicts (K=${formatRational(conflict)} >= ${formatRational(maxConflict)}): ${sources.join(', ')}`;
  }
  return {
    mass: effectiveMass,
    decision,
    conflict,
    vacuity: vacuity(effectiveMass),
    sources,
    ...(conflictReason ? { conflictReason } : {}),
    ...(topRaw ? { top: topRaw.replace(/^line:/, '') } : {}),
    ...(topRaw ? { belief: belief(effectiveMass, topRaw), plausibility: plausibility(effectiveMass, topRaw) } : {}),
  };
}

export interface PlacementBeliefForLocate {
  loc: LocateResult;
  policy?: BelPolicyShape;
  alignment?: ReadonlyArray<{ start: number; p: Rational }>;
  basePlacements?: readonly number[];
  scopeMatches?: readonly number[];
}

/** Convenience wrapper for a `LocateResult` (tier + indices + prior). */
export function placementBeliefForLocate(input: PlacementBeliefForLocate): PlacementEvidence {
  return placementBelief({
    placements: input.loc.indices || [],
    tier: input.loc.kind,
    startOld: input.policy?.startOld,
    driftWindow: input.policy?.driftWindow,
    alignment: input.alignment,
    basePlacements: input.basePlacements,
    scopeMatches: input.scopeMatches,
  });
}
