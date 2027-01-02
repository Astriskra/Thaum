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
  THETA, focused, vacuous, combine, decide, belief, plausibility, vacuity,
  type Mass, type Decision,
} from './belief.js';
import { canonicalTier } from './tiers.js';
import {
  DEFAULT_POLICY_REGISTRY, policyRational, policyDigest,
} from './policy.js';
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
  /** Opt-in calibrated tier weights; omitted uses the policy defaults. */
  calibratedTierWeights?: Readonly<Partial<Record<string, Rational>>>;
}

export interface PlacementEvidence {
  mass: Mass;
  decision: Decision;
  conflict: Rational;
  /** Pairwise K of the most recent combination attempt (0 when none). */
  pairwiseK: Rational;
  /** True when a combination was refused because its pairwise K exceeded the gate. */
  gated?: boolean;
  vacuity: Rational;
  sources: string[];
  /** Digest of the policy registry applied to these thresholds/weights. */
  policyDigest: string;
  /** True when an opt-in calibrated tier weight influenced content mass. */
  calibrated?: boolean;
  warnings?: string[];
  conflictReason?: string;
  top?: string;
  belief?: Rational;
  plausibility?: Rational;
}

const LINE = (n: number): string => `line:${n}`;

function parsePolicyRational(text: string): Rational {
  const q = policyRational(text);
  return rat(q.num, q.den);
}

function tierWeight(tier: string): Rational | null {
  const key = canonicalTier(tier);
  if (key === 'none') return null;
  const text = DEFAULT_POLICY_REGISTRY.placement.tierWeights[key];
  return text ? parsePolicyRational(text) : null;
}

function distributionMass(
  entries: ReadonlyArray<{ id: string; weight: Rational }>,
  alpha: Rational,
): Mass {
  // Sum the channel weights S. If S < 1 the channel's own residual ignorance
  // (1 - S) must survive as vacuity: commit alpha*S, not alpha. If S > 1 the
  // input is not a valid sub-probability distribution, so fail closed vacuous.
  let total = rat(0n, 1n);
  for (const e of entries) if (e.weight.num > 0n) total = addR(total, e.weight);
  if (total.num <= 0n) return vacuous();
  if (compareRationals(total, rat(1n, 1n)) > 0) return vacuous();
  const alphaEff = compareRationals(total, rat(1n, 1n)) < 0 ? mulR(alpha, total) : alpha;
  const m = new Map<string, Rational>();
  let committed = rat(0n, 1n);
  for (const e of entries) {
    if (e.weight.num <= 0n) continue;
    const share = mulR(alphaEff, divR(e.weight, total));
    if (share.num <= 0n) continue;
    const prev = m.get(e.id) ?? rat(0n, 1n);
    m.set(e.id, addR(prev, share));
    committed = addR(committed, share);
  }
  const rest = subR(rat(1n, 1n), committed);
  if (rest.num > 0n) m.set(THETA, rest);
  return { m, conflict: rat(0n, 1n) };
}

/**
 * Build and combine the placement BPAs. Never throws for ordinary inputs; an
 * invalid/empty frame stays vacuous (unknown), never a guess.
 */
export function placementBelief(input: BellPlacementInput): PlacementEvidence {
  const placements = [...new Set(input.placements.filter((n) => Number.isInteger(n) && n >= 0))].sort((a, b) => a - b);
  const defaultWeight = tierWeight(input.tier);
  const tierKey = canonicalTier(input.tier);
  const override = input.calibratedTierWeights?.[tierKey];
  const calibrated = !!override && override.num > 0n;
  const weight = calibrated ? override! : defaultWeight;
  const sources: string[] = [];
  const warnings: string[] = [];
  let mass: Mass = vacuous();
  let conflict = rat(0n, 1n);
  let pairwiseK = rat(0n, 1n);
  let gated = false;
  const policy = DEFAULT_POLICY_REGISTRY.placement;
  const maxConflict = parsePolicyRational(policy.maxConflict);
  const alignmentAlpha = parsePolicyRational(policy.alignmentAlpha);
  const priorWeight = parsePolicyRational(policy.priorWeight);
  const scopeWeight = parsePolicyRational(policy.scopeWeight);
  const baseWeight = parsePolicyRational(policy.baseWeight);
  const defaultDriftWindow = policy.driftWindow;

  const combineGated = (other: Mass): void => {
    if (compareRationals(conflict, maxConflict) >= 0) return;
    const trial = combine(mass, other);
    pairwiseK = trial.pairwiseK;
    // Dempster's normalization divides by 1-pairwiseK. Refuse to commit a
    // combination that introduces more conflict than the gate allows, while
    // retaining the conflict diagnostic for the caller.
    if (compareRationals(trial.pairwiseK, maxConflict) >= 0) {
      conflict = trial.conflict;
      gated = true;
      return;
    }
    mass = trial.mass;
    conflict = trial.conflict;
  };

  if (placements.length && weight) {
    sources.push(`content:${String(input.tier).toLowerCase()}`);
    combineGated(focused(placements.map(LINE), weight));
  }

  if (input.alignment && input.alignment.length) {
    sources.push('alignment:noisy-channel');
    const positive = input.alignment.filter((c) => c.p.num > 0n);
    let channelTotal = rat(0n, 1n);
    for (const c of positive) channelTotal = addR(channelTotal, c.p);
    if (compareRationals(channelTotal, rat(1n, 1n)) > 0) {
      warnings.push(`alignment distribution sums to ${channelTotal.num}/${channelTotal.den} > 1; channel evidence ignored`);
    } else {
      const dist = distributionMass(
        positive.map((c) => ({ id: LINE(c.start), weight: c.p })),
        alignmentAlpha,
      );
      combineGated(dist);
    }
  }

  if (input.scopeMatches && input.scopeMatches.length) {
    sources.push('scope:enclosing');
    combineGated(focused(input.scopeMatches.map(LINE), scopeWeight));
  }

  if (input.startOld != null) {
    if (!Number.isInteger(input.startOld) || Number(input.startOld) < 1) {
      warnings.push(`invalid startOld ${String(input.startOld)}; header prior ignored`);
    } else {
      const priorLine = Number(input.startOld) - 1;
      const window = Number.isFinite(input.driftWindow) ? Number(input.driftWindow) : defaultDriftWindow;
      sources.push(`prior:header@${priorLine + 1}`);
      const distances = placements.map((p) => ({ p, dist: Math.abs(p - priorLine) }));
      const near = distances.filter((d) => d.dist <= window);
      if (near.length) {
        // Soft drift prior: confidence decays with distance instead of clipping
        // abruptly at the window edge; distance 0 keeps the full prior weight.
        const minDist = Math.min(...near.map((d) => d.dist));
        const decay = rat(BigInt(window + 1 - minDist), BigInt(window + 1));
        combineGated(focused(near.map((d) => LINE(d.p)), mulR(priorWeight, decay)));
      } else {
        // No content placement is near the header: the prior votes for its own
        // line, intersecting no content placement -> honest conflict.
        combineGated(focused([LINE(priorLine)], priorWeight));
      }
    }
  }

  if (input.basePlacements && input.basePlacements.length) {
    sources.push('journal:pre-image');
    const priorLine = input.basePlacements[0]!;
    const window = Number.isFinite(input.driftWindow) ? Number(input.driftWindow) : defaultDriftWindow;
    const near = placements.filter((p) => Math.abs(p - priorLine) <= window);
    if (near.length) {
      const minDist = Math.min(...near.map((p) => Math.abs(p - priorLine)));
      const decay = rat(BigInt(window + 1 - minDist), BigInt(window + 1));
      combineGated(focused(near.map(LINE), mulR(baseWeight, decay)));
    } else {
      warnings.push('journal pre-image placement is outside the drift window; pre-image evidence ignored');
    }
  }

  const hasEvidence = placements.length > 0 || (input.alignment?.length ?? 0) > 0;
  const evidenceEmpty = !hasEvidence && conflict.num === 0n;
  const conflictExceeds = compareRationals(conflict, maxConflict) >= 0;
  const effectiveMass: Mass = evidenceEmpty
    ? vacuous()
    : { ...mass, conflict, ...((gated || conflictExceeds) ? { lastConflict: conflict } : {}) };
  const decision = decide(effectiveMass, {
    minBelief: parsePolicyRational(policy.minBelief),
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
    pairwiseK,
    ...(gated ? { gated: true } : {}),
    vacuity: vacuity(effectiveMass),
    sources,
    policyDigest: policyDigest(),
    ...(calibrated ? { calibrated: true } : {}),
    ...(warnings.length ? { warnings } : {}),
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
