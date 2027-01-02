// Self-calibrating tier weights from recorded placement verdicts.
//
// Calibration is opt-in and pure: rows are measured counts, the posterior is a
// smoothed Beta (1,1) per canonical tier clamped to [1/3, 9/10], and the result
// carries provenance (measured vs default), counts and a digest. Defaults are
// never mutated; callers explicitly pass the calibrated weights to placement.

import { rat, subR, compareRationals, type Rational } from './posterior.js';
import { canonicalDigest } from './canonical.js';
import { DEFAULT_POLICY_REGISTRY, policyRational, policyDigest } from './policy.js';
import { canonicalTier, CANONICAL_TIERS, type CanonicalTier } from './tiers.js';
import { readMetrics } from './metrics.js';
import type { Opts } from './types.js';

export interface PlacementVerdictEvidence {
  tier?: unknown;
  correct?: unknown;
  verdict?: unknown;
  outcome?: unknown;
  candidate?: unknown;
  tags?: Record<string, unknown>;
  [k: string]: unknown;
}

export interface CalibratedTierWeight {
  tier: CanonicalTier;
  weight: Rational;
  defaultWeight: Rational;
  provenance: 'measured' | 'default';
  successes: number;
  trials: number;
  clamped: boolean;
  /** Beta(1,1) posterior before clamping, when measured. */
  smoothed?: Rational;
}

export interface TierCalibrationResult {
  policyDigest: string;
  /** Digest of the canonical calibration payload (policy + tiers + counts). */
  digest: string;
  weights: Record<string, CalibratedTierWeight>;
  warnings: string[];
}

function parseRational(text: string): Rational {
  const q = policyRational(text);
  return rat(q.num, q.den);
}

function parseOutcome(row: PlacementVerdictEvidence, tags: Record<string, unknown>): boolean | null {
  const direct = tags.correct ?? row.correct ?? tags.verdict ?? row.verdict ?? tags.outcome ?? row.outcome;
  if (typeof direct === 'boolean') return direct;
  if (typeof direct === 'number') return direct === 1 ? true : direct === 0 ? false : null;
  if (typeof direct === 'string') {
    const v = direct.trim().toLowerCase();
    if (v === 'ok' || v === 'correct' || v === 'true' || v === '1' || v === 'success') return true;
    if (v === 'failed' || v === 'incorrect' || v === 'false' || v === '0' || v === 'failure') return false;
  }
  return null;
}

/**
 * Calibrate canonical tier weights from placement_verdict rows. Rows without a
 * parseable tier/outcome are ignored and counted in warnings; no default is
 * silently changed.
 */
export function calibrateTierWeights(rows: readonly PlacementVerdictEvidence[] = []): TierCalibrationResult {
  const warnings: string[] = [];
  const counts = new Map<CanonicalTier, { successes: number; trials: number }>();
  let invalid = 0;
  for (const row of rows || []) {
    if (!row || typeof row !== 'object') { invalid += 1; continue; }
    const tags = row.tags && typeof row.tags === 'object' ? row.tags : row;
    const tier = canonicalTier((tags as Record<string, unknown>).tier);
    if (tier === 'none') { invalid += 1; continue; }
    const ok = parseOutcome(row, tags as Record<string, unknown>);
    if (ok === null) { invalid += 1; continue; }
    const c = counts.get(tier) ?? { successes: 0, trials: 0 };
    c.trials += 1;
    if (ok) c.successes += 1;
    counts.set(tier, c);
  }
  if (invalid > 0) warnings.push(`${invalid} placement_verdict row${invalid === 1 ? '' : 's'} ignored (missing tier/outcome)`);
  if (![...counts.values()].some((c) => c.trials > 0)) {
    warnings.push('no placement_verdict rows measured; every tier keeps its default weight');
  }
  const lower = rat(1n, 3n);
  const upper = rat(9n, 10n);
  const weights: Record<string, CalibratedTierWeight> = {};
  const payload: Array<Record<string, unknown>> = [];
  for (const tier of CANONICAL_TIERS) {
    if (tier === 'none') continue;
    const defaultText = DEFAULT_POLICY_REGISTRY.placement.tierWeights[tier];
    if (!defaultText) continue;
    const defaultWeight = parseRational(defaultText);
    const c = counts.get(tier);
    if (!c || c.trials <= 0) {
      weights[tier] = {
        tier, weight: defaultWeight, defaultWeight,
        provenance: 'default', successes: 0, trials: 0, clamped: false,
      };
      payload.push({
        tier, weight: `${defaultWeight.num}/${defaultWeight.den}`,
        provenance: 'default', successes: 0, trials: 0, clamped: false,
      });
      continue;
    }
    const smoothed = rat(BigInt(c.successes) + 1n, BigInt(c.trials) + 2n);
    const clamped = compareRationals(smoothed, lower) < 0 ? lower
      : compareRationals(smoothed, upper) > 0 ? upper : smoothed;
    weights[tier] = {
      tier, weight: clamped, defaultWeight,
      provenance: 'measured', successes: c.successes, trials: c.trials,
      clamped: compareRationals(smoothed, clamped) !== 0,
      smoothed,
    };
    payload.push({
      tier, weight: `${clamped.num}/${clamped.den}`,
      provenance: 'measured', successes: c.successes, trials: c.trials,
      smoothed: `${smoothed.num}/${smoothed.den}`,
      clamped: compareRationals(smoothed, clamped) !== 0,
    });
  }
  const digest = canonicalDigest({
    policyDigest: policyDigest(),
    canonicalVersion: DEFAULT_POLICY_REGISTRY.canonicalVersion,
    tiers: payload,
  });
  return { policyDigest: policyDigest(), digest, weights, warnings };
}

/** Placement verdict rows persisted in a repo's metrics ledger. */
export function readPlacementVerdictRows(root: string, opts: Opts = {}): PlacementVerdictEvidence[] {
  try {
    return readMetrics(root, opts).filter((row) => row?.name === 'placement_verdict' || row?.event === 'placement_verdict');
  } catch {
    return [];
  }
}

/** Convenience: read placement_verdict rows from the ledger and calibrate. */
export function calibrateTierWeightsFromLedger(root: string, opts: Opts = {}): TierCalibrationResult {
  return calibrateTierWeights(readPlacementVerdictRows(root, opts));
}

/** Convert calibrated weights to policy override map for placementBelief. */
export function calibratedTierWeightMap(result: TierCalibrationResult): Record<string, Rational> {
  const out: Record<string, Rational> = {};
  for (const [tier, entry] of Object.entries(result.weights)) out[tier] = entry.weight;
  return out;
}

/** Clamped soft utility used by tests and callers when combining weighted evidence. */
export function tierCertainty(weight: Rational): Rational {
  return subR(rat(1n, 1n), weight);
}
