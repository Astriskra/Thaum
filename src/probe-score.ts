// Deterministic candidate scoring for pathless probe binding.
//
// The margin is the evidence: binding is allowed only when the winner is exact
// and clearly ahead of the runner-up; ties still ask. Scoring is pure: callers
// record metrics from the decision, not from inside the scorer.

import { canonicalTier } from './tiers.js';
import { DEFAULT_POLICY_REGISTRY, policyRational } from './policy.js';

export interface ProbeCandidate {
  path: string;
  /** 0..1 score. */
  score: number;
  tier: 'exact' | 'ws' | 'token' | 'fuzzy' | 'none';
  matched: number;
  total: number;
  why: string;
}

export function rankProbeCandidates(candidates: readonly ProbeCandidate[]): ProbeCandidate[] {
  return [...candidates].sort((a, b) => b.score - a.score || a.path.localeCompare(b.path));
}

function policyNumber(text: string): number {
  const q = policyRational(text);
  return Number(q.num) / Number(q.den);
}
const PROBE_MIN_SCORE = policyNumber(DEFAULT_POLICY_REGISTRY.probe.minScore);
const PROBE_MIN_MARGIN = policyNumber(DEFAULT_POLICY_REGISTRY.probe.minMargin);

export function autoBind(probe: readonly ProbeCandidate[]): ProbeCandidate | null {
  const [top, second] = rankProbeCandidates(probe);
  if (!top) return null;
  const margin = top.score - (second?.score ?? 0);
  return top.score >= PROBE_MIN_SCORE && margin >= PROBE_MIN_MARGIN ? top : null;
}

export function probeMargin(probe: readonly ProbeCandidate[]): { top: ProbeCandidate | null; second: ProbeCandidate | null; margin: number } {
  const [top, second] = rankProbeCandidates(probe);
  return { top: top ?? null, second: second ?? null, margin: top ? top.score - (second?.score ?? 0) : 0 };
}

/** Score and label one probe candidate from its match tier and counts. */
export function scoreProbeCandidate(candidate: {
  path: string;
  tier: string;
  matched?: number;
  total?: number;
  why?: string;
}): ProbeCandidate {
  const ct = canonicalTier(candidate.tier);
  const tier: ProbeCandidate['tier'] = ct === 'exact' ? 'exact'
    : ct === 'loose' || ct === 'collapsed' ? 'ws'
      : ct === 'unified' ? 'token'
        : ct === 'fuzzy' ? 'fuzzy' : 'none';
  const matched = candidate.matched ?? 1;
  const total = Math.max(1, candidate.total ?? matched);
  const bases = DEFAULT_POLICY_REGISTRY.probe.tierBases;
  const base = policyNumber(bases[tier] ?? '0/1');
  // Below-perfect tiers are scaled by the coverage of matched/total units.
  const score = tier === 'none' ? 0 : tier === 'exact' ? base : Math.round(base * Math.min(1, matched / total) * 1000) / 1000;
  return {
    path: candidate.path,
    score,
    tier,
    matched,
    total,
    why: candidate.why ?? `${tier} match (${matched}/${total})`,
  };
}
