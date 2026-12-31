// Deterministic candidate scoring for pathless probe binding.
//
// The margin is the evidence: binding is allowed only when the winner is exact
// and clearly ahead of the runner-up; ties still ask.

import { record } from './metrics.js';

export interface ProbeCandidate {
  path: string;
  /** 0..1 score. */
  score: number;
  tier: 'exact' | 'ws' | 'token' | 'fuzzy';
  matched: number;
  total: number;
  why: string;
}

export function rankProbeCandidates(candidates: readonly ProbeCandidate[]): ProbeCandidate[] {
  return [...candidates].sort((a, b) => b.score - a.score || a.path.localeCompare(b.path));
}

export function autoBind(probe: readonly ProbeCandidate[]): ProbeCandidate | null {
  const [top, second] = rankProbeCandidates(probe);
  if (!top) return null;
  const margin = top.score - (second?.score ?? 0);
  const bind = top.score >= 0.98 && margin >= 0.02;
  try { record(bind ? 'probe.auto_bound' : 'probe.asked'); } catch { /* metrics are best effort */ }
  return bind ? top : null;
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
  const tier: ProbeCandidate['tier'] = candidate.tier === 'exact' ? 'exact'
    : candidate.tier === 'loose' || candidate.tier === 'collapsed' ? 'ws'
      : candidate.tier === 'unified' ? 'token' : 'fuzzy';
  const matched = candidate.matched ?? 1;
  const total = Math.max(1, candidate.total ?? matched);
  const base = tier === 'exact' ? 1 : tier === 'ws' ? 0.98 : tier === 'token' ? 0.95 : 0.9;
  // Below-perfect tiers are scaled by the coverage of matched/total units.
  const score = tier === 'exact' ? base : Math.round(base * Math.min(1, matched / total) * 1000) / 1000;
  return {
    path: candidate.path,
    score,
    tier,
    matched,
    total,
    why: candidate.why ?? `${tier} match (${matched}/${total})`,
  };
}
