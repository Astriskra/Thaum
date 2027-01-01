// Exact hidden Markov inference over rational probabilities.
//
// Forward-backward, Viterbi and one-step filtering all use bigint rationals;
// ties break by declared state order, never by RNG. Decimals are display only.
// A zero-probability observation sequence fails closed (`ok:false`) instead of
// producing an arbitrary normalised distribution.

import { rat, addR, mulR, divR, cmpR, formatRational, type Rational } from './posterior.js';
import { parseProb } from './bayes.js';
import { entropyBits } from './stats.js';

export interface HmmModel {
  states: readonly string[];
  observations: readonly string[];
  initial: Record<string, ProbInput>;
  transition: Record<string, Record<string, ProbInput>>;
  emission: Record<string, Record<string, ProbInput>>;
  name?: string;
}

export type ProbInput = Rational | string | number;

export interface DistributionEntry {
  p: Rational;
  probability: number;
}

export interface HmmStep {
  t: number;
  observation: string;
  /** Filtering posterior P(state_t | observations_1..t). */
  distribution: Record<string, DistributionEntry>;
}

export interface FilterResult {
  ok: boolean;
  reason?: string;
  sequenceProbability?: Rational;
  distribution?: Record<string, DistributionEntry>;
  steps?: HmmStep[];
  state?: string;
  confidence?: Rational;
}

function rowProb(value: unknown): Rational | null {
  return parseProb(value as ProbInput);
}

/** Validate domains and that every probability row sums to exactly 1. */
export function validateHmm(model: HmmModel): { ok: boolean; reason?: string } {
  if (!model || !Array.isArray(model.states) || !model.states.length) return { ok: false, reason: 'HMM needs at least one state' };
  if (new Set(model.states).size !== model.states.length) return { ok: false, reason: 'duplicate HMM states' };
  if (!Array.isArray(model.observations) || !model.observations.length) return { ok: false, reason: 'HMM needs at least one observation' };
  if (new Set(model.observations).size !== model.observations.length) return { ok: false, reason: 'duplicate HMM observations' };
  const sum = (row: Record<string, unknown> | undefined, keys: readonly string[], label: string): string | null => {
    if (!row || typeof row !== 'object') return `missing distribution ${label}`;
    let total = rat(0n, 1n);
    for (const k of keys) {
      const p = rowProb(row[k] ?? 0);
      if (!p) return `invalid probability in ${label}[${k}]`;
      total = addR(total, p);
    }
    for (const k of Object.keys(row)) if (!keys.includes(k)) return `unknown key ${k} in ${label}`;
    if (cmpR(total, rat(1n, 1n)) !== 0) return `${label} sums to ${formatRational(total, 4)}, expected 1`;
    return null;
  };
  const initErr = sum(model.initial, model.states, 'initial');
  if (initErr) return { ok: false, reason: initErr };
  for (const s of model.states) {
    const te = sum(model.transition?.[s], model.states, `transition[${s}]`);
    if (te) return { ok: false, reason: te };
    const ee = sum(model.emission?.[s], model.observations, `emission[${s}]`);
    if (ee) return { ok: false, reason: ee };
  }
  return { ok: true };
}

function normalized(weights: Record<string, Rational>, states: readonly string[]): { dist: Record<string, DistributionEntry>; total: Rational } | null {
  let total = rat(0n, 1n);
  for (const s of states) total = addR(total, weights[s] ?? rat(0n, 1n));
  if (total.num <= 0n) return null;
  const dist: Record<string, DistributionEntry> = {};
  for (const s of states) {
    const p = divR(weights[s] ?? rat(0n, 1n), total);
    dist[s] = { p, probability: Number(formatRational(p, 6)) };
  }
  return { dist, total };
}

function argmax(dist: Record<string, DistributionEntry>, order: readonly string[]): { state: string; p: Rational } | null {
  let best: { state: string; p: Rational } | null = null;
  for (const s of order) {
    const p = dist[s]?.p;
    if (!p) continue;
    if (!best || cmpR(p, best.p) > 0) best = { state: s, p };
  }
  return best;
}

/** Forward filtering: P(state_t | obs_1..t) and the observation likelihood. */
export function hmmForward(model: HmmModel, observations: readonly string[]): FilterResult {
  const valid = validateHmm(model);
  if (!valid.ok) return { ok: false, reason: valid.reason };
  const states = [...model.states];
  if (observations.length > 10_000) {
    return { ok: false, reason: `observation sequence is too long (${observations.length} > 10000); refusing unbounded exact inference` };
  }
  let alpha: Record<string, Rational> = {};
  for (const s of states) alpha[s] = rowProb(model.initial[s])!;
  const steps: HmmStep[] = [];
  let sequenceProbability = rat(1n, 1n);
  if (!observations.length) {
    const start = normalized(alpha, states);
    if (!start) return { ok: false, reason: 'initial distribution has zero mass' };
    const top = argmax(start.dist, states);
    return {
      ok: true, sequenceProbability: rat(1n, 1n), distribution: start.dist, steps,
      ...(top ? { state: top.state, confidence: top.p } : {}),
    };
  }
  for (let t = 0; t < observations.length; t += 1) {
    const obs = String(observations[t] ?? '');
    if (!model.observations.includes(obs)) {
      return { ok: false, reason: `observation "${obs}" is not in the HMM emission vocabulary` };
    }
    const next: Record<string, Rational> = {};
    for (const to of states) {
      if (t === 0) {
        // First observation: initial distribution × emission (no transition yet).
        next[to] = mulR(alpha[to] ?? rat(0n, 1n), rowProb(model.emission[to]?.[obs] ?? 0)!);
      } else {
        let v = rat(0n, 1n);
        for (const from of states) {
          const tr = rowProb(model.transition[from]?.[to] ?? 0)!;
          v = addR(v, mulR(alpha[from] ?? rat(0n, 1n), tr));
        }
        const em = rowProb(model.emission[to]?.[obs] ?? 0)!;
        next[to] = mulR(v, em);
      }
    }
    const norm = normalized(next, states);
    if (!norm) return { ok: false, reason: `observations have zero probability at step ${t + 1} (${obs})` };
    sequenceProbability = mulR(sequenceProbability, norm.total);
    alpha = {};
    for (const s of states) alpha[s] = divR(next[s] ?? rat(0n, 1n), norm.total);
    // Store the normalised filtering posterior for this step.
    const stepDist: Record<string, DistributionEntry> = {};
    for (const s of states) stepDist[s] = norm.dist[s]!;
    steps.push({ t: t + 1, observation: obs, distribution: stepDist });
  }
  const finalDist = steps[steps.length - 1]!.distribution;
  const top = argmax(finalDist, states);
  return {
    ok: true,
    sequenceProbability,
    distribution: finalDist,
    steps,
    ...(top ? { state: top.state, confidence: top.p } : {}),
  };
}

export interface SmoothResult extends FilterResult {
  smoothed?: HmmStep[];
}

/** Forward-backward smoothing: P(state_t | all observations). */
export function hmmSmooth(model: HmmModel, observations: readonly string[]): SmoothResult {
  const valid = validateHmm(model);
  if (!valid.ok) return { ok: false, reason: valid.reason };
  const states = [...model.states];
  if (!observations.length) return hmmForward(model, observations);
  // Forward with unnormalised alpha and scaling; exact rationals avoid underflow.
  const alphas: Array<Record<string, Rational>> = [];
  const scales: Rational[] = [];
  let alpha: Record<string, Rational> = {};
  for (const s of states) alpha[s] = rowProb(model.initial[s])!;
  for (let t = 0; t < observations.length; t += 1) {
    const obs = observations[t]!;
    if (!model.observations.includes(obs)) return { ok: false, reason: `observation "${obs}" is not in the HMM emission vocabulary` };
    if (t > 0) {
      const next: Record<string, Rational> = {};
      for (const to of states) {
        let v = rat(0n, 1n);
        for (const from of states) v = addR(v, mulR(alpha[from]!, rowProb(model.transition[from]?.[to] ?? 0)!));
        next[to] = v;
      }
      alpha = next;
    }
    for (const s of states) alpha[s] = mulR(alpha[s]!, rowProb(model.emission[s]?.[obs] ?? 0)!);
    const norm = normalized(alpha, states);
    if (!norm) return { ok: false, reason: `observations have zero probability at step ${t + 1} (${obs})` };
    scales.push(norm.total);
    alphas.push({ ...alpha });
    // Keep scaled alpha for numerical stability; exact rationals are fine either way.
    alpha = {};
    for (const s of states) alpha[s] = divR(alphas[t]![s]!, norm.total);
  }
  let beta: Record<string, Rational> = {};
  for (const s of states) beta[s] = rat(1n, 1n);
  const gammas: Array<Record<string, DistributionEntry>> = new Array(observations.length);
  for (let t = observations.length - 1; t >= 0; t -= 1) {
    const obs = observations[t]!;
    const gammaWeightMap: Record<string, Rational> = {};
    for (const s of states) gammaWeightMap[s] = mulR(alphas[t]![s]!, beta[s]!);
    const gammaNorm = normalized(gammaWeightMap, states);
    if (!gammaNorm) return { ok: false, reason: `smoothing failed at step ${t + 1}` };
    gammas[t] = gammaNorm.dist;
    if (t > 0) {
      const nextBeta: Record<string, Rational> = {};
      for (const from of states) {
        let v = rat(0n, 1n);
        for (const to of states) {
          const tr = rowProb(model.transition[from]?.[to] ?? 0)!;
          const em = rowProb(model.emission[to]?.[obs] ?? 0)!;
          v = addR(v, mulR(mulR(tr, em), beta[to]!));
        }
        nextBeta[from] = v;
      }
      beta = nextBeta;
    }
  }
  const forward = hmmForward(model, observations);
  if (!forward.ok) return forward;
  const smoothed: HmmStep[] = observations.map((obs, i) => ({
    t: i + 1, observation: obs, distribution: gammas[i]!,
  }));
  const final = smoothed[smoothed.length - 1]!.distribution;
  const top = argmax(final, states);
  return {
    ...forward,
    smoothed,
    distribution: final,
    ...(top ? { state: top.state, confidence: top.p } : {}),
  };
}

export interface ViterbiResult {
  ok: boolean;
  reason?: string;
  path?: string[];
  probability?: Rational;
  probabilityDecimal?: number;
  logScore?: number;
}

/** Exact Viterbi most-likely state path; ties break by state declaration order. */
export function hmmViterbi(model: HmmModel, observations: readonly string[]): ViterbiResult {
  const valid = validateHmm(model);
  if (!valid.ok) return { ok: false, reason: valid.reason };
  const states = [...model.states];
  if (observations.length > 10_000) {
    return { ok: false, reason: `observation sequence is too long (${observations.length} > 10000); refusing unbounded exact inference` };
  }
  if (!observations.length) {
    let bestP = rat(0n, 1n);
    for (const s of states) {
      const p = rowProb(model.initial[s])!;
      if (cmpR(p, bestP) > 0) bestP = p;
    }
    return { ok: true, path: [], probability: bestP, probabilityDecimal: Number(formatRational(bestP, 6)), logScore: 0 };
  }
  let delta: Record<string, Rational> = {};
  let psi: Array<Record<string, string>> = [];
  let scale = rat(1n, 1n);
  const obs0 = observations[0]!;
  if (!model.observations.includes(obs0)) return { ok: false, reason: `observation "${obs0}" is not in the HMM emission vocabulary` };
  for (const s of states) delta[s] = mulR(rowProb(model.initial[s])!, rowProb(model.emission[s]?.[obs0] ?? 0)!);
  const firstNorm = normalized(delta, states);
  if (!firstNorm) return { ok: false, reason: 'no positive-probability Viterbi path exists' };
  scale = mulR(scale, firstNorm.total);
  delta = {};
  for (const s of states) delta[s] = firstNorm.dist[s]!.p;
  for (let t = 1; t < observations.length; t += 1) {
    const obs = observations[t]!;
    if (!model.observations.includes(obs)) return { ok: false, reason: `observation "${obs}" is not in the HMM emission vocabulary` };
    const nextDelta: Record<string, Rational> = {};
    const back: Record<string, string> = {};
    for (const to of states) {
      let bestPrev: string | null = null;
      let bestVal: Rational | null = null;
      for (const from of states) {
        const v = mulR(delta[from] ?? rat(0n, 1n), rowProb(model.transition[from]?.[to] ?? 0)!);
        if (!bestVal || cmpR(v, bestVal) > 0) { bestVal = v; bestPrev = from; }
      }
      nextDelta[to] = mulR(bestVal ?? rat(0n, 1n), rowProb(model.emission[to]?.[obs] ?? 0)!);
      back[to] = bestPrev ?? states[0]!;
    }
    const stepNorm = normalized(nextDelta, states);
    if (!stepNorm) return { ok: false, reason: 'no positive-probability Viterbi path exists' };
    scale = mulR(scale, stepNorm.total);
    delta = {};
    for (const s of states) delta[s] = stepNorm.dist[s]!.p;
    psi.push(back);
  }
  let bestLast: string | null = null;
  let bestProbNorm: Rational | null = null;
  for (const s of states) {
    const p = delta[s] ?? rat(0n, 1n);
    if (!bestProbNorm || cmpR(p, bestProbNorm) > 0) { bestProbNorm = p; bestLast = s; }
  }
  if (!bestProbNorm || bestProbNorm.num <= 0n) return { ok: false, reason: 'no positive-probability Viterbi path exists' };
  const bestProb = mulR(scale, bestProbNorm);
  const path: string[] = new Array(observations.length);
  path[observations.length - 1] = bestLast!;
  for (let t = observations.length - 2; t >= 0; t -= 1) {
    path[t] = psi[t]![path[t + 1]!]!;
  }
  return {
    ok: true,
    path,
    probability: bestProb,
    probabilityDecimal: Number(formatRational(bestProb, 6)),
    logScore: Number(formatRational(bestProb, 6)) > 0 ? Math.log2(Number(formatRational(bestProb, 6))) : -Infinity,
  };
}

export interface PredictResult {
  ok: boolean;
  reason?: string;
  nextState?: string;
  nextStateConfidence?: Rational;
  stateDistribution?: Record<string, DistributionEntry>;
  nextObservation?: Record<string, DistributionEntry>;
  entropyBits?: number;
}

/** One-step posterior predictive after filtering. */
export function hmmPredictNext(model: HmmModel, observations: readonly string[]): PredictResult {
  const fwd = hmmForward(model, observations);
  if (!fwd.ok || !fwd.distribution) return { ok: false, reason: fwd.reason || 'filtering failed' };
  const states = [...model.states];
  const nextStateWeights: Record<string, Rational> = {};
  for (const to of states) {
    let v = rat(0n, 1n);
    for (const from of states) {
      v = addR(v, mulR(fwd.distribution[from]!.p, rowProb(model.transition[from]?.[to] ?? 0)!));
    }
    nextStateWeights[to] = v;
  }
  const nextStateNorm = normalized(nextStateWeights, states);
  if (!nextStateNorm) return { ok: false, reason: 'next-state prediction has zero mass' };
  const nextObsWeights: Record<string, Rational> = {};
  for (const obs of model.observations) {
    let v = rat(0n, 1n);
    for (const s of states) v = addR(v, mulR(nextStateNorm.dist[s]!.p, rowProb(model.emission[s]?.[obs] ?? 0)!));
    nextObsWeights[obs] = v;
  }
  const nextObsNorm = normalized(nextObsWeights, model.observations);
  if (!nextObsNorm) return { ok: false, reason: 'next-observation prediction has zero mass' };
  const topState = argmax(nextStateNorm.dist, states);
  const probs = model.observations.map((o) => nextObsNorm.dist[o]!.p);
  return {
    ok: true,
    ...(topState ? { nextState: topState.state, nextStateConfidence: topState.p } : {}),
    stateDistribution: nextStateNorm.dist,
    nextObservation: nextObsNorm.dist,
    entropyBits: entropyBits(probs),
  };
}

/** Online filter update from a prior distribution and one observation. */
export function hmmStep(
  model: HmmModel,
  prior: Readonly<Record<string, ProbInput>>,
  observation: string,
): FilterResult {
  const valid = validateHmm(model);
  if (!valid.ok) return { ok: false, reason: valid.reason };
  if (!model.observations.includes(observation)) return { ok: false, reason: `observation "${observation}" is not in the HMM emission vocabulary` };
  const states = [...model.states];
  for (const key of Object.keys(prior)) {
    if (!states.includes(key)) return { ok: false, reason: `unknown state ${key} in prior` };
  }
  let priorTotal = rat(0n, 1n);
  for (const s of states) {
    const pri = rowProb(prior[s] ?? 0);
    if (!pri) return { ok: false, reason: `invalid prior probability for ${s}` };
    priorTotal = addR(priorTotal, pri);
  }
  if (cmpR(priorTotal, rat(1n, 1n)) !== 0) {
    return { ok: false, reason: `prior distribution sums to ${priorTotal.num}/${priorTotal.den} (${formatRational(priorTotal, 6)}), expected 1` };
  }
  const predicted: Record<string, Rational> = {};
  for (const to of states) {
    let v = rat(0n, 1n);
    for (const from of states) {
      const pri = rowProb(prior[from] ?? 0);
      v = addR(v, mulR(pri!, rowProb(model.transition[from]?.[to] ?? 0)!));
    }
    predicted[to] = v;
  }
  const next: Record<string, Rational> = {};
  for (const s of states) next[s] = mulR(predicted[s]!, rowProb(model.emission[s]?.[observation] ?? 0)!);
  const norm = normalized(next, states);
  if (!norm) return { ok: false, reason: 'observation has zero probability from this prior' };
  const top = argmax(norm.dist, states);
  return {
    ok: true,
    sequenceProbability: norm.total,
    distribution: norm.dist,
    ...(top ? { state: top.state, confidence: top.p } : {}),
  };
}
