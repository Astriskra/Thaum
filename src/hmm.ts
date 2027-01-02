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

interface CompiledHmm {
  readonly states: string[];
  readonly observations: string[];
  readonly stateIndex: Map<string, number>;
  readonly obsIndex: Map<string, number>;
  readonly initial: Rational[];
  /** transition[from][to] */
  readonly transition: Rational[][];
  /** emission[state][observation] */
  readonly emission: Rational[][];
}

type HmmCompileResult =
  | { ok: true; compiled: CompiledHmm }
  | { ok: false; reason: string };

interface HmmCacheEntry {
  digest: string;
  result: HmmCompileResult;
}
const HMM_COMPILE_CACHE = new WeakMap<HmmModel, HmmCacheEntry>();
const ZERO = rat(0n, 1n);
const ONE = rat(1n, 1n);

function hmmModelDigest(model: HmmModel): string | null {
  try {
    return JSON.stringify(model);
  } catch {
    return null;
  }
}

function rowProb(value: unknown): Rational | null {
  return parseProb(value as ProbInput);
}

function validateRaw(model: HmmModel): string | null {
  if (!model || !Array.isArray(model.states) || !model.states.length) return 'HMM needs at least one state';
  if (new Set(model.states).size !== model.states.length) return 'duplicate HMM states';
  if (!Array.isArray(model.observations) || !model.observations.length) return 'HMM needs at least one observation';
  if (new Set(model.observations).size !== model.observations.length) return 'duplicate HMM observations';
  const sum = (row: Record<string, unknown> | undefined, keys: readonly string[], label: string): string | null => {
    if (!row || typeof row !== 'object') return `missing distribution ${label}`;
    let total = ZERO;
    for (const k of keys) {
      const p = rowProb(row[k] ?? 0);
      if (!p) return `invalid probability in ${label}[${k}]`;
      total = addR(total, p);
    }
    for (const k of Object.keys(row)) if (!keys.includes(k)) return `unknown key ${k} in ${label}`;
    if (cmpR(total, ONE) !== 0) return `${label} sums to ${formatRational(total, 4)}, expected 1`;
    return null;
  };
  const initErr = sum(model.initial, model.states, 'initial');
  if (initErr) return initErr;
  for (const s of model.states) {
    const te = sum(model.transition?.[s], model.states, `transition[${s}]`);
    if (te) return te;
    const ee = sum(model.emission?.[s], model.observations, `emission[${s}]`);
    if (ee) return ee;
  }
  return null;
}

/** Validate once per unchanged model content and compile its probability matrices. */
function compileHmm(model: HmmModel): HmmCompileResult {
  let digest: string | null = null;
  if (model && typeof model === 'object') {
    digest = hmmModelDigest(model);
    const cached = HMM_COMPILE_CACHE.get(model);
    if (cached && digest !== null && cached.digest === digest) return cached.result;
  }
  const reason = validateRaw(model);
  if (reason) {
    const result: HmmCompileResult = { ok: false, reason };
    if (model && typeof model === 'object' && digest !== null) {
      HMM_COMPILE_CACHE.set(model, { digest, result });
    }
    return result;
  }
  const states = [...model.states];
  const observations = [...model.observations];
  const stateIndex = new Map<string, number>();
  const obsIndex = new Map<string, number>();
  states.forEach((s, i) => stateIndex.set(s, i));
  observations.forEach((o, i) => obsIndex.set(o, i));
  const initial = states.map((s) => rowProb(model.initial[s])!);
  const transition = states.map((from) =>
    states.map((to) => rowProb(model.transition[from]?.[to] ?? 0)!));
  const emission = states.map((s) =>
    observations.map((o) => rowProb(model.emission[s]?.[o] ?? 0)!));
  const result: HmmCompileResult = {
    ok: true,
    compiled: { states, observations, stateIndex, obsIndex, initial, transition, emission },
  };
  if (model && typeof model === 'object' && digest !== null) {
    HMM_COMPILE_CACHE.set(model, { digest, result });
  }
  return result;
}

/** Validate domains and that every probability row sums to exactly 1. */
export function validateHmm(model: HmmModel): { ok: boolean; reason?: string } {
  const result = compileHmm(model);
  return result.ok ? { ok: true } : { ok: false, reason: result.reason };
}

function normalizedWeights(
  weights: readonly Rational[],
  states: readonly string[],
): { dist: Record<string, DistributionEntry>; total: Rational } | null {
  let total = ZERO;
  for (const w of weights) total = addR(total, w);
  if (total.num <= 0n) return null;
  const dist: Record<string, DistributionEntry> = {};
  for (let i = 0; i < states.length; i += 1) {
    const p = divR(weights[i]!, total);
    dist[states[i]!] = { p, probability: Number(formatRational(p, 6)) };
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
  const compiledResult = compileHmm(model);
  if (!compiledResult.ok) return { ok: false, reason: compiledResult.reason };
  const c = compiledResult.compiled;
  const { states, obsIndex, initial, transition, emission } = c;
  if (observations.length > 10_000) {
    return { ok: false, reason: `observation sequence is too long (${observations.length} > 10000); refusing unbounded exact inference` };
  }
  let alpha = initial.slice();
  const steps: HmmStep[] = [];
  let sequenceProbability = ONE;
  if (!observations.length) {
    const start = normalizedWeights(alpha, states);
    if (!start) return { ok: false, reason: 'initial distribution has zero mass' };
    const top = argmax(start.dist, states);
    return {
      ok: true, sequenceProbability: ONE, distribution: start.dist, steps,
      ...(top ? { state: top.state, confidence: top.p } : {}),
    };
  }
  const n = states.length;
  for (let t = 0; t < observations.length; t += 1) {
    const obs = String(observations[t] ?? '');
    const oi = obsIndex.get(obs);
    if (oi === undefined) {
      return { ok: false, reason: `observation "${obs}" is not in the HMM emission vocabulary` };
    }
    const next = new Array<Rational>(n);
    for (let to = 0; to < n; to += 1) {
      if (t === 0) {
        // First observation: initial distribution × emission (no transition yet).
        next[to] = mulR(alpha[to]!, emission[to]![oi]!);
      } else {
        let v = ZERO;
        for (let from = 0; from < n; from += 1) {
          v = addR(v, mulR(alpha[from]!, transition[from]![to]!));
        }
        next[to] = mulR(v, emission[to]![oi]!);
      }
    }
    const norm = normalizedWeights(next, states);
    if (!norm) return { ok: false, reason: `observations have zero probability at step ${t + 1} (${obs})` };
    sequenceProbability = mulR(sequenceProbability, norm.total);
    alpha = next.map((v) => divR(v, norm.total));
    // Store the normalised filtering posterior for this step.
    steps.push({ t: t + 1, observation: obs, distribution: norm.dist });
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
  const compiledResult = compileHmm(model);
  if (!compiledResult.ok) return { ok: false, reason: compiledResult.reason };
  const c = compiledResult.compiled;
  const { states, obsIndex, initial, transition, emission } = c;
  if (observations.length > 10_000) {
    return { ok: false, reason: `observation sequence is too long (${observations.length} > 10000); refusing unbounded exact inference` };
  }
  if (!observations.length) return hmmForward(model, observations);
  const obsIndices = new Array<number>(observations.length);
  for (let t = 0; t < observations.length; t += 1) {
    const obs = String(observations[t] ?? '');
    const oi = obsIndex.get(obs);
    if (oi === undefined) return { ok: false, reason: `observation "${obs}" is not in the HMM emission vocabulary` };
    obsIndices[t] = oi;
  }
  const n = states.length;
  // Forward with unnormalised alpha and scaling; exact rationals avoid underflow.
  const alphas: Rational[][] = new Array(observations.length);
  const scales: Rational[] = new Array(observations.length);
  let alpha = initial.slice();
  for (let t = 0; t < observations.length; t += 1) {
    const oi = obsIndices[t]!;
    if (t > 0) {
      const next = new Array<Rational>(n);
      for (let to = 0; to < n; to += 1) {
        let v = ZERO;
        for (let from = 0; from < n; from += 1) v = addR(v, mulR(alpha[from]!, transition[from]![to]!));
        next[to] = v;
      }
      alpha = next;
    }
    for (let s = 0; s < n; s += 1) alpha[s] = mulR(alpha[s]!, emission[s]![oi]!);
    const norm = normalizedWeights(alpha, states);
    if (!norm) return { ok: false, reason: `observations have zero probability at step ${t + 1} (${observations[t]})` };
    scales[t] = norm.total;
    alphas[t] = alpha.slice();
    alpha = alpha.map((v) => divR(v, norm.total));
  }
  let beta = new Array<Rational>(n).fill(ONE);
  const gammas: Array<Record<string, DistributionEntry>> = new Array(observations.length);
  for (let t = observations.length - 1; t >= 0; t -= 1) {
    const oi = obsIndices[t]!;
    const gammaWeight = alphas[t]!.map((v, s) => mulR(v, beta[s]!));
    const gammaNorm = normalizedWeights(gammaWeight, states);
    if (!gammaNorm) return { ok: false, reason: `smoothing failed at step ${t + 1}` };
    gammas[t] = gammaNorm.dist;
    if (t > 0) {
      const nextBeta = new Array<Rational>(n);
      for (let from = 0; from < n; from += 1) {
        let v = ZERO;
        for (let to = 0; to < n; to += 1) {
          v = addR(v, mulR(mulR(transition[from]![to]!, emission[to]![oi]!), beta[to]!));
        }
        nextBeta[from] = v;
      }
      beta = nextBeta;
    }
  }
  const forwardSteps: HmmStep[] = [];
  let sequenceProbability = ONE;
  for (let t = 0; t < observations.length; t += 1) {
    sequenceProbability = mulR(sequenceProbability, scales[t]!);
    const norm = normalizedWeights(alphas[t]!, states);
    if (!norm) return { ok: false, reason: `smoothing failed at step ${t + 1}` };
    forwardSteps.push({ t: t + 1, observation: observations[t]!, distribution: norm.dist });
  }
  const smoothed: HmmStep[] = observations.map((obs, i) => ({
    t: i + 1, observation: obs, distribution: gammas[i]!,
  }));
  const final = smoothed[smoothed.length - 1]!.distribution;
  const top = argmax(final, states);
  return {
    ok: true,
    sequenceProbability,
    distribution: final,
    steps: forwardSteps,
    smoothed,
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
  const compiledResult = compileHmm(model);
  if (!compiledResult.ok) return { ok: false, reason: compiledResult.reason };
  const c = compiledResult.compiled;
  const { states, obsIndex, initial, transition, emission } = c;
  if (observations.length > 10_000) {
    return { ok: false, reason: `observation sequence is too long (${observations.length} > 10000); refusing unbounded exact inference` };
  }
  const n = states.length;
  if (!observations.length) {
    let bestP = ZERO;
    for (let i = 0; i < n; i += 1) {
      if (cmpR(initial[i]!, bestP) > 0) bestP = initial[i]!;
    }
    return { ok: true, path: [], probability: bestP, probabilityDecimal: Number(formatRational(bestP, 6)), logScore: 0 };
  }
  const obs0 = String(observations[0] ?? '');
  const oi0 = obsIndex.get(obs0);
  if (oi0 === undefined) return { ok: false, reason: `observation "${obs0}" is not in the HMM emission vocabulary` };
  const first = initial.map((p, s) => mulR(p, emission[s]![oi0]!));
  const firstNorm = normalizedWeights(first, states);
  if (!firstNorm) return { ok: false, reason: 'no positive-probability Viterbi path exists' };
  let scale = firstNorm.total;
  let delta = states.map((s) => firstNorm.dist[s]!.p);
  const psi: number[][] = [];
  for (let t = 1; t < observations.length; t += 1) {
    const obs = String(observations[t] ?? '');
    const oi = obsIndex.get(obs);
    if (oi === undefined) return { ok: false, reason: `observation "${obs}" is not in the HMM emission vocabulary` };
    const nextDelta = new Array<Rational>(n);
    const back = new Array<number>(n);
    for (let to = 0; to < n; to += 1) {
      let bestPrev = 0;
      let bestVal: Rational | null = null;
      for (let from = 0; from < n; from += 1) {
        const v = mulR(delta[from]!, transition[from]![to]!);
        if (!bestVal || cmpR(v, bestVal) > 0) { bestVal = v; bestPrev = from; }
      }
      nextDelta[to] = mulR(bestVal ?? ZERO, emission[to]![oi]!);
      back[to] = bestPrev;
    }
    const stepNorm = normalizedWeights(nextDelta, states);
    if (!stepNorm) return { ok: false, reason: 'no positive-probability Viterbi path exists' };
    scale = mulR(scale, stepNorm.total);
    delta = states.map((s) => stepNorm.dist[s]!.p);
    psi.push(back);
  }
  let bestLast = 0;
  let bestProbNorm: Rational | null = null;
  for (let s = 0; s < n; s += 1) {
    const p = delta[s]!;
    if (!bestProbNorm || cmpR(p, bestProbNorm) > 0) { bestProbNorm = p; bestLast = s; }
  }
  if (!bestProbNorm || bestProbNorm.num <= 0n) return { ok: false, reason: 'no positive-probability Viterbi path exists' };
  const bestProb = mulR(scale, bestProbNorm);
  const path: string[] = new Array(observations.length);
  path[observations.length - 1] = states[bestLast]!;
  let cursor = bestLast;
  for (let t = observations.length - 2; t >= 0; t -= 1) {
    cursor = psi[t]![cursor]!;
    path[t] = states[cursor]!;
  }
  const decimal = Number(formatRational(bestProb, 6));
  return {
    ok: true,
    path,
    probability: bestProb,
    probabilityDecimal: decimal,
    logScore: decimal > 0 ? Math.log2(decimal) : -Infinity,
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
  const compiledResult = compileHmm(model);
  if (!compiledResult.ok) return { ok: false, reason: compiledResult.reason };
  const c = compiledResult.compiled;
  const { states, observations: vocabulary, transition, emission } = c;
  const fwd = hmmForward(model, observations);
  if (!fwd.ok || !fwd.distribution) return { ok: false, reason: fwd.reason || 'filtering failed' };
  const n = states.length;
  const fwdP = states.map((s) => fwd.distribution![s]?.p ?? ZERO);
  const nextStateWeights = new Array<Rational>(n);
  for (let to = 0; to < n; to += 1) {
    let v = ZERO;
    for (let from = 0; from < n; from += 1) {
      v = addR(v, mulR(fwdP[from]!, transition[from]![to]!));
    }
    nextStateWeights[to] = v;
  }
  const nextStateNorm = normalizedWeights(nextStateWeights, states);
  if (!nextStateNorm) return { ok: false, reason: 'next-state prediction has zero mass' };
  const nextObsWeights = vocabulary.map((_obs, oi) => {
    let v = ZERO;
    for (let s = 0; s < n; s += 1) v = addR(v, mulR(nextStateNorm.dist[states[s]!]!.p, emission[s]![oi]!));
    return v;
  });
  const nextObsNorm = normalizedWeights(nextObsWeights, vocabulary);
  if (!nextObsNorm) return { ok: false, reason: 'next-observation prediction has zero mass' };
  const topState = argmax(nextStateNorm.dist, states);
  const probs = vocabulary.map((o) => nextObsNorm.dist[o]!.p);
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
  const compiledResult = compileHmm(model);
  if (!compiledResult.ok) return { ok: false, reason: compiledResult.reason };
  const c = compiledResult.compiled;
  const { states, stateIndex, obsIndex, transition, emission } = c;
  const oi = obsIndex.get(String(observation ?? ''));
  if (oi === undefined) return { ok: false, reason: `observation "${observation}" is not in the HMM emission vocabulary` };
  for (const key of Object.keys(prior)) {
    if (!stateIndex.has(key)) return { ok: false, reason: `unknown state ${key} in prior` };
  }
  const n = states.length;
  const priorP = new Array<Rational>(n);
  let priorTotal = ZERO;
  for (let s = 0; s < n; s += 1) {
    const pri = rowProb(prior[states[s]!] ?? 0);
    if (!pri) return { ok: false, reason: `invalid prior probability for ${states[s]}` };
    priorP[s] = pri;
    priorTotal = addR(priorTotal, pri);
  }
  if (cmpR(priorTotal, ONE) !== 0) {
    return { ok: false, reason: `prior distribution sums to ${priorTotal.num}/${priorTotal.den} (${formatRational(priorTotal, 6)}), expected 1` };
  }
  const predicted = new Array<Rational>(n);
  for (let to = 0; to < n; to += 1) {
    let v = ZERO;
    for (let from = 0; from < n; from += 1) {
      v = addR(v, mulR(priorP[from]!, transition[from]![to]!));
    }
    predicted[to] = v;
  }
  const next = predicted.map((v, s) => mulR(v, emission[s]![oi]!));
  const norm = normalizedWeights(next, states);
  if (!norm) return { ok: false, reason: 'observation has zero probability from this prior' };
  const top = argmax(norm.dist, states);
  return {
    ok: true,
    sequenceProbability: norm.total,
    distribution: norm.dist,
    ...(top ? { state: top.state, confidence: top.p } : {}),
  };
}
