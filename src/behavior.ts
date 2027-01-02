// Exact rational behaviorist conditioning engine.
//
// Classical conditioning follows Rescorla-Wagner prediction error
//   ΔV = α·β·(λ − ΣV)
// with exact bigint rationals, including compound stimuli (blocking), extinction,
// spontaneous recovery, habituation and generalization gradients.
// Operant conditioning uses deterministic reinforcement/punishment/extinction
// updates, deterministic schedules (FR/VR/FI/VI), shaping and a token economy.
// No RNG, no floating-point decisions; every explanation cites the exact numbers.

import {
  rat, addR, subR, mulR, divR, cmpR, formatRational, type Rational,
} from './posterior.js';

const ZERO = rat(0n, 1n);
const ONE = rat(1n, 1n);

function clamp01(v: Rational): Rational {
  if (v.num <= 0n) return ZERO;
  if (cmpR(v, ONE) >= 0) return ONE;
  return v;
}

function maxR(a: Rational, b: Rational): Rational { return cmpR(a, b) >= 0 ? a : b; }
function minR(a: Rational, b: Rational): Rational { return cmpR(a, b) <= 0 ? a : b; }

function trialCount(trials: unknown): number {
  const raw = Number(trials);
  if (Number.isFinite(raw) && raw < 0) throw new Error('trials must be a non-negative number');
  return Math.max(0, Math.floor(Number.isFinite(raw) ? raw : 0));
}

function fraction(v: Rational | null | undefined): string {
  return v ? `${v.num}/${v.den}` : '0/1';
}

function parseFraction(v: unknown, fallback: Rational): Rational {
  if (v && typeof v === 'object' && typeof (v as any).num === 'bigint') return v as Rational;
  if (typeof v === 'string') {
    const m = /^(-?\d+)\s*\/\s*(\d+)$/.exec(v.trim());
    if (m) {
      const num = BigInt(m[1]);
      const den = BigInt(m[2]);
      if (den > 0n) return rat(num, den);
    }
    const n = Number(v);
    if (Number.isFinite(n)) return parseFraction(n, fallback);
  }
  if (typeof v === 'number' && Number.isFinite(v)) {
    const text = String(v);
    if (/^-?\d+$/.test(text)) return rat(BigInt(text), 1n);
    const m = /^(-?)(\d+)(?:\.(\d+))?(?:[eE]([+-]?\d+))?$/.exec(text);
    if (!m) return fallback;
    const neg = m[1] === '-';
    const frac = m[3] ?? '';
    const exponent = Number(m[4] ?? '0');
    if (!Number.isFinite(exponent)) return fallback;
    const digits = BigInt(`${m[2] ?? '0'}${frac}`);
    const scale = exponent - frac.length;
    let num = digits;
    let den = 1n;
    if (scale >= 0) num *= 10n ** BigInt(scale);
    else den = 10n ** BigInt(-scale);
    return rat(neg ? -num : num, den);
  }
  return fallback;
}

/** Learning/salience parameters must stay in [0,1]: out-of-range values make
 * Rescorla-Wagner updates unstable and used to be hidden by a silent clamp. */
function unitRate(v: unknown, fallback: Rational, name: string): Rational {
  const parsed = parseFraction(v, fallback);
  if (parsed.num < 0n || cmpR(parsed, ONE) > 0) {
    throw new Error(`${name} must be between 0 and 1, got ${parsed.num}/${parsed.den}`);
  }
  return parsed;
}

/* ----------------------------- classical conditioning -------------------- */

export interface ConditioningOptions {
  /** CS salience α, default 1/2. */
  alpha?: Rational | string | number;
  /** US salience β, default 1/2. */
  beta?: Rational | string | number;
  /** US asymptote λ, default 1. */
  lambda?: Rational | string | number;
}

export interface Association {
  cs: string;
  us: string;
  strength: Rational;
  alpha: Rational;
  beta: Rational;
  trials: number;
  /** Total strength lost to extinction, available for spontaneous recovery. */
  extinctLost: Rational;
}

export interface ConditionResult {
  prediction: Rational;
  error: Rational;
  delta: Rational;
  strengths: Record<string, Rational>;
  explanation: string;
}

export interface HabituationState {
  baseline: Rational;
  intensity: Rational;
  exposures: number;
  decay: Rational;
}

export interface ClassicalSnapshot {
  associations: Array<{
    cs: string; us: string; strength: string; alpha: string; beta: string;
    trials: number; extinctLost: string;
  }>;
  habituation: Record<string, { baseline: string; intensity: string; exposures: number; decay: string }>;
}

export class ClassicalConditioning {
  private associations = new Map<string, Association>();
  private habituation = new Map<string, HabituationState>();

  private key(cs: string, us: string): string { return `${cs}\u0000${us}`; }

  get(cs: string, us: string): Association | undefined {
    return this.associations.get(this.key(cs, us));
  }

  /** Raw summed associative strength (R-W error term; may exceed [0,1]). */
  private sumV(compound: readonly string[], us: string): Rational {
    let total = ZERO;
    for (const cs of [...new Set(compound.filter(Boolean))]) total = addR(total, this.associations.get(this.key(cs, us))?.strength ?? ZERO);
    return total;
  }

  /** Summed associative strength elicited by a compound CS, response clamped to [0,1]. */
  predict(compound: readonly string[], us: string): Rational {
    return clamp01(this.sumV(compound, us));
  }

  /** Rescorla-Wagner conditioning trial(s); compound CS produces blocking. */
  condition(
    compound: readonly string[],
    us: string,
    options: ConditioningOptions = {},
    trials = 1,
  ): ConditionResult {
    const alpha = unitRate(options.alpha, rat(1n, 2n), 'alpha');
    const beta = unitRate(options.beta, rat(1n, 2n), 'beta');
    const lambda = parseFraction(options.lambda, ONE);
    const n = trialCount(trials);
    if (n === 0) {
      const prediction = this.predict(compound, us);
      return {
        prediction, error: subR(lambda, prediction), delta: ZERO, strengths: {},
        explanation: `R-W 0 trials: no change (P=${fraction(prediction)} λ=${fraction(lambda)})`,
      };
    }
    let last: ConditionResult = {
      prediction: ZERO, error: lambda, delta: ZERO, strengths: {}, explanation: '',
    };
    for (let t = 0; t < n; t += 1) {
      const prediction = this.sumV(compound, us);
      const error = subR(lambda, prediction);
      const deltas: Record<string, Rational> = {};
      const unique = [...new Set(compound.filter(Boolean))];
      for (const cs of unique) {
        const k = this.key(cs, us);
        const existing = this.associations.get(k);
        const a = options.alpha !== undefined ? alpha : (existing?.alpha ?? alpha);
        const b = options.beta !== undefined ? beta : (existing?.beta ?? beta);
        const delta = mulR(mulR(a, b), error);
        const nextStrength = addR(existing?.strength ?? ZERO, delta);
        this.associations.set(k, {
          cs, us,
          strength: nextStrength,
          alpha: a,
          beta: b,
          trials: (existing?.trials ?? 0) + 1,
          extinctLost: existing?.extinctLost ?? ZERO,
        });
        deltas[cs] = delta;
      }
      last = {
        prediction,
        error,
        delta: Object.values(deltas)[0] ?? ZERO,
        strengths: deltas,
        explanation: `R-W P=${fraction(prediction)} λ=${fraction(lambda)} error=${fraction(error)} Δ=${unique.map((c) => `${c}:${fraction(deltas[c]!)}`).join(',')}`,
      };
    }
    return last;
  }

  /** Extinction: R-W update with λ=0, recording lost strength for recovery. */
  extinguish(compound: readonly string[], us: string, options: ConditioningOptions = {}, trials = 1): ConditionResult {
    const alpha = unitRate(options.alpha, rat(1n, 2n), 'alpha');
    const beta = unitRate(options.beta, rat(1n, 2n), 'beta');
    const n = trialCount(trials);
    if (n === 0) {
      const prediction = this.predict(compound, us);
      return {
        prediction, error: subR(ZERO, prediction), delta: ZERO, strengths: {},
        explanation: `extinction 0 trials: no change (P=${fraction(prediction)})`,
      };
    }
    let last: ConditionResult = { prediction: ZERO, error: ZERO, delta: ZERO, strengths: {}, explanation: '' };
    for (let t = 0; t < n; t += 1) {
      const prediction = this.sumV(compound, us);
      const error = subR(ZERO, prediction);
      const deltas: Record<string, Rational> = {};
      const unique = [...new Set(compound.filter(Boolean))];
      for (const cs of unique) {
        const k = this.key(cs, us);
        const existing = this.associations.get(k);
        if (!existing) continue;
        const a = options.alpha !== undefined ? alpha : (existing.alpha ?? alpha);
        const b = options.beta !== undefined ? beta : (existing.beta ?? beta);
        const delta = mulR(mulR(a, b), error);
        const nextStrength = addR(existing.strength, delta);
        const lost = delta.num < 0n ? addR(existing.extinctLost, rat(-delta.num, delta.den)) : existing.extinctLost;
        this.associations.set(k, {
          ...existing,
          strength: nextStrength,
          trials: existing.trials + 1,
          extinctLost: lost,
        });
        deltas[cs] = delta;
      }
      last = {
        prediction,
        error,
        delta: Object.values(deltas)[0] ?? ZERO,
        strengths: deltas,
        explanation: `extinction P=${fraction(prediction)} error=${fraction(error)} Δ=${unique.map((c) => `${c}:${fraction(deltas[c]!)}`).join(',')}`,
      };
    }
    return last;
  }

  /**
   * Spontaneous recovery after rest periods: each period restores `rate` of
   * the remaining extinct strength, i.e. a compounding factor
   * 1-(1-rate)^periods, never above the strength lost to extinction.
   */
  spontaneousRecovery(
    compound: readonly string[],
    us: string,
    restPeriods = 1,
    rate: Rational = rat(1n, 4n),
  ): { recovered: Rational; strengths: Record<string, Rational>; explanation: string } {
    const periods = Math.max(0, Math.floor(Number(restPeriods) || 0));
    const r = clamp01(rate);
    let factor = ZERO;
    if (periods > 0) {
      let pow = ONE;
      let base = subR(ONE, r);
      let e = BigInt(periods);
      while (e > 0n) {
        if (e & 1n) pow = mulR(pow, base);
        base = mulR(base, base);
        e >>= 1n;
      }
      factor = subR(ONE, pow);
    }
    factor = clamp01(factor);
    let recovered = ZERO;
    const strengths: Record<string, Rational> = {};
    for (const cs of [...new Set(compound)]) {
      const k = this.key(cs, us);
      const existing = this.associations.get(k);
      if (!existing) continue;
      const amount = mulR(existing.extinctLost, factor);
      const gain = minR(amount, existing.extinctLost);
      const nextStrength = addR(existing.strength, gain);
      this.associations.set(k, {
        ...existing,
        strength: nextStrength,
        extinctLost: subR(existing.extinctLost, gain),
      });
      recovered = addR(recovered, gain);
      strengths[cs] = nextStrength;
    }
    return {
      recovered,
      strengths,
      explanation: `spontaneous recovery ×${periods} at rate ${fraction(rate)}: +${fraction(recovered)}`,
    };
  }

  /** Present a stimulus for habituation: intensity decays toward zero. */
  habituate(stimulus: string, trials = 1, decay: Rational = rat(3n, 4n)): HabituationState {
    const key = String(stimulus || 'stimulus');
    const existing = this.habituation.get(key) ?? {
      baseline: ONE, intensity: ONE, exposures: 0, decay: clamp01(decay),
    };
    const n = trialCount(trials);
    if (n === 0) return existing;
    let intensity = existing.intensity;
    const d = clamp01(decay);
    for (let i = 0; i < n; i += 1) intensity = mulR(intensity, d);
    const next: HabituationState = {
      baseline: existing.baseline,
      intensity,
      exposures: existing.exposures + n,
      decay: d,
    };
    this.habituation.set(key, next);
    return next;
  }

  /** Dishabituation: a strong/unexpected stimulus restores the baseline response. */
  dishabituate(stimulus: string): HabituationState {
    const key = String(stimulus || 'stimulus');
    const existing = this.habituation.get(key) ?? {
      baseline: ONE, intensity: ONE, exposures: 0, decay: rat(3n, 4n),
    };
    const next = { ...existing, intensity: existing.baseline };
    this.habituation.set(key, next);
    return next;
  }

  habituationOf(stimulus: string): HabituationState | undefined {
    return this.habituation.get(String(stimulus || 'stimulus'));
  }

  /**
   * Generalization gradient: response to a similar stimulus = V(cs) × similarity
   * summed across trained CS and clamped to [0,1].
   */
  generalizedResponse(us: string, similarities: Readonly<Record<string, Rational>>): Rational {
    let total = ZERO;
    for (const [cs, similarity] of Object.entries(similarities || {})) {
      const v = this.associations.get(this.key(cs, us))?.strength ?? ZERO;
      total = addR(total, mulR(v, clamp01(similarity)));
    }
    return clamp01(total);
  }

  /**
   * Discrimination training: CS+ predicts US+ and CS− predicts no US (extinction).
   * Opposite training pairs reduce generalization between similar cues.
   */
  discrimination(
    csPlus: readonly string[],
    usPlus: string,
    csMinus: readonly string[],
    usMinus: string,
    trials = 1,
    options: ConditioningOptions = {},
  ): { plus: ConditionResult[]; minus: ConditionResult[]; explanation: string } {
    const n = trialCount(trials);
    if (n === 0) return { plus: [], minus: [], explanation: 'discrimination 0 trials: no change' };
    const plus: ConditionResult[] = [];
    const minus: ConditionResult[] = [];
    for (let i = 0; i < n; i += 1) {
      plus.push(this.condition(csPlus, usPlus, options, 1));
      minus.push(this.extinguish(csMinus, usMinus, options, 1));
    }
    return {
      plus, minus,
      explanation: `discrimination ${n} trial${n === 1 ? '' : 's'}: CS+→US+ conditioned, CS−→US− extinguished`,
    };
  }

  /** Deterministically bound state by dropping weakest associations first. */
  prune(maxAssociations = 2048): number {
    if (this.associations.size <= maxAssociations) return 0;
    const absOf = (r: Rational): Rational => ({ num: r.num < 0n ? -r.num : r.num, den: r.den });
    const ranked = [...this.associations.entries()].sort((a, b) => {
      const cmp = cmpR(absOf(a[1].strength), absOf(b[1].strength));
      if (cmp !== 0) return cmp;
      const trialCmp = (a[1].trials ?? 0) - (b[1].trials ?? 0);
      if (trialCmp !== 0) return trialCmp;
      const ak = `${a[1].cs}\u0000${a[1].us}`;
      const bk = `${b[1].cs}\u0000${b[1].us}`;
      return ak.localeCompare(bk);
    });
    const remove = this.associations.size - Math.max(0, Math.floor(maxAssociations));
    for (let i = 0; i < remove; i += 1) this.associations.delete(ranked[i]![0]);
    if (this.associations.size > maxAssociations) {
      const kept = new Map<string, Association>();
      for (const [k, v] of ranked.slice(remove)) kept.set(k, v);
      this.associations = kept;
    }
    return remove;
  }

  snapshot(): ClassicalSnapshot {
    const associations = [...this.associations.values()]
      .sort((a, b) => `${a.cs}\u0000${a.us}`.localeCompare(`${b.cs}\u0000${b.us}`))
      .map((a) => ({
        cs: a.cs, us: a.us, strength: fraction(a.strength),
        alpha: fraction(a.alpha), beta: fraction(a.beta),
        trials: a.trials, extinctLost: fraction(a.extinctLost),
      }));
    const habituation: ClassicalSnapshot['habituation'] = {};
    for (const [k, h] of [...this.habituation.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
      habituation[k] = {
        baseline: fraction(h.baseline), intensity: fraction(h.intensity),
        exposures: h.exposures, decay: fraction(h.decay),
      };
    }
    return { associations, habituation };
  }

  static fromSnapshot(snap: ClassicalSnapshot | null | undefined): ClassicalConditioning {
    const model = new ClassicalConditioning();
    for (const row of snap?.associations || []) {
      if (!row || typeof row.cs !== 'string' || typeof row.us !== 'string') continue;
      model.associations.set(model.key(row.cs, row.us), {
        cs: row.cs, us: row.us,
        strength: parseFraction(row.strength, ZERO),
        alpha: unitRate(row.alpha, rat(1n, 2n), 'alpha'),
        beta: unitRate(row.beta, rat(1n, 2n), 'beta'),
        trials: Math.max(0, Math.floor(Number(row.trials) || 0)),
        extinctLost: parseFraction(row.extinctLost, ZERO),
      });
    }
    for (const [k, h] of Object.entries(snap?.habituation || {})) {
      if (!h) continue;
      model.habituation.set(k, {
        baseline: parseFraction(h.baseline, ONE),
        intensity: parseFraction(h.intensity, ONE),
        exposures: Math.max(0, Math.floor(Number(h.exposures) || 0)),
        decay: parseFraction(h.decay, rat(3n, 4n)),
      });
    }
    return model;
  }
}

/* ------------------------------ operant conditioning --------------------- */

export type ConsequenceKind = 'reinforcement' | 'punishment' | 'extinction';

export type ScheduleType =
  | 'continuous' | 'extinction'
  | 'fixed-ratio' | 'variable-ratio'
  | 'fixed-responses' | 'variable-responses'
  // Legacy aliases: this discrete engine has no wall clock, so interval
  // schedules are counted in responses, not elapsed time.
  | 'fixed-interval' | 'variable-interval';

export interface Schedule {
  type: ScheduleType;
  /** FR/fixed-responses or legacy FI requirement when pattern is absent. */
  value?: number;
  /** VR/variable-responses or legacy VI deterministic requirement cycle. */
  pattern?: readonly number[];
}

export interface ScheduleState {
  responses: number;
  elapsed: number;
  sinceLast: number;
  patternIndex: number;
  lastDelivered: boolean;
}

export interface OperantRecord {
  context: string;
  response: string;
  strength: Rational;
  responses: number;
  reinforcements: number;
  punishments: number;
  extinctions: number;
  totalReinforcement: Rational;
  totalPunishment: Rational;
  tokens: Rational;
  scheduleState: ScheduleState;
  lastOutcome?: ConsequenceKind;
}

export interface OperantOptions {
  learningRate?: Rational | string | number;
  threshold?: Rational | string | number;
}

export interface OperantSnapshot {
  records: Array<{
    context: string; response: string; strength: string;
    responses: number; reinforcements: number; punishments: number; extinctions: number;
    totalReinforcement: string; totalPunishment: string; tokens: string;
    scheduleState: ScheduleState; lastOutcome?: ConsequenceKind;
  }>;
}

function defaultScheduleState(): ScheduleState {
  return { responses: 0, elapsed: 0, sinceLast: 0, patternIndex: 0, lastDelivered: false };
}

function schedulePattern(schedule: Schedule): number[] {
  return (schedule.pattern || []).map((n) => Math.max(1, Math.floor(Number(n) || 1))).filter((n) => n > 0);
}

function patternRequirement(schedule: Schedule, state: ScheduleState): number {
  const pattern = schedulePattern(schedule);
  const fallback = Math.max(1, Math.floor(Number(schedule.value) || 1));
  if (!pattern.length) return fallback;
  return pattern[state.patternIndex % pattern.length]!;
}

export class OperantConditioning {
  private records = new Map<string, OperantRecord>();
  private defaultRate: Rational;

  constructor(learningRate: Rational | string | number = rat(1n, 2n)) {
    // Historical constructor contract: default rate is clamped to [0,1]
    // (B1 exact scientific-notation parsing relies on this). Per-call
    // learningRate options are validated strictly by unitRate above.
    this.defaultRate = clamp01(parseFraction(learningRate, rat(1n, 2n)));
  }

  private key(context: string, response: string): string { return `${context}\u0000${response}`; }

  get(context: string, response: string): OperantRecord | undefined {
    return this.records.get(this.key(context, response));
  }

  private ensure(context: string, response: string): OperantRecord {
    const k = this.key(context, response);
    let rec = this.records.get(k);
    if (!rec) {
      rec = {
        context, response, strength: ZERO, responses: 0,
        reinforcements: 0, punishments: 0, extinctions: 0,
        totalReinforcement: ZERO, totalPunishment: ZERO, tokens: ZERO,
        scheduleState: defaultScheduleState(),
      };
      this.records.set(k, rec);
    }
    return rec;
  }

  private rate(options: OperantOptions): Rational {
    return unitRate(options.learningRate, this.defaultRate, 'learningRate');
  }

  /** Deliver a consequence without schedule gating. */
  consequence(
    context: string,
    response: string,
    kind: ConsequenceKind,
    magnitude: Rational | string | number = ONE,
    options: OperantOptions = {},
  ): { strength: Rational; record: OperantRecord; changed: Rational; explanation: string } {
    const rec = this.ensure(context, response);
    const lr = this.rate(options);
    const mag = maxR(ZERO, parseFraction(magnitude, ONE));
    let changed = ZERO;
    if (kind === 'reinforcement') {
      const delta = mulR(mulR(lr, mag), subR(ONE, rec.strength));
      changed = delta;
      rec.strength = clamp01(addR(rec.strength, delta));
      rec.reinforcements += 1;
      rec.totalReinforcement = addR(rec.totalReinforcement, mag);
      rec.tokens = addR(rec.tokens, mag);
    } else if (kind === 'punishment') {
      const factor = clamp01(mulR(lr, mag));
      const delta = subR(ZERO, mulR(rec.strength, factor));
      changed = delta;
      rec.strength = clamp01(subR(rec.strength, mulR(rec.strength, factor)));
      rec.punishments += 1;
      rec.totalPunishment = addR(rec.totalPunishment, mag);
    } else {
      const delta = subR(ZERO, mulR(rec.strength, lr));
      changed = delta;
      rec.strength = clamp01(subR(rec.strength, mulR(rec.strength, lr)));
      rec.extinctions += 1;
    }
    rec.lastOutcome = kind;
    return {
      strength: rec.strength,
      record: rec,
      changed,
      explanation: `${kind} ${context}/${response} magnitude=${fraction(mag)}: strength ${fraction(rec.strength)} (Δ=${fraction(changed)})`,
    };
  }

  reinforce(context: string, response: string, magnitude: Rational | string | number = ONE, options: OperantOptions = {}) {
    return { ...this.consequence(context, response, 'reinforcement', magnitude, options), delivered: true };
  }

  punish(context: string, response: string, magnitude: Rational | string | number = ONE, options: OperantOptions = {}) {
    return this.consequence(context, response, 'punishment', magnitude, options);
  }

  extinguish(context: string, response: string, options: OperantOptions = {}) {
    return this.consequence(context, response, 'extinction', ZERO, options);
  }

  /** Advance a deterministic reinforcement schedule and deliver on its rule. */
  respond(
    context: string,
    response: string,
    schedule: Schedule = { type: 'continuous' },
    magnitude: Rational | string | number = ONE,
    options: OperantOptions = {},
  ): {
    delivered: boolean; strength: Rational; record: OperantRecord; scheduleState: ScheduleState;
    changed: Rational; explanation: string;
  } {
    const rec = this.ensure(context, response);
    const st = rec.scheduleState;
    rec.responses += 1;
    st.responses += 1;
    st.elapsed += 1;
    st.sinceLast += 1;
    let delivered = false;
    switch (schedule.type) {
      case 'continuous':
        delivered = true;
        break;
      case 'extinction':
        delivered = false;
        break;
      case 'fixed-ratio':
      case 'fixed-responses': {
        const req = Math.max(1, Math.floor(Number(schedule.value) || 1));
        delivered = st.sinceLast >= req;
        if (delivered) st.sinceLast = 0;
        break;
      }
      case 'variable-ratio':
      case 'variable-responses': {
        const req = patternRequirement(schedule, st);
        delivered = st.sinceLast >= req;
        if (delivered) {
          st.sinceLast = 0;
          st.patternIndex = (st.patternIndex + 1) % Math.max(1, schedulePattern(schedule).length || 1);
        }
        break;
      }
      case 'fixed-interval': {
        // Legacy response-counted alias (no wall clock exists in this engine).
        const req = Math.max(1, Math.floor(Number(schedule.value) || 1));
        delivered = st.elapsed >= req;
        if (delivered) st.elapsed = 0;
        break;
      }
      case 'variable-interval': {
        // Legacy response-counted alias (no wall clock exists in this engine).
        const req = patternRequirement(schedule, st);
        delivered = st.elapsed >= req;
        if (delivered) {
          st.elapsed = 0;
          st.patternIndex = (st.patternIndex + 1) % Math.max(1, schedulePattern(schedule).length || 1);
        }
        break;
      }
      default:
        delivered = false;
    }
    st.lastDelivered = delivered;
    if (delivered) {
      const res = this.consequence(context, response, 'reinforcement', magnitude, options);
      return {
        delivered: true,
        strength: res.strength,
        record: res.record,
        scheduleState: st,
        changed: res.changed,
        explanation: `${schedule.type} delivered: ${res.explanation} (responses=${rec.responses})`,
      };
    }
    rec.lastOutcome = 'extinction';
    return {
      delivered: false,
      strength: rec.strength,
      record: rec,
      scheduleState: st,
      changed: ZERO,
      explanation: `${schedule.type} not delivered: response #${rec.responses}, strength=${fraction(rec.strength)}`,
    };
  }

  /** Token economy: spend earned tokens; response cost subtracts tokens and punishes mildly. */
  spendTokens(context: string, response: string, amount: Rational | string | number = ONE, options: OperantOptions = {}): {
    spent: Rational; tokens: Rational; record: OperantRecord; explanation: string;
  } {
    const rec = this.ensure(context, response);
    const want = maxR(ZERO, parseFraction(amount, ZERO));
    const spent = minR(rec.tokens, want);
    rec.tokens = subR(rec.tokens, spent);
    if (want.num > 0n) {
      const punishMag = divR(spent, want);
      const res = this.consequence(context, response, 'punishment', punishMag, options);
      return {
        spent,
        tokens: rec.tokens,
        record: res.record,
        explanation: `response cost ${fraction(spent)}/${fraction(want)} token${want.num === 1n && want.den === 1n ? '' : 's'}; ${res.explanation}`,
      };
    }
    return { spent: ZERO, tokens: rec.tokens, record: rec, explanation: 'response cost 0: no change' };
  }

  private sortedCandidates(context: string, candidates: readonly string[]): Array<{ response: string; strength: Rational; responses: number }> {
    const list = [...new Set(candidates.map(String).filter(Boolean))];
    return list.map((response) => {
      const rec = this.records.get(this.key(context, response));
      return { response, strength: rec?.strength ?? ZERO, responses: rec?.responses ?? 0 };
    }).sort((a, b) => cmpR(b.strength, a.strength) || a.responses - b.responses || a.response.localeCompare(b.response));
  }

  /** Deterministic behavior selection: strongest response; ties pick least-practiced then id. */
  choose(context: string, candidates: readonly string[]): {
    action: string; strength: Rational; reason: string;
    alternatives: Array<{ response: string; strength: string; responses: number }>;
  } {
    const sorted = this.sortedCandidates(context, candidates);
    if (!sorted.length) return { action: 'none', strength: ZERO, reason: 'no candidate responses', alternatives: [] };
    const best = sorted[0]!;
    const ties = sorted.filter((r) => cmpR(r.strength, best.strength) === 0).length > 1;
    return {
      action: best.response,
      strength: best.strength,
      reason: `selected ${best.response} P(strength)=${fraction(best.strength)}`
        + (ties ? ' (tie: least practiced then lexicographic)' : ''),
      alternatives: sorted.slice(1).map((r) => ({ response: r.response, strength: fraction(r.strength), responses: r.responses })),
    };
  }

  /** Successive approximation: report each chain step and the next response to reinforce. */
  shapingPlan(context: string, chain: readonly string[], options: OperantOptions = {}): {
    context: string;
    steps: Array<{ response: string; strength: Rational; met: boolean; order: number }>;
    nextResponse: string | null;
    ready: boolean;
    threshold: Rational;
    explanation: string;
  } {
    const threshold = clamp01(parseFraction(options.threshold, rat(1n, 2n)));
    const steps = [...chain].filter(Boolean).map((response, order) => {
      const strength = this.records.get(this.key(context, response))?.strength ?? ZERO;
      return { response, strength, met: cmpR(strength, threshold) >= 0, order };
    });
    const next = steps.find((s) => !s.met) || null;
    return {
      context,
      steps,
      nextResponse: next?.response ?? null,
      ready: !next && steps.length > 0,
      threshold,
      explanation: next
        ? `shaping step ${next.order + 1}/${steps.length}: reinforce ${next.response} (strength ${fraction(next.strength)} < ${fraction(threshold)})`
        : 'shaping chain complete: every response meets the threshold',
    };
  }

  /** Reinforce the current shaping step (successive approximation). */
  trainShapingStep(context: string, chain: readonly string[], options: OperantOptions = {}, magnitude: Rational | string | number = rat(1n, 2n)): {
    plan: ReturnType<OperantConditioning['shapingPlan']>;
    reinforced: string | null;
    result?: ReturnType<OperantConditioning['reinforce']>;
  } {
    const plan = this.shapingPlan(context, chain, options);
    const target = plan.nextResponse;
    if (!target) return { plan, reinforced: null };
    const result = this.reinforce(context, target, magnitude, options);
    return { plan: this.shapingPlan(context, chain, options), reinforced: target, result };
  }

  /** Deterministically bound state by dropping weakest responses first. */
  prune(maxRecords = 4096): number {
    if (this.records.size <= maxRecords) return 0;
    const ranked = [...this.records.entries()].sort((a, b) => {
      const cmp = cmpR(a[1].strength, b[1].strength);
      if (cmp !== 0) return cmp;
      const ak = `${a[1].context}\u0000${a[1].response}`;
      const bk = `${b[1].context}\u0000${b[1].response}`;
      return ak.localeCompare(bk);
    });
    const remove = this.records.size - Math.max(0, Math.floor(maxRecords));
    for (let i = 0; i < remove; i += 1) this.records.delete(ranked[i]![0]);
    if (this.records.size > maxRecords) {
      const kept = new Map<string, OperantRecord>();
      for (const [k, v] of ranked.slice(remove)) kept.set(k, v);
      this.records = kept;
    }
    return remove;
  }

  snapshot(): OperantSnapshot {
    const records = [...this.records.values()]
      .sort((a, b) => `${a.context}\u0000${a.response}`.localeCompare(`${b.context}\u0000${b.response}`))
      .map((r) => ({
        context: r.context, response: r.response, strength: fraction(r.strength),
        responses: r.responses, reinforcements: r.reinforcements,
        punishments: r.punishments, extinctions: r.extinctions,
        totalReinforcement: fraction(r.totalReinforcement),
        totalPunishment: fraction(r.totalPunishment),
        tokens: fraction(r.tokens),
        scheduleState: { ...r.scheduleState },
        ...(r.lastOutcome ? { lastOutcome: r.lastOutcome } : {}),
      }));
    return { records };
  }

  static fromSnapshot(snap: OperantSnapshot | null | undefined, learningRate: Rational = rat(1n, 2n)): OperantConditioning {
    const model = new OperantConditioning(learningRate);
    for (const row of snap?.records || []) {
      if (!row || typeof row.context !== 'string' || typeof row.response !== 'string') continue;
      model.records.set(model.key(row.context, row.response), {
        context: row.context, response: row.response,
        strength: clamp01(parseFraction(row.strength, ZERO)),
        responses: Math.max(0, Math.floor(Number(row.responses) || 0)),
        reinforcements: Math.max(0, Math.floor(Number(row.reinforcements) || 0)),
        punishments: Math.max(0, Math.floor(Number(row.punishments) || 0)),
        extinctions: Math.max(0, Math.floor(Number(row.extinctions) || 0)),
        totalReinforcement: parseFraction(row.totalReinforcement, ZERO),
        totalPunishment: parseFraction(row.totalPunishment, ZERO),
        tokens: parseFraction(row.tokens, ZERO),
        scheduleState: row.scheduleState ? { ...defaultScheduleState(), ...row.scheduleState } : defaultScheduleState(),
        ...(row.lastOutcome ? { lastOutcome: row.lastOutcome } : {}),
      });
    }
    return model;
  }
}

/** One ABC (antecedent-behavior-consequence) functional-analysis record. */
export interface AbcRecord {
  antecedent: string;
  behavior: string;
  consequence: string;
  valence: 'reinforcement' | 'punishment' | 'extinction';
  effect: string;
}

export function abcRecord(
  antecedent: string,
  behavior: string,
  consequence: string,
  valence: 'reinforcement' | 'punishment' | 'extinction' = 'reinforcement',
): AbcRecord {
  const effect = valence === 'reinforcement'
    ? 'behavior is more likely in this antecedent context'
    : valence === 'punishment'
      ? 'behavior is less likely in this antecedent context'
      : 'behavior weakens toward extinction without reinforcement';
  return { antecedent, behavior, consequence, valence, effect };
}

export { formatRational as formatBehaviorRational };
