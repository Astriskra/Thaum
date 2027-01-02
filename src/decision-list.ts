// Exact deterministic decision-list learning from fixed-vocabulary ledger rows.
//
// Greedy sequential covering (CN2/RIPPER-style) with exact rational Bayesian
// evidence and MDL bits. Features are only fixed-vocabulary ledger tags (never
// paths, source text, or raw session ids); rules are data, deterministic for a
// given ledger, and must satisfy support, precision, Bayes-factor and MDL gates.
// No model, no randomness, no floating point in any decision.
import { createHash } from 'node:crypto';
import {
  rat, subR, mulR, divR, cmpR, type Rational,
} from './posterior.js';
import { codelengthBits } from './sequential.js';
import { betaBinomialMarginal } from './expert.js';
import { activeLearning, appendLearning, type LearningEntry } from './learn-store.js';
import { hasOwn, setOwn } from './records.js';
import type { Opts } from './types.js';

export const DECISION_FEATURE_KEYS = [
  'lang', 'tier', 'rule', 'shape', 'size', 'candidates', 'kind', 'reason',
  'transition', 'format', 'intent', 'strategy', 'harness',
] as const;

export type DecisionFeatureKey = typeof DECISION_FEATURE_KEYS[number];

export interface LedgerExample {
  id: string;
  features: Record<string, string>;
  label: string;
  strategy?: string;
  turn?: string;
  session?: string;
  pathHash?: string;
}

export interface DecisionListRule {
  id: string;
  when: Record<string, string>;
  then: string;
  matches: number;
  positives: number;
  negatives: number;
  precision: Rational;
  laplace: Rational;
  bayesFactor: Rational;
  mdlGainBits: number;
  evidence: string[];
  counterexamples: string[];
  reason: string;
}

export interface DecisionListResult {
  ok: boolean;
  reason?: string;
  rules: DecisionListRule[];
  defaultLabel: string;
  positiveLabel: string;
  negativeLabel: string;
  totalExamples: number;
  positives: number;
  negatives: number;
  explanation: string;
}

export interface LearnDecisionListOptions {
  positiveLabel?: string;
  negativeLabel?: string;
  maxRules?: number;
  maxConditions?: number;
  minSupport?: number;
  minPrecision?: Rational;
  minBayesFactor?: Rational;
  allowEmptyRule?: boolean;
  maxFeatures?: number;
  excludeFeatures?: readonly string[];
}

function token(value: unknown): string {
  return String(value ?? '').trim().toLowerCase().replace(/[^a-z0-9_:.+-]+/g, '_').slice(0, 40);
}

/** Public fixed-vocabulary tag normalizer shared with proposal evidence filters. */
export function tagToken(value: unknown): string {
  return token(value);
}

/** Fixed-vocabulary features from a ledger row's tags; unknown values dropped. */
export function featuresFromTags(
  tags: Record<string, unknown> | null | undefined,
  exclude: readonly string[] = [],
): Record<string, string> {
  const skip = new Set(exclude.map(String));
  const out: Record<string, string> = {};
  if (!tags || typeof tags !== 'object') return out;
  for (const key of [...DECISION_FEATURE_KEYS].sort()) {
    if (skip.has(key)) continue;
    const raw = (tags as Record<string, unknown>)[key];
    if (raw === undefined || raw === null) continue;
    const value = token(raw);
    if (!value || value === 'unknown' || value === 'other' || value === '*') continue;
    out[key] = value;
  }
  return out;
}

/** Extract labeled fixed-vocabulary examples from the metrics ledger. */
export function ledgerExamples(
  rows: readonly Record<string, any>[],
  opts: { includeFeedback?: boolean; excludeFeatures?: readonly string[] } = {},
): LedgerExample[] {
  const out: LedgerExample[] = [];
  for (const row of rows || []) {
    if (!row || typeof row !== 'object') continue;
    const tags = row.tags && typeof row.tags === 'object' ? row.tags as Record<string, any> : {};
    const id = typeof row.hash === 'string' && row.hash ? row.hash : `seq:${String(row.seq ?? out.length)}`;
    if (row.name === 'tool_verdict') {
      if (tags.verdict !== 'ok' && tags.verdict !== 'failed') continue;
      const strategy = tags.strategy !== undefined ? token(tags.strategy) : '';
      out.push({
        id,
        features: featuresFromTags(tags, opts.excludeFeatures),
        label: tags.verdict === 'ok' ? 'ok' : 'failed',
        ...(strategy ? { strategy } : {}),
        ...(tags.turn ? { turn: String(tags.turn) } : {}),
        ...(tags.session ? { session: String(tags.session) } : {}),
        ...(tags.pathHash ? { pathHash: String(tags.pathHash) } : {}),
      });
    } else if (opts.includeFeedback !== false && row.name === 'feedback') {
      if (tags.ok !== 'ok' && tags.ok !== 'bad') continue;
      out.push({
        id,
        features: featuresFromTags(tags, opts.excludeFeatures),
        label: tags.ok === 'ok' ? 'ok' : 'failed',
        ...(tags.turn ? { turn: String(tags.turn) } : {}),
        ...(tags.session ? { session: String(tags.session) } : {}),
        ...(tags.pathHash ? { pathHash: String(tags.pathHash) } : {}),
      });
    }
  }
  return out;
}

export function matchesWhen(when: Readonly<Record<string, string>>, features: Readonly<Record<string, string>>): boolean {
  for (const [k, v] of Object.entries(when || {})) {
    const feature = hasOwn(features, k) ? features[k] ?? '' : '';
    if (String(feature).toLowerCase() !== String(v).toLowerCase()) return false;
  }
  return true;
}

function bitCount(mask: bigint): number {
  let count = 0;
  let x = mask;
  while (x > 0n) {
    let n = Number(x & 0xffffffffn);
    n -= (n >>> 1) & 0x55555555;
    n = (n & 0x33333333) + ((n >>> 2) & 0x33333333);
    count += (((n + (n >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
    x >>= 32n;
  }
  return count;
}

function examplesFromMask<T extends { features?: Record<string, string> }>(mask: bigint, examples: readonly T[]): T[] {
  const out: T[] = [];
  let base = 0;
  let x = mask;
  while (x > 0n) {
    let word = Number(x & 0xffffffffn);
    while (word) {
      const low = word & -word;
      const bit = 31 - Math.clz32(low);
      const index = base + bit;
      if (index < examples.length) out.push(examples[index]!);
      word &= word - 1;
    }
    x >>= 32n;
    base += 32;
  }
  return out;
}

/** Inverted-index + bitset over examples' fixed-vocabulary features. */
class ExampleBits {
  readonly examples: readonly LedgerExample[];
  readonly universe: bigint;
  readonly byKey = new Map<string, Map<string, bigint>>();
  readonly keyMask = new Map<string, bigint>();

  constructor(examples: readonly LedgerExample[]) {
    this.examples = examples;
    this.universe = (1n << BigInt(examples.length)) - 1n;
    for (let i = 0; i < examples.length; i += 1) {
      const bit = 1n << BigInt(i);
      const features = examples[i]!.features || {};
      for (const [key, raw] of Object.entries(features)) {
        if (raw === undefined || raw === null) continue;
        const value = String(raw).toLowerCase();
        let bucket = this.byKey.get(key);
        if (!bucket) {
          bucket = new Map<string, bigint>();
          this.byKey.set(key, bucket);
        }
        bucket.set(value, (bucket.get(value) ?? 0n) | bit);
        this.keyMask.set(key, (this.keyMask.get(key) ?? 0n) | bit);
      }
    }
  }

  maskFor(when: Readonly<Record<string, string>>): bigint {
    let mask = this.universe;
    for (const [key, raw] of Object.entries(when || {})) {
      const bucket = this.byKey.get(key);
      if (!bucket) return 0n;
      const values = bucket.get(String(raw).toLowerCase());
      if (values === undefined) return 0n;
      mask &= values;
      if (!mask) return 0n;
    }
    return mask;
  }

  keysIn(mask: bigint, allowed?: ReadonlySet<string>): string[] {
    const out: string[] = [];
    for (const [key, keyMask] of this.keyMask) {
      if  ((keyMask & mask) === 0n) continue;
      if (allowed && !allowed.has(key)) continue;
      out.push(key);
    }
    return out.sort();
  }

  valuesIn(key: string, mask: bigint): string[] {
    const bucket = this.byKey.get(key);
    if (!bucket) return [];
    const out: string[] = [];
    for (const [value, valueMask] of bucket) {
      if ((valueMask & mask) !== 0n) out.push(value);
    }
    return out.sort();
  }
}

function rationalPow(base: Rational, exp: bigint): Rational {
  if (exp <= 0n) return rat(1n, 1n);
  let result = rat(1n, 1n);
  let b = base;
  let e = exp;
  while (e > 0n) {
    if (e & 1n) result = mulR(result, b);
    b = mulR(b, b);
    e >>= 1n;
  }
  return result;
}

const CODE_BITS_CACHE = new Map<string, bigint>();
const CODE_BITS_CACHE_LIMIT = 2048;

function codeBits(p: Rational): bigint {
  if (p.num <= 0n) return 64n;
  if (p.num >= p.den) return 0n;
  const key = `${p.num}/${p.den}`;
  const hit = CODE_BITS_CACHE.get(key);
  if (hit !== undefined) return hit;
  const value = codelengthBits(p).hi;
  if (CODE_BITS_CACHE.size >= CODE_BITS_CACHE_LIMIT) {
    const oldest = CODE_BITS_CACHE.keys().next().value as string | undefined;
    if (oldest !== undefined) CODE_BITS_CACHE.delete(oldest);
  }
  CODE_BITS_CACHE.set(key, value);
  return value;
}

function mdlGainBits(tp: number, fp: number, p0: Rational, precision: Rational, conditions: number): number {
  const baseline = BigInt(tp) * codeBits(p0) + BigInt(fp) * codeBits(subR(rat(1n, 1n), p0));
  const rule = BigInt(tp) * codeBits(precision) + BigInt(fp) * codeBits(subR(rat(1n, 1n), precision));
  const description = BigInt(conditions) * 16n + 8n;
  const gain = baseline - rule - description;
  // Keep it within a JSON-safe integer; tiny datasets can be negative.
  const capped = gain > 1_000_000_000n ? 1_000_000_000n : gain < -1_000_000_000n ? -1_000_000_000n : gain;
  return Number(capped);
}

interface CountScore {
  precision: Rational;
  laplace: Rational;
  bayesFactor: Rational;
  mdlGainBits: number;
}

const SCORE_CACHE_LIMIT = 8192;
const SCORE_CACHE = new Map<string, CountScore>();

function scoreCounts(tp: number, fp: number, p0: Rational, conditions: number): CountScore {
  const key = `${tp}|${fp}|${p0.num}/${p0.den}|${conditions}`;
  const cached = SCORE_CACHE.get(key);
  if (cached) {
    SCORE_CACHE.delete(key);
    SCORE_CACHE.set(key, cached);
    return cached;
  }
  const n = tp + fp;
  const precision = n > 0 ? rat(BigInt(tp), BigInt(n)) : rat(0n, 1n);
  const laplace = rat(BigInt(tp + 1), BigInt(n + 2));
  let bayesFactor = rat(0n, 1n);
  try {
    const marginal = betaBinomialMarginal(tp, fp);
    if (!marginal) throw new Error(`bounded computation: beta-binomial marginal unavailable for n=${n} > 4000`);
    const nullLik = mulR(rationalPow(p0, BigInt(tp)), rationalPow(subR(rat(1n, 1n), p0), BigInt(fp)));
    bayesFactor = nullLik.num > 0n ? divR(marginal, nullLik) : rat(0n, 1n);
  } catch {
    bayesFactor = rat(0n, 1n); // bounded computation: fail closed, never crash propose
  }
  const value: CountScore = {
    precision, laplace, bayesFactor,
    mdlGainBits: mdlGainBits(tp, fp, p0, precision, conditions),
  };
  if (SCORE_CACHE.size >= SCORE_CACHE_LIMIT) {
    const oldest = SCORE_CACHE.keys().next().value as string | undefined;
    if (oldest !== undefined) SCORE_CACHE.delete(oldest);
  }
  SCORE_CACHE.set(key, value);
  return value;
}

interface ScoredRule {
  when: Record<string, string>;
  positiveCount: number;
  negativeCount: number;
  precision: Rational;
  laplace: Rational;
  bayesFactor: Rational;
  mdlGainBits: number;
}

// Negative means `a` is preferred. Higher BF/precision/support, fewer
// counterexamples, then fewer conditions, then deterministic JSON order.
function betterRule(a: ScoredRule, b: ScoredRule): number {
  return cmpR(b.bayesFactor, a.bayesFactor)
    || cmpR(b.precision, a.precision)
    || b.positiveCount - a.positiveCount
    || a.negativeCount - b.negativeCount
    || Object.keys(a.when).length - Object.keys(b.when).length
    || JSON.stringify(a.when).localeCompare(JSON.stringify(b.when));
}

function scoreRule(
  when: Record<string, string>,
  positiveCount: number,
  negativeCount: number,
  p0: Rational,
): ScoredRule {
  const tp = positiveCount;
  const fp = negativeCount;
  const stats = scoreCounts(tp, fp, p0, Object.keys(when).length);
  return {
    when, positiveCount: tp, negativeCount: fp,
    precision: stats.precision, laplace: stats.laplace,
    bayesFactor: stats.bayesFactor, mdlGainBits: stats.mdlGainBits,
  };
}

function ruleId(when: Record<string, string>, then: string): string {
  return `dl_${createHash('sha1').update(JSON.stringify({ when, then })).digest('hex').slice(0, 12)}`;
}

/** Learn a deterministic exact binary decision list. */
export function learnBinaryDecisionList(
  examples: readonly LedgerExample[],
  opts: LearnDecisionListOptions = {},
): DecisionListResult {
  const clean = (examples || []).filter((e) => e && typeof e.label === 'string');
  const labels = [...new Set(clean.map((e) => e.label))].sort();
  if (clean.length === 0) {
    return {
      ok: false, reason: 'no labeled examples', rules: [], defaultLabel: '', positiveLabel: '', negativeLabel: '',
      totalExamples: 0, positives: 0, negatives: 0, explanation: 'no labeled examples',
    };
  }
  const positiveLabel = opts.positiveLabel ?? (labels.includes('failed') ? 'failed' : labels[labels.length - 1]!);
  const negativeLabel = opts.negativeLabel ?? (labels.find((l) => l !== positiveLabel) ?? 'other');
  const posAll = clean.filter((e) => e.label === positiveLabel);
  const negAll = clean.filter((e) => e.label !== positiveLabel);
  if (!posAll.length || !negAll.length) {
    return {
      ok: false, reason: 'decision-list learning needs both positive and negative examples', rules: [],
      defaultLabel: posAll.length ? positiveLabel : negativeLabel,
      positiveLabel, negativeLabel, totalExamples: clean.length, positives: posAll.length, negatives: negAll.length,
      explanation: `cannot learn a decision list with ${posAll.length} positive and ${negAll.length} negative example${negAll.length === 1 ? '' : 's'}`,
    };
  }
  const maxRules = Math.max(1, Math.min(64, Math.floor(opts.maxRules ?? 12)));
  const maxConditions = Math.max(0, Math.min(5, Math.floor(opts.maxConditions ?? 2)));
  const minSupport = Math.max(1, Math.floor(opts.minSupport ?? 2));
  const minPrecision = opts.minPrecision ?? rat(3n, 4n);
  const minBayesFactor = opts.minBayesFactor ?? rat(1n, 1n);
  const allowEmptyRule = opts.allowEmptyRule === true;
  const maxFeatures = Math.max(1, Math.min(32, Math.floor(opts.maxFeatures ?? DECISION_FEATURE_KEYS.length)));
  const exclude = new Set(opts.excludeFeatures || []);
  const p0 = rat(BigInt(posAll.length), BigInt(clean.length));
  const baseScore = scoreRule({}, posAll.length, negAll.length, p0);
  const posBits = new ExampleBits(posAll);
  const negBits = new ExampleBits(negAll);
  const allowedKeys = new Set<string>(DECISION_FEATURE_KEYS);

  let remainingPosMask = posBits.universe;
  let remainingNegMask = negBits.universe;
  const rules: DecisionListRule[] = [];
  for (let r = 0; r < maxRules && remainingPosMask !== 0n; r += 1) {
    let when: Record<string, string> = {};
    let currentPosMask = remainingPosMask;
    let current = baseScore;
    let chosen: ScoredRule | null = null;
    for (let depth = 0; depth < maxConditions; depth += 1) {
      const featureKeys = posBits.keysIn(currentPosMask, allowedKeys)
        .filter((k) => !hasOwn(when, k) && !exclude.has(k))
        .slice(0, maxFeatures);
      let best: ScoredRule | null = null;
      for (const key of featureKeys) {
        const values = posBits.valuesIn(key, currentPosMask);
        for (const value of values) {
          const nextWhen = { ...when, [key]: value };
          const tpMask = currentPosMask & posBits.maskFor({ [key]: value });
          if (!tpMask) continue;
          const fpMask = remainingNegMask & negBits.maskFor(nextWhen);
          const candidate = scoreRule(nextWhen, bitCount(tpMask), bitCount(fpMask), p0);
          if (!best || betterRule(candidate, best) < 0) best = candidate;
        }
      }
      if (!best) break;
      // Only extend while the conjunction strictly improves the exact Bayes factor.
      if (cmpR(best.bayesFactor, current.bayesFactor) <= 0) break;
      when = best.when;
      currentPosMask = remainingPosMask & posBits.maskFor(when);
      current = best;
      chosen = best;
      if (depth + 1 >= maxConditions) break;
    }
    if (!chosen) break;
    if (!allowEmptyRule && Object.keys(chosen.when).length === 0) break;
    if (chosen.positiveCount < minSupport) break;
    if (cmpR(chosen.precision, minPrecision) < 0) break;
    if (cmpR(chosen.bayesFactor, minBayesFactor) < 0) break;
    if (cmpR(chosen.bayesFactor, baseScore.bayesFactor) <= 0) break;
    if (cmpR(chosen.bayesFactor, rat(1n, 1n)) <= 0) break;
    const id = ruleId(chosen.when, positiveLabel);
    if (rules.some((x) => x.id === id)) break;
    const posMatchMask = remainingPosMask & posBits.maskFor(chosen.when);
    const negMatchMask = remainingNegMask & negBits.maskFor(chosen.when);
    const positives = examplesFromMask(posMatchMask, posAll);
    const negatives = examplesFromMask(negMatchMask, negAll);
    rules.push({
      id,
      when: { ...chosen.when },
      then: positiveLabel,
      matches: positives.length + negatives.length,
      positives: positives.length,
      negatives: negatives.length,
      precision: chosen.precision,
      laplace: chosen.laplace,
      bayesFactor: chosen.bayesFactor,
      mdlGainBits: chosen.mdlGainBits,
      evidence: positives.map((e) => e.id).sort(),
      counterexamples: negatives.map((e) => e.id).sort().slice(0, 20),
      reason: `${positives.length} positive vs ${negatives.length} negative example${negatives.length === 1 ? '' : 's'}; precision ${chosen.precision.num}/${chosen.precision.den}, BF ${chosen.bayesFactor.num}/${chosen.bayesFactor.den}`,
    });
    remainingPosMask &= ~posMatchMask;
    remainingNegMask &= ~negMatchMask;
  }
  const uncovered = clean.filter((e) => !rules.some((rule) => matchesWhen(rule.when, e.features)));
  const defaultPool = uncovered.length ? uncovered : clean;
  const defaultCounts = new Map<string, number>();
  for (const e of defaultPool) defaultCounts.set(e.label, (defaultCounts.get(e.label) ?? 0) + 1);
  const defaultRows = [...defaultCounts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  const defaultLabel = defaultRows[0]?.[0] ?? negativeLabel;
  return {
    ok: true,
    rules,
    defaultLabel,
    positiveLabel,
    negativeLabel,
    totalExamples: clean.length,
    positives: posAll.length,
    negatives: negAll.length,
    explanation: `${rules.length} rule${rules.length === 1 ? '' : 's'} learned over ${clean.length} example${clean.length === 1 ? '' : 's'} (${posAll.length} ${positiveLabel}, ${negAll.length} ${negativeLabel}); default=${defaultLabel}`,
  };
}

export function predictDecisionList(
  result: Pick<DecisionListResult, 'rules' | 'defaultLabel'>,
  features: Readonly<Record<string, string>>,
): string {
  for (const rule of result.rules || []) {
    if (matchesWhen(rule.when, features)) return rule.then;
  }
  return result.defaultLabel;
}

export interface StrategyRuleValue {
  id: string;
  when: Record<string, string>;
  action: string;
  priority: number;
  precision: string;
  bayesFactor: string;
  mdlGainBits: number;
  support: number;
  negatives: number;
  evidence: string[];
  reason: string;
}

export interface StrategyRuleResult {
  ok: boolean;
  reason?: string;
  rules: StrategyRuleValue[];
  examples: number;
  strategies: string[];
  explanation: string;
}

/**
 * Learn contextual strategy rules from `tool_verdict` rows that carry a
 * `strategy` tag. For each observed strategy, a rule predicts contexts where
 * that strategy succeeded and competing strategies/outcomes did not.
 */
export function learnStrategyRules(
  rows: readonly Record<string, any>[],
  opts: LearnDecisionListOptions & { minPrecision?: Rational } = {},
): StrategyRuleResult {
  const base = (rows || []).filter((r) => r && r.name === 'tool_verdict'
    && (r.tags?.verdict === 'ok' || r.tags?.verdict === 'failed')
    && r.tags?.strategy !== undefined && String(r.tags.strategy).trim() !== '');
  if (!base.length) {
    return { ok: false, reason: 'no tool_verdict rows carry a strategy tag', rules: [], examples: 0, strategies: [], explanation: 'no strategy-tagged outcomes to learn from' };
  }
  const strategies = [...new Set(base.map((r) => token(r.tags.strategy)).filter(Boolean))].sort();
  const exclude = [...new Set([...(opts.excludeFeatures || []), 'strategy'])];
  const allRules: StrategyRuleValue[] = [];
  const minSupport = Math.max(1, Math.floor(opts.minSupport ?? 2));
  const minPrecision = opts.minPrecision ?? rat(3n, 4n);
  const minBF = opts.minBayesFactor ?? rat(1n, 1n);
  const maxConditions = Math.max(0, Math.min(5, Math.floor(opts.maxConditions ?? 2)));
  const maxPerStrategy = Math.max(1, Math.min(16, Math.floor(opts.maxRules ?? 4)));
  const maxFeatures = Math.max(1, Math.min(32, Math.floor(opts.maxFeatures ?? DECISION_FEATURE_KEYS.length)));
  const allowEmptyRule = opts.allowEmptyRule === true;
  const parsed = base.map((row) => {
    const tags = row.tags || {};
    return {
      id: typeof row.hash === 'string' && row.hash ? row.hash : `seq:${String(row.seq ?? 0)}`,
      strategy: token(tags.strategy),
      features: featuresFromTags(tags, exclude),
      ok: tags.verdict === 'ok',
    };
  });
  const allowedStrategyKeys = new Set<string>(DECISION_FEATURE_KEYS);
  for (const strategy of strategies) {
    const own = parsed.filter((e) => e.strategy === strategy);
    const ownPos = own.filter((e) => e.ok);
    if (!ownPos.length) continue;
    // Strategy's own smoothed base rate is the null: context must beat the
    // strategy's ordinary behaviour. Competitor successes are counterexamples
    // (A must beat B in the same context), competitor failures support A.
    const p0 = rat(BigInt(ownPos.length + 1), BigInt(own.length + 2));
    const allNeg = parsed.filter((e) => (e.strategy === strategy && !e.ok) || (e.strategy !== strategy && e.ok));
    const posBits = new ExampleBits(ownPos as unknown as LedgerExample[]);
    const negBits = new ExampleBits(allNeg as unknown as LedgerExample[]);
    let remainingPosMask = posBits.universe;
    let remainingNegMask = negBits.universe;
    if (bitCount(remainingPosMask) < minSupport) continue;
    for (let r = 0; r < maxPerStrategy && remainingPosMask !== 0n; r += 1) {
      let when: Record<string, string> = {};
      let currentPosMask = remainingPosMask;
      const initial = strategyRuleScore({}, bitCount(remainingPosMask), bitCount(remainingNegMask), p0);
      const initialPos = bitCount(remainingPosMask);
      const initialNeg = bitCount(remainingNegMask);
      let current: StrategyScoredRule = {
        when: {}, positives: initialPos, negatives: initialNeg,
        precision: initial.precision, laplace: rat(BigInt(initialPos + 1), BigInt(initialPos + initialNeg + 2)),
        bayesFactor: allowEmptyRule ? initial.bayesFactor : rat(0n, 1n), mdlGainBits: initial.mdlGainBits,
      };
      let chosen: StrategyScoredRule | null = null;
      for (let depth = 0; depth < maxConditions; depth += 1) {
        const featureKeys = posBits.keysIn(currentPosMask, allowedStrategyKeys)
          .filter((k) => !hasOwn(when, k) && !exclude.includes(k))
          .slice(0, maxFeatures);
        let best: StrategyScoredRule | null = null;
        for (const key of featureKeys) {
          const values = posBits.valuesIn(key, currentPosMask);
          for (const value of values) {
            const nextWhen = { ...when, [key]: value };
            const posMask = currentPosMask & posBits.maskFor({ [key]: value });
            if (!posMask) continue;
            const negMask = remainingNegMask & negBits.maskFor(nextWhen);
            const posCount = bitCount(posMask);
            const negCount = bitCount(negMask);
            const sc = strategyRuleScore(nextWhen, posCount, negCount, p0);
            const candidate: StrategyScoredRule = {
              when: nextWhen, positives: posCount, negatives: negCount,
              precision: sc.precision, laplace: rat(BigInt(posCount + 1), BigInt(posCount + negCount + 2)),
              bayesFactor: sc.bayesFactor, mdlGainBits: sc.mdlGainBits,
            };
            if (!best || betterStrategyRule(candidate, best) < 0) best = candidate;
          }
        }
        if (!best) break;
        if (cmpR(best.bayesFactor, current.bayesFactor) <= 0) break;
        when = best.when;
        currentPosMask = remainingPosMask & posBits.maskFor(when);
        current = best;
        chosen = best;
        if (depth + 1 >= maxConditions) break;
      }
      if (!chosen) break;
      if (!allowEmptyRule && Object.keys(chosen.when).length === 0) break;
      if (chosen.positives < minSupport) break;
      if (cmpR(chosen.precision, minPrecision) < 0) break;
      if (cmpR(chosen.bayesFactor, minBF) < 0) break;
      if (cmpR(chosen.bayesFactor, rat(1n, 1n)) <= 0) break;
      const id = `sr_${createHash('sha1').update(JSON.stringify({ when: chosen.when, action: strategy })).digest('hex').slice(0, 12)}`;
      if (allRules.some((rule) => rule.id === id)) break;
      const posMatchMask = remainingPosMask & posBits.maskFor(chosen.when);
      const negMatchMask = remainingNegMask & negBits.maskFor(chosen.when);
      const evidence = examplesFromMask(posMatchMask, ownPos).map((e) => e.id).sort();
      allRules.push({
        id,
        when: { ...chosen.when },
        action: strategy,
        priority: 120,
        precision: `${chosen.precision.num}/${chosen.precision.den}`,
        bayesFactor: `${chosen.bayesFactor.num}/${chosen.bayesFactor.den}`,
        mdlGainBits: chosen.mdlGainBits,
        support: bitCount(posMatchMask),
        negatives: bitCount(negMatchMask),
        evidence,
        reason: `when ${JSON.stringify(chosen.when)} prefer ${strategy}: ${bitCount(posMatchMask)} success(es), ${bitCount(negMatchMask)} counterexample${bitCount(negMatchMask) === 1 ? '' : 's'}, precision ${chosen.precision.num}/${chosen.precision.den}, BF ${chosen.bayesFactor.num}/${chosen.bayesFactor.den}`,
      });
      remainingPosMask &= ~posMatchMask;
      remainingNegMask &= ~negMatchMask;
    }
  }
  allRules.sort((a, b) => {
    const pa = parseFrac(a.precision);
    const pb = parseFrac(b.precision);
    const ba = parseFrac(a.bayesFactor);
    const bb = parseFrac(b.bayesFactor);
    return cmpR(bb, ba) || cmpR(pb, pa) || b.support - a.support || a.id.localeCompare(b.id);
  });
  const capped = allRules.slice(0, Math.max(1, Math.min(32, Math.floor(opts.maxRules ?? 8) * 2)));
  return {
    ok: true,
    rules: capped,
    examples: base.length,
    strategies,
    explanation: `${capped.length} strategy rule${capped.length === 1 ? '' : 's'} learned from ${base.length} strategy-tagged outcome${base.length === 1 ? '' : 's'} across ${strategies.length} strategy(ies)`,
  };
}

interface StrategyScoredRule {
  when: Record<string, string>;
  positives: number;
  negatives: number;
  precision: Rational;
  laplace: Rational;
  bayesFactor: Rational;
  mdlGainBits: number;
}

function betterStrategyRule(a: StrategyScoredRule, b: StrategyScoredRule): number {
  return cmpR(b.bayesFactor, a.bayesFactor)
    || cmpR(b.precision, a.precision)
    || b.positives - a.positives
    || a.negatives - b.negatives
    || Object.keys(a.when).length - Object.keys(b.when).length
    || JSON.stringify(a.when).localeCompare(JSON.stringify(b.when));
}

function strategyRuleScore(
  when: Record<string, string>,
  positives: number,
  negatives: number,
  p0: Rational,
): { precision: Rational; bayesFactor: Rational; mdlGainBits: number } {
  const stats = scoreCounts(positives, negatives, p0, Object.keys(when).length);
  return {
    precision: stats.precision,
    bayesFactor: stats.bayesFactor,
    mdlGainBits: stats.mdlGainBits,
  };
}

function parseFrac(value: unknown): Rational {
  const m = /^(-?\d+)\/(\d+)$/.exec(String(value ?? '').trim());
  if (!m) return rat(0n, 1n);
  const den = BigInt(m[2]);
  return den > 0n ? rat(BigInt(m[1]), den) : rat(0n, 1n);
}

/** Active strategy rules; fail closed on a corrupt learning store. */
export function strategyRules(root: string, opts: Opts = {}, now = Date.now()): Array<{ entry: LearningEntry; value: StrategyRuleValue }> {
  return activeLearning(root, 'strategy-rule', opts, now)
    .map((entry) => ({ entry, value: entry.value as StrategyRuleValue }))
    .filter((r) => r.value && typeof r.value.when === 'object' && typeof r.value.action === 'string')
    .sort((a, b) => {
      const pri = Number(b.value.priority ?? 100) - Number(a.value.priority ?? 100);
      if (pri !== 0) return pri;
      const bf = cmpR(parseFrac(b.value.bayesFactor), parseFrac(a.value.bayesFactor));
      if (bf !== 0) return bf;
      const pr = cmpR(parseFrac(b.value.precision), parseFrac(a.value.precision));
      if (pr !== 0) return pr;
      return String(a.entry.id).localeCompare(String(b.entry.id));
    });
}

export interface StrategyRuleEvaluation {
  matched: Array<{ id: string; action: string; when: Record<string, string>; precision: string; bayesFactor: string; mdlGainBits: number }>;
  preferred?: { action: string; id: string; when: Record<string, string>; precision: string; bayesFactor: string; mdlGainBits: number };
  error?: string;
}

/** Evaluate matching contextual strategy rules for a runtime context. */
export function evaluateStrategyRules(
  root: string | null | undefined,
  context: Record<string, unknown>,
  opts: Opts = {},
  now = Date.now(),
): StrategyRuleEvaluation {
  if (!root) return { matched: [] };
  let rules: Array<{ entry: LearningEntry; value: StrategyRuleValue }>;
  try { rules = strategyRules(root, opts, now); } catch (err) {
    return { matched: [], error: (err as Error).message };
  }
  const features = featuresFromTags(context as Record<string, unknown>);
  const matched = rules
    .filter(({ value }) => matchesWhen(value.when, features))
    .map(({ entry, value }) => ({
      id: String(entry.id), action: value.action, when: value.when,
      precision: value.precision, bayesFactor: value.bayesFactor, mdlGainBits: value.mdlGainBits,
    }));
  return { matched, ...(matched.length ? { preferred: matched[0] } : {}) };
}

export function recordStrategyRule(
  root: string,
  input: Omit<StrategyRuleValue, 'id'> & { id?: string },
  opts: Opts = {},
): LearningEntry {
  const when: Record<string, string> = {};
  for (const [k, v] of Object.entries(input.when || {})) {
    if (!(DECISION_FEATURE_KEYS as readonly string[]).includes(k)) throw new Error(`unsupported strategy rule feature: ${k}`);
    const value = token(v);
    if (!value) throw new Error(`empty strategy rule value for ${k}`);
    setOwn(when, k, value);
  }
  const action = token(input.action);
  if (!action) throw new Error('a strategy rule needs an action');
  const id = input.id || `sr_${createHash('sha1').update(JSON.stringify({ when, action })).digest('hex').slice(0, 12)}`;
  const value: StrategyRuleValue = {
    id, when, action,
    priority: Number.isFinite(Number(input.priority)) ? Number(input.priority) : 120,
    precision: String(input.precision ?? '0/1'),
    bayesFactor: String(input.bayesFactor ?? '0/1'),
    mdlGainBits: Number(input.mdlGainBits) || 0,
    support: Math.max(0, Math.floor(Number(input.support) || 0)),
    negatives: Math.max(0, Math.floor(Number(input.negatives) || 0)),
    evidence: [...new Set((input.evidence || []).map(String))],
    reason: input.reason || `strategy rule for ${action} when ${JSON.stringify(when)}`,
  };
  const row = appendLearning(root, {
    collection: 'strategy-rule', id, value, evidence: value.evidence, reason: value.reason,
  }, opts);
  return { ...row, status: 'active' };
}
