// Exact discrete probabilistic inference over factor graphs.
//
// All probabilities are exact bigint rationals. Variable elimination is
// deterministic (min-fill order with lexicographic tie-break); same model,
// evidence and query produce the same distribution, elimination order and
// explanation. No floats are used in decisions; decimals are display only.

import { rat, addR, mulR, divR, cmpR, formatRational, type Rational } from './posterior.js';
import { entropyBounds, type RationalBounds } from './certified-math.js';
import { AddManager, AddBudgetError, type AddFactor } from './add.js';
import { hasOwn, setOwn } from './records.js';

export interface VariableSpec {
  name: string;
  values: readonly string[];
}

/** Key for an assignment tuple in scope order: values joined by U+001F. */
export const ASSIGN_SEP = '\u001f';

export type ProbInput = Rational | string | number;

export interface Factor {
  id?: string;
  scope: readonly string[];
  /** assignment key (scope values joined by ASSIGN_SEP) -> probability. */
  table: Record<string, ProbInput>;
}

export interface BayesModel {
  name?: string;
  variables: readonly VariableSpec[];
  factors: readonly Factor[];
  /** Optional exogenous/latent variables (for example compiled SCM noise roots). */
  exogenous?: readonly string[];
}

const DECIMAL_RE = /^(\d+)(?:\.(\d+))?(?:[eE]([+-]?\d+))?$/;
const MAX_EXP_DIGITS = 4096;

/** Exact non-negative decimal literal (scientific notation included) -> rational. */
export function parseDecimalString(text: string): Rational | null {
  const m = DECIMAL_RE.exec(String(text ?? '').trim());
  if (!m) return null;
  const whole = m[1]!;
  const frac = m[2] ?? '';
  const expText = m[3];
  const exp = expText ? Number(expText) : 0;
  if (!Number.isSafeInteger(exp) || Math.abs(exp) > MAX_EXP_DIGITS) return null;
  const fracDigits = BigInt(frac || '0');
  const scale = 10n ** BigInt(frac.length);
  let num = BigInt(whole) * scale + fracDigits;
  let den = scale;
  if (exp > 0) num *= 10n ** BigInt(exp);
  else if (exp < 0) den *= 10n ** BigInt(-exp);
  return rat(num, den);
}

const PROB_VALUE_CACHE = new WeakMap<object, Rational>();
const PROB_STRING_CACHE = new Map<string, Rational>();
const PROB_STRING_CACHE_LIMIT = 4096;

export function parseProb(value: ProbInput): Rational | null {
  if (value && typeof value === 'object' && typeof (value as Rational).num === 'bigint') {
    const cached = PROB_VALUE_CACHE.get(value as object);
    if (cached) return cached;
    const r = value as Rational;
    if (r.den <= 0n || r.num < 0n) return null;
    const out = rat(r.num, r.den);
    PROB_VALUE_CACHE.set(value as object, out);
    return out;
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value) || value < 0) return null;
    return parseDecimalString(String(value));
  }
  if (typeof value === 'string') {
    const text = value.trim();
    const cached = PROB_STRING_CACHE.get(text);
    if (cached) return cached;
    const m = /^(\d+)\s*\/\s*(\d+)$/.exec(text);
    let out: Rational | null = null;
    if (m) {
      const num = BigInt(m[1]);
      const den = BigInt(m[2]);
      if (den > 0n) out = rat(num, den);
    } else {
      out = parseDecimalString(text);
    }
    if (out) {
      if (PROB_STRING_CACHE.size >= PROB_STRING_CACHE_LIMIT) {
        const oldest = PROB_STRING_CACHE.keys().next().value;
        if (oldest !== undefined) PROB_STRING_CACHE.delete(oldest);
      }
      PROB_STRING_CACHE.set(text, out);
    }
    return out;
  }
  return null;
}

function keyOf(values: readonly string[]): string {
  return values.join(ASSIGN_SEP);
}

function variableMap(vars: readonly VariableSpec[]): Map<string, readonly string[]> {
  const out = new Map<string, readonly string[]>();
  for (const v of vars) out.set(v.name, v.values);
  return out;
}

export interface ValidationResult {
  ok: boolean;
  reason?: string;
}

/** Validate scopes, value domains, table completeness and non-negativity. */
export function validateModel(model: BayesModel): ValidationResult {
  if (!model || !Array.isArray(model.variables) || !Array.isArray(model.factors)) {
    return { ok: false, reason: 'model must have variables and factors arrays' };
  }
  const domains = variableMap(model.variables);
  if (domains.size !== model.variables.length) return { ok: false, reason: 'duplicate variable names' };
  for (const v of model.variables) {
    if (!v || typeof v.name !== 'string' || !v.name) return { ok: false, reason: 'variable name must be non-empty' };
    if (!Array.isArray(v.values) || !v.values.length) return { ok: false, reason: `variable ${v.name} has no values` };
    if (new Set(v.values).size !== v.values.length) return { ok: false, reason: `variable ${v.name} has duplicate values` };
    if (v.values.some((val: unknown) => String(val).includes(ASSIGN_SEP))) return { ok: false, reason: `variable ${v.name} value contains the assignment separator` };
  }
  for (let fi = 0; fi < model.factors.length; fi += 1) {
    const f = model.factors[fi]!;
    if (!f || !Array.isArray(f.scope) || new Set(f.scope).size !== f.scope.length) {
      return { ok: false, reason: `factor ${f?.id ?? fi} has an invalid scope` };
    }
    for (const s of f.scope) {
      if (!domains.has(s)) return { ok: false, reason: `factor ${f.id ?? fi} references unknown variable ${s}` };
    }
    if (!f.table || typeof f.table !== 'object') return { ok: false, reason: `factor ${f.id ?? fi} has no table` };
    let expected = 1;
    for (const s of f.scope) expected *= domains.get(s)!.length;
    if (expected > 4096) return { ok: false, reason: `factor ${f.id ?? fi} scope too large (${expected} entries)` };
    const rows = Object.entries(f.table);
    if (rows.length !== expected) return { ok: false, reason: `factor ${f.id ?? fi} must cover exactly ${expected} assignments` };
    for (const [k, v] of rows) {
      const parts = k ? k.split(ASSIGN_SEP) : [];
      if (parts.length !== f.scope.length) return { ok: false, reason: `factor ${f.id ?? fi} key arity mismatch` };
      for (let i = 0; i < f.scope.length; i += 1) {
        if (!domains.get(f.scope[i]!)!.includes(parts[i]!)) {
          return { ok: false, reason: `factor ${f.id ?? fi} key has unknown value ${parts[i]}` };
        }
      }
      if (!parseProb(v as ProbInput)) return { ok: false, reason: `factor ${f.id ?? fi} has invalid probability at ${k || '(scalar)'}` };
    }
  }
  return { ok: true };
}

interface FactorSpace {
  domains: Map<string, readonly string[]>;
  valueIndex: Map<string, Map<string, number>>;
}

/** Dense mixed-radix factor table over its complete scope domains. */
interface InternalFactor {
  scope: string[];
  radices: number[];
  /** stride[i] = product of radices after i (row-major, last variable fastest). */
  strides: number[];
  table: Rational[];
  space: FactorSpace;
}

function buildSpace(domains: Map<string, readonly string[]>): FactorSpace {
  const valueIndex = new Map<string, Map<string, number>>();
  for (const [name, values] of domains) {
    const index = new Map<string, number>();
    values.forEach((value, i) => index.set(value, i));
    valueIndex.set(name, index);
  }
  return { domains, valueIndex };
}

function layoutFor(scope: readonly string[], space: FactorSpace): { radices: number[]; strides: number[]; size: number } {
  const radices = scope.map((s) => space.domains.get(s)!.length);
  const strides = new Array<number>(scope.length);
  let size = 1;
  for (let i = scope.length - 1; i >= 0; i -= 1) {
    strides[i] = size;
    size *= radices[i]!;
  }
  return { radices, strides, size };
}

const ZERO_PROB = rat(0n, 1n);
const ONE_PROB = rat(1n, 1n);

function scalarFactor(space: FactorSpace, value: Rational = ONE_PROB): InternalFactor {
  return { scope: [], radices: [], strides: [], table: [value], space };
}

function toInternal(f: Factor, space: FactorSpace): InternalFactor {
  const scope = [...f.scope];
  const { radices, strides, size } = layoutFor(scope, space);
  const table = new Array<Rational>(size).fill(ZERO_PROB);
  for (const [k, v] of Object.entries(f.table)) {
    let idx = 0;
    if (scope.length) {
      const parts = k ? k.split(ASSIGN_SEP) : [];
      for (let i = 0; i < scope.length; i += 1) {
        const vi = space.valueIndex.get(scope[i]!)!.get(parts[i] ?? '')!;
        idx += vi * strides[i]!;
      }
    }
    table[idx] = parseProb(v)!;
  }
  return { scope, radices, strides, table, space };
}

type CompiledModelResult =
  | { ok: true; domains: Map<string, readonly string[]>; space: FactorSpace; factors: InternalFactor[] }
  | { ok: false; reason: string };

const compiledModelCache = new WeakMap<BayesModel, CompiledModelResult>();

/** Validate and compile a model once per object identity (models are immutable). */
function compileModel(model: BayesModel): CompiledModelResult {
  if (model && typeof model === 'object') {
    const cached = compiledModelCache.get(model);
    if (cached) return cached;
  }
  const valid = validateModel(model);
  if (!valid.ok) {
    const result: CompiledModelResult = { ok: false, reason: valid.reason || 'invalid model' };
    if (model && typeof model === 'object') compiledModelCache.set(model, result);
    return result;
  }
  const domains = variableMap(model.variables);
  const space = buildSpace(domains);
  const result: CompiledModelResult = {
    ok: true,
    domains,
    space,
    factors: model.factors.map((f) => toInternal(f, space)),
  };
  compiledModelCache.set(model, result);
  return result;
}

function valueIndexAt(f: InternalFactor, position: number, idx: number): number {
  return Math.floor(idx / f.strides[position]!) % f.radices[position]!;
}

function assignmentOf(f: InternalFactor, idx: number): Record<string, string> {
  const out: Record<string, string> = {};
  for (let i = 0; i < f.scope.length; i += 1) {
    const values = f.space.domains.get(f.scope[i]!)!;
    setOwn(out, f.scope[i]!, values[valueIndexAt(f, i, idx)]!);
  }
  return out;
}

function assignmentKeyAt(f: InternalFactor, idx: number): string {
  const parts: string[] = new Array(f.scope.length);
  for (let i = 0; i < f.scope.length; i += 1) {
    const values = f.space.domains.get(f.scope[i]!)!;
    parts[i] = values[valueIndexAt(f, i, idx)]!;
  }
  return keyOf(parts);
}

function fromInternal(f: InternalFactor): Record<string, string> {
  const rows: Array<{ key: string; v: Rational }> = new Array(f.table.length);
  for (let idx = 0; idx < f.table.length; idx += 1) {
    rows[idx] = { key: assignmentKeyAt(f, idx), v: f.table[idx]! };
  }
  rows.sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
  const out: Record<string, string> = {};
  for (const { key, v } of rows) setOwn(out, key, `${v.num}/${v.den}`);
  return out;
}

function restrict(f: InternalFactor, evidence: Readonly<Record<string, string>>): InternalFactor {
  const keptPositions: number[] = [];
  const kept: string[] = [];
  let fixedOffset = 0;
  for (let i = 0; i < f.scope.length; i += 1) {
    const s = f.scope[i]!;
    if (hasOwn(evidence, s)) {
      const vi = f.space.valueIndex.get(s)?.get(evidence[s]!);
      if (vi === undefined) throw new Error(`evidence value ${evidence[s]} is not in domain of ${s}`);
      fixedOffset += vi * f.strides[i]!;
    } else {
      keptPositions.push(i);
      kept.push(s);
    }
  }
  if (kept.length === f.scope.length) return f;
  const layout = layoutFor(kept, f.space);
  const table = new Array<Rational>(layout.size);
  for (let outIdx = 0; outIdx < layout.size; outIdx += 1) {
    let full = fixedOffset;
    let rem = outIdx;
    for (let j = 0; j < keptPositions.length; j += 1) {
      const stride = layout.strides[j]!;
      const q = Math.floor(rem / stride);
      rem -= q * stride;
      full += q * f.strides[keptPositions[j]!]!;
    }
    table[outIdx] = f.table[full]!;
  }
  return { scope: kept, radices: layout.radices, strides: layout.strides, table, space: f.space };
}

function multiply(a: InternalFactor, b: InternalFactor): InternalFactor {
  if (a.scope.length === 0) {
    const scalar = a.table[0]!;
    if (scalar.num === 1n && scalar.den === 1n) return b;
    if (b.scope.length === 0) return scalarFactor(a.space, mulR(scalar, b.table[0]!));
    return {
      scope: b.scope, radices: b.radices, strides: b.strides,
      table: b.table.map((v) => mulR(scalar, v)), space: b.space,
    };
  }
  if (b.scope.length === 0) {
    const scalar = b.table[0]!;
    if (scalar.num === 1n && scalar.den === 1n) return a;
    return {
      scope: a.scope, radices: a.radices, strides: a.strides,
      table: a.table.map((v) => mulR(scalar, v)), space: a.space,
    };
  }
  const scope = [...a.scope];
  for (const s of b.scope) if (!scope.includes(s)) scope.push(s);
  const layout = layoutFor(scope, a.space);
  const aContrib = scope.map((s) => {
    const pos = a.scope.indexOf(s);
    return pos < 0 ? 0 : a.strides[pos]!;
  });
  const bContrib = scope.map((s) => {
    const pos = b.scope.indexOf(s);
    return pos < 0 ? 0 : b.strides[pos]!;
  });
  const table = new Array<Rational>(layout.size);
  const radices = layout.radices;
  const counters = new Array<number>(scope.length).fill(0);
  let ia = 0;
  let ib = 0;
  for (let outIdx = 0; outIdx < layout.size; outIdx += 1) {
    table[outIdx] = mulR(a.table[ia]!, b.table[ib]!);
    for (let j = scope.length - 1; j >= 0; j -= 1) {
      counters[j] = counters[j]! + 1;
      ia += aContrib[j]!;
      ib += bContrib[j]!;
      if (counters[j]! < radices[j]!) break;
      ia -= counters[j]! * aContrib[j]!;
      ib -= counters[j]! * bContrib[j]!;
      counters[j] = 0;
    }
  }
  return { scope, radices: layout.radices, strides: layout.strides, table, space: a.space };
}

function sumOut(f: InternalFactor, variable: string): InternalFactor {
  if (!f.scope.includes(variable)) return f;
  const idx = f.scope.indexOf(variable);
  const scope = f.scope.filter((_, i) => i !== idx);
  const layout = layoutFor(scope, f.space);
  const stride = f.strides[idx]!;
  const radix = f.radices[idx]!;
  const block = stride * radix;
  const table = new Array<Rational>(layout.size).fill(ZERO_PROB);
  const groups = Math.floor(f.table.length / block);
  for (let high = 0; high < groups; high += 1) {
    const blockBase = high * block;
    const outBase = high * stride;
    for (let low = 0; low < stride; low += 1) {
      let value = f.table[blockBase + low]!;
      for (let r = 1; r < radix; r += 1) value = addR(value, f.table[blockBase + r * stride + low]!);
      table[outBase + low] = value;
    }
  }
  return { scope, radices: layout.radices, strides: layout.strides, table, space: f.space };
}

export interface EliminationPlan {
  order: string[];
  /** Largest clique formed during elimination (induced width + 1). */
  width: number;
  /** Entries in the largest intermediate factor — the exact cost model. */
  maxBucket: bigint;
  maxBucketVar: string | null;
}

/** Per-intermediate-factor entry budget for bounded exact inference. */
export const ELIMINATION_BUDGET = 1n << 16n;

export interface InferenceOptions {
  /** Optional per-call intermediate-factor entry budget (positive bigint). */
  budget?: bigint;
  /** Alias for budget. */
  eliminationBudget?: bigint;
  /** Optional ADD node budget, separate from the entry budget. */
  nodeBudget?: bigint;
  /** Use exact ADD-compressed factors (H2). */
  add?: boolean;
  /** Explicit representation choice; `add` is equivalent to add: true. */
  compression?: 'dense' | 'add';
}

function useAddCompression(opts?: InferenceOptions): boolean {
  return opts?.add === true || opts?.compression === 'add';
}

function buildAddFactor(
  manager: AddManager,
  factor: Factor,
  domains: ReadonlyMap<string, readonly string[]>,
  evidence: Record<string, string>,
): AddFactor {
  const sortedVars = [...factor.scope].sort((a, b) => manager.level(a) - manager.level(b));
  const build = (index: number, assignment: Record<string, string>): number => {
    if (index === sortedVars.length) {
      const key = factor.scope.map((v) => assignment[v] ?? '').join(ASSIGN_SEP);
      const prob = parseProb((hasOwn(factor.table, key) ? factor.table[key] : undefined) as ProbInput);
      if (!prob) throw new Error(`ADD: invalid probability at ${key || '(scalar)'}`);
      return manager.terminal(prob);
    }
    const variable = sortedVars[index]!;
    const children = domains.get(variable)!.map((value) =>
      build(index + 1, { ...assignment, [variable]: value }));
    return manager.decision(variable, children);
  };
  let root = build(0, {});
  for (const [name, value] of Object.entries(evidence)) {
    if (factor.scope.includes(name)) root = manager.restrict(root, name, value);
  }
  const scope = factor.scope.filter((name) => !hasOwn(evidence, name));
  return { scope, root };
}

function multiplyAddFactors(manager: AddManager, a: AddFactor, b: AddFactor): AddFactor {
  return {
    scope: [...new Set([...a.scope, ...b.scope])],
    root: manager.apply('mul', a.root, b.root),
  };
}

function inferAdd(
  model: BayesModel,
  query: string,
  evidence: Record<string, string>,
  domains: ReadonlyMap<string, readonly string[]>,
  qValues: readonly string[],
  plan: EliminationPlan,
  budget: bigint,
  nodeBudget: bigint = budget,
): InferenceResult {
  const planMeta = { width: plan.width, maxBucket: plan.maxBucket.toString() };
  const order = plan.order;
  const steps: string[] = [
    `compression: exact ADD (${model.factors.length} factor${model.factors.length === 1 ? '' : 's'})`,
    `evidence: ${Object.keys(evidence).sort().map((k) => `${k}=${evidence[k]}`).join(', ') || '(none)'}`,
  ];
  try {
    const manager = new AddManager(model.variables.map((v) => v.name), domains, { maxNodes: nodeBudget });
    let factors = model.factors.map((f) => buildAddFactor(manager, f, domains, evidence));
    for (const v of order) {
      if (v === query) continue;
      const incident = factors.filter((f) => f.scope.includes(v));
      if (!incident.length) continue;
      let combined: AddFactor = { scope: [], root: manager.terminal(rat(1n, 1n)) };
      for (const f of incident) combined = multiplyAddFactors(manager, combined, f);
      const summed: AddFactor = {
        scope: combined.scope.filter((name) => name !== v),
        root: manager.sumOut(combined.root, v),
      };
      steps.push(`eliminate ${v}: multiply ${incident.length} ADD factor${incident.length === 1 ? '' : 's'}, sum out`);
      factors = factors.filter((f) => !f.scope.includes(v));
      factors.push(summed);
    }
    let marginal: AddFactor = { scope: [], root: manager.terminal(rat(1n, 1n)) };
    for (const f of factors) marginal = multiplyAddFactors(manager, marginal, f);
    const raw = new Map<string, Rational>();
    let partition = rat(0n, 1n);
    for (const qv of qValues) {
      const value = manager.evaluate(marginal.root, { [query]: qv }) ?? rat(0n, 1n);
      raw.set(qv, value);
      partition = addR(partition, value);
    }
    if (partition.num <= 0n) {
      return { ok: false, reason: 'evidence has zero probability (partition=0)', order, evidence, explanation: steps };
    }
    const uniformPrior = !marginal.scope.includes(query);
    const distribution: Record<string, { p: Rational; probability: number }> = {};
    const probs: Rational[] = [];
    for (const qv of qValues) {
      const p = divR(raw.get(qv)!, partition);
      probs.push(p);
      setOwn(distribution, qv, { p, probability: Number(formatRational(p, 6)) });
    }
    const ent = entropyBounds(probs);
    const entMid = mulR(addR(ent.lo, ent.hi), rat(1n, 2n));
    const stats = manager.stats();
    return {
      ok: true,
      query,
      queryValues: qValues,
      distribution,
      partition,
      entropyBits: Number(formatRational(entMid, 6)),
      entropyBounds: ent,
      ...planMeta,
      order,
      evidence,
      explanation: [
        ...steps,
        ...(uniformPrior ? [`query ${query} appears in no factor; returned its uniform prior (1/${qValues.length})`] : []),
        `partition Z=${partition.num}/${partition.den}`,
        `ADD nodes=${stats.nodes} (${stats.decisions} decision, ${stats.terminals} terminal), induced width ${plan.width}, max bucket ${plan.maxBucket}${plan.maxBucketVar ? ` at ${plan.maxBucketVar}` : ''}`,
      ],
      compression: 'add',
    };
  } catch (err) {
    if (err instanceof AddBudgetError) {
      const estimateBytes = nodeBudget * 64n;
      return {
        ok: false,
        reason: `bounded exact ADD inference refused: node budget ${nodeBudget} exceeded (estimated at least ${estimateBytes} bytes at ~64 bytes/node)`,
        order,
        evidence,
        ...planMeta,
        explanation: [
          `evidence: ${Object.keys(evidence).sort().map((k) => `${k}=${evidence[k]}`).join(', ') || '(none)'}`,
          `order: ${order.join(', ')}`,
          'refusing rather than truncating or sampling',
        ],
      };
    }
    return { ok: false, reason: (err as Error).message, order, evidence, ...planMeta };
  }
}

function inferenceBudget(opts?: InferenceOptions): bigint {
  const raw = opts?.budget ?? opts?.eliminationBudget;
  return typeof raw === 'bigint' && raw > 0n ? raw : ELIMINATION_BUDGET;
}

/** Min-fill over the induced graph with deterministic tie-break. */
export function eliminationPlan(
  model: BayesModel,
  evidence: Record<string, string> = {},
  opts: { keep?: ReadonlySet<string> } = {},
): EliminationPlan {
  const domains = variableMap(model.variables);
  const factorVars = new Set<string>();
  for (const f of model.factors) for (const s of f.scope) if (!hasOwn(evidence, s)) factorVars.add(s);
  const keep = new Set<string>();
  for (const k of opts.keep ?? []) if (!hasOwn(evidence, k) && factorVars.has(k)) keep.add(k);
  const active = new Set<string>(factorVars);
  const eliminable = new Set<string>([...active].filter((name) => !keep.has(name)));
  const adj = new Map<string, Set<string>>();
  for (const s of active) adj.set(s, new Set());
  for (const f of model.factors) {
    const scope = f.scope.filter((s) => active.has(s));
    for (let i = 0; i < scope.length; i += 1) {
      for (let j = i + 1; j < scope.length; j += 1) {
        adj.get(scope[i]!)!.add(scope[j]!);
        adj.get(scope[j]!)!.add(scope[i]!);
      }
    }
  }
  const order: string[] = [];
  let width = 0;
  let maxBucket = 1n;
  let maxBucketVar: string | null = null;
  while (eliminable.size) {
    let best: { name: string; fill: number; degree: number } | null = null;
    for (const name of eliminable) {
      const neigh = [...adj.get(name)!].filter((s) => active.has(s)).sort();
      let fill = 0;
      for (let i = 0; i < neigh.length; i += 1) {
        for (let j = i + 1; j < neigh.length; j += 1) {
          if (!adj.get(neigh[i]!)!.has(neigh[j]!)) fill += 1;
        }
      }
      if (!best || fill < best.fill
        || (fill === best.fill && neigh.length < best.degree)
        || (fill === best.fill && neigh.length === best.degree && name < best.name)) {
        best = { name, fill, degree: neigh.length };
      }
    }
    const name = best!.name;
    const neigh = [...adj.get(name)!].filter((s) => active.has(s)).sort();
    const bucket = neigh.reduce(
      (p, s) => p * BigInt(domains.get(s)!.length),
      BigInt(domains.get(name)!.length),
    );
    if (bucket > maxBucket) { maxBucket = bucket; maxBucketVar = name; }
    width = Math.max(width, neigh.length + 1);
    for (let i = 0; i < neigh.length; i += 1) {
      for (let j = i + 1; j < neigh.length; j += 1) {
        adj.get(neigh[i]!)!.add(neigh[j]!);
        adj.get(neigh[j]!)!.add(neigh[i]!);
      }
    }
    active.delete(name);
    eliminable.delete(name);
    order.push(name);
  }
  return { order, width, maxBucket, maxBucketVar };
}

export interface InferenceResult {
  ok: boolean;
  reason?: string;
  query?: string;
  queryValues?: readonly string[];
  /** Normalised exact posterior P(query | evidence) as rationals + decimals. */
  distribution?: Record<string, { p: Rational; probability: number }>;
  partition?: Rational;
  /** Display-only midpoint of the certified entropy bracket, in bits. */
  entropyBits?: number;
  /** Certified exact rational bracket for Shannon entropy, in bits. */
  entropyBounds?: RationalBounds;
  width?: number;
  maxBucket?: string;
  order?: string[];
  evidence?: Record<string, string>;
  explanation?: string[];
  compression?: 'dense' | 'add';
}

/** Exact posterior P(query | evidence) by variable elimination. */
export function infer(
  model: BayesModel,
  query: string,
  evidence: Record<string, string> = {},
  opts?: InferenceOptions,
): InferenceResult {
  const compiled = compileModel(model);
  if (!compiled.ok) return { ok: false, reason: compiled.reason };
  const domains = compiled.domains;
  const qValues = domains.get(query);
  if (!qValues) return { ok: false, reason: `unknown query variable ${query}` };
  if (Object.prototype.hasOwnProperty.call(evidence, query)) {
    return {
      ok: false,
      reason: `the query ${query} is fixed by the evidence (${query}=${evidence[query]}); `
        + `P(${query} | ${query}=${evidence[query]}) is a point mass, not a distribution`,
      order: [], evidence,
      explanation: [`query ${query} is assigned by the evidence; query a free variable instead`],
    };
  }
  for (const [name, value] of Object.entries(evidence)) {
    const dom = domains.get(name);
    if (!dom) return { ok: false, reason: `evidence references unknown variable ${name}` };
    if (!dom.includes(value)) return { ok: false, reason: `evidence value ${value} is not in domain of ${name}` };
  }
  const plan = eliminationPlan(model, evidence, { keep: new Set([query]) });
  const planMeta = { width: plan.width, maxBucket: plan.maxBucket.toString() };
  const budget = inferenceBudget(opts);
  const nodeBudget = typeof opts?.nodeBudget === 'bigint' && opts.nodeBudget > 0n ? opts.nodeBudget : budget;
  if (useAddCompression(opts)) {
    return inferAdd(model, query, evidence, domains, qValues, plan, budget, nodeBudget);
  }
  const queryInFactor = model.factors.some((f) => f.scope.includes(query));
  const finalBucket = queryInFactor ? BigInt(qValues.length) : 1n;
  const neededBucket = plan.maxBucket > finalBucket ? plan.maxBucket : finalBucket;
  if (neededBucket > budget) {
    const estimateBytes = neededBucket * 64n;
    return {
      ok: false,
      reason: `bounded exact inference refused: induced width ${plan.width} builds a ${neededBucket}-entry intermediate factor (budget ${budget}; estimated at least ${estimateBytes} bytes at ~64 bytes/entry)`,
      order: plan.order,
      evidence,
      ...planMeta,
      explanation: [
        `evidence: ${Object.keys(evidence).sort().map((k) => `${k}=${evidence[k]}`).join(', ') || '(none)'}`,
        `order: ${plan.order.join(', ')}`,
        `largest bucket: ${plan.maxBucketVar ?? '(none)'} = ${neededBucket} entries`,
        'refusing rather than truncating or sampling',
      ],
    };
  }
  let factors = compiled.factors.map((f) => restrict(f, evidence));
  const order = plan.order;
  const steps: string[] = [`evidence: ${Object.keys(evidence).sort().map((k) => `${k}=${evidence[k]}`).join(', ') || '(none)'}`];
  for (const v of order) {
    if (v === query) continue;
    const incident = factors.filter((f) => f.scope.includes(v));
    if (!incident.length) continue;
    let combined: InternalFactor = scalarFactor(compiled.space);
    for (const f of incident) combined = multiply(combined, f);
    const summed = sumOut(combined, v);
    steps.push(`eliminate ${v}: multiply ${incident.length} factor${incident.length === 1 ? '' : 's'} (${incident.map((f) => `[${f.scope.join(',')}]`).join(' ')}), sum out`);
    factors = factors.filter((f) => !f.scope.includes(v));
    factors.push(summed);
  }
  let marginal: InternalFactor = scalarFactor(compiled.space);
  for (const f of factors) marginal = multiply(marginal, f);
  // After eliminating all non-query vars, marginal scope should be just query (or empty when no factor).
  let partition = rat(0n, 1n);
  const raw = new Map<string, Rational>();
  let uniformPrior = false;
  if (marginal.scope.length === 0) {
    uniformPrior = true;
    const base = marginal.table[0] ?? ZERO_PROB;
    for (const qv of qValues) raw.set(qv, base);
  } else {
    const queryIdx = marginal.scope.indexOf(query);
    const qSet = new Set(qValues);
    for (let idx = 0; idx < marginal.table.length; idx += 1) {
      const valueKey = queryIdx < 0
        ? qValues[0]!
        : domains.get(query)![valueIndexAt(marginal, queryIdx, idx)]!;
      if (!qSet.has(valueKey)) continue;
      raw.set(valueKey, addR(raw.get(valueKey) ?? ZERO_PROB, marginal.table[idx]!));
    }
  }
  for (const qv of qValues) partition = addR(partition, raw.get(qv) ?? rat(0n, 1n));
  if (partition.num <= 0n) {
    return { ok: false, reason: `evidence has zero probability (partition=0)`, order, evidence, explanation: steps };
  }
  const distribution: Record<string, { p: Rational; probability: number }> = {};
  const probs: Rational[] = [];
  for (const qv of qValues) {
    const p = divR(raw.get(qv)!, partition);
    probs.push(p);
    setOwn(distribution, qv, { p, probability: Number(formatRational(p, 6)) });
  }
  const ent = entropyBounds(probs);
  const entMid = mulR(addR(ent.lo, ent.hi), rat(1n, 2n));
  return {
    ok: true,
    query,
    queryValues: qValues,
    distribution,
    partition,
    entropyBits: Number(formatRational(entMid, 6)),
    entropyBounds: ent,
    ...planMeta,
    order,
    evidence,
    explanation: [
      ...steps,
      ...(uniformPrior ? [`query ${query} appears in no factor; returned its uniform prior (1/${qValues.length})`] : []),
      `partition Z=${partition.num}/${partition.den}`,
      `induced width ${plan.width}, max bucket ${plan.maxBucket}${plan.maxBucketVar ? ` at ${plan.maxBucketVar}` : ''}`,
    ],
  };
}
/** Named exact inference entry using ADD-compressed factors (H2). */
export function inferWithADD(
  model: BayesModel,
  query: string,
  evidence: Record<string, string> = {},
  opts?: Omit<InferenceOptions, 'add' | 'compression'>,
): InferenceResult {
  return infer(model, query, evidence, { ...(opts || {}), add: true });
}

/** Joint posterior over several query variables. */
export interface JointInferenceResult {
  ok: boolean;
  reason?: string;
  queryVars?: string[];
  assignments?: JointAssignment[];
  /** Marginal weight of the evidence before expanding query variables with no factors. */
  partition?: Rational;
  /** Total weight after any missing-query-variable uniform expansion. */
  expandedPartition?: Rational;
  width?: number;
  maxBucket?: string;
  order?: string[];
}

export function inferJoint(
  model: BayesModel,
  queryVars: readonly string[],
  evidence: Record<string, string> = {},
  opts?: InferenceOptions,
): JointInferenceResult {
  const compiledJoint = compileModel(model);
  if (!compiledJoint.ok) return { ok: false, reason: compiledJoint.reason };
  const domains = compiledJoint.domains;
  const qs = [...new Set(queryVars)];
  for (const q of qs) if (!domains.has(q)) return { ok: false, reason: `unknown query variable ${q}` };
  for (const q of qs) {
    if (Object.prototype.hasOwnProperty.call(evidence, q)) {
      return {
        ok: false,
        queryVars: qs,
        reason: `the query ${q} is fixed by the evidence (${q}=${evidence[q]}); query a free variable instead`,
      };
    }
  }
  for (const [name, value] of Object.entries(evidence)) {
    const dom = domains.get(name);
    if (!dom) return { ok: false, reason: `evidence references unknown variable ${name}` };
    if (!dom.includes(value)) return { ok: false, reason: `evidence value ${value} is not in domain of ${name}` };
  }
  const plan = eliminationPlan(model, evidence, { keep: new Set(qs) });
  const planMeta = { width: plan.width, maxBucket: plan.maxBucket.toString() };
  const budget = inferenceBudget(opts);
  let finalBucket = 1n;
  for (const q of qs) finalBucket *= BigInt(domains.get(q)!.length);
  const neededBucket = plan.maxBucket > finalBucket ? plan.maxBucket : finalBucket;
  if (neededBucket > budget) {
    const estimateBytes = neededBucket * 64n;
    return {
      ok: false,
      reason: `bounded exact inference refused: induced width ${plan.width} builds a ${neededBucket}-entry intermediate factor (budget ${budget}; estimated at least ${estimateBytes} bytes at ~64 bytes/entry)`,
      queryVars: qs,
      order: plan.order,
      ...planMeta,
    };
  }
  let factors = compiledJoint.factors.map((f) => restrict(f, evidence));
  const order = plan.order.filter((v) => !qs.includes(v));
  for (const v of order) {
    const incident = factors.filter((f) => f.scope.includes(v));
    if (!incident.length) continue;
    let combined: InternalFactor = scalarFactor(compiledJoint.space);
    for (const f of incident) combined = multiply(combined, f);
    const summed = sumOut(combined, v);
    factors = factors.filter((f) => !f.scope.includes(v));
    factors.push(summed);
  }
  let joint: InternalFactor = scalarFactor(compiledJoint.space);
  for (const f of factors) joint = multiply(joint, f);
  // Align joint scope with requested query order.
  const entries: Array<{ assignment: Record<string, string>; p: Rational }> = [];
  let partition = rat(0n, 1n);
  for (let idx = 0; idx < joint.table.length; idx += 1) {
    const v = joint.table[idx]!;
    entries.push({ assignment: assignmentOf(joint, idx), p: v });
    partition = addR(partition, v);
  }
  if (partition.num <= 0n) return { ok: false, reason: 'evidence has zero probability (partition=0)', order };
  let expansionFactor = 1n;
  for (const q of qs) if (!joint.scope.includes(q)) expansionFactor *= BigInt(domains.get(q)!.length);
  const materializedSize = BigInt(entries.length) * expansionFactor;
  if (materializedSize > budget) {
    const estimateBytes = materializedSize * 64n;
    return {
      ok: false,
      reason: `bounded exact inference refused: expanding factor-less query variables builds ${materializedSize} joint assignments (budget ${budget}; estimated at least ${estimateBytes} bytes at ~64 bytes/entry)`,
      queryVars: qs,
      order: plan.order,
      ...planMeta,
    };
  }
  // Expand query vars absent from joint scope with uniform weight? A variable with no
  // factors has flat likelihood 1 per value; expand cleanly.
  let expanded: Array<{ assignment: Record<string, string>; p: Rational }> = entries;
  for (const q of qs) {
    if (joint.scope.includes(q)) continue;
    const vals = domains.get(q)!;
    expanded = expanded.flatMap((e) => vals.map((val) => ({ assignment: { ...e.assignment, [q]: val }, p: e.p })));
  }
  if (BigInt(expanded.length) > budget) {
    return {
      ok: false,
      reason: `bounded exact inference refused: expanded joint has ${expanded.length} assignments (budget ${budget})`,
      queryVars: qs,
      order: plan.order,
      ...planMeta,
    };
  }
  // Normalize expanded partition (missing-uniform variables multiply partition).
  let total = rat(0n, 1n);
  for (const e of expanded) total = addR(total, e.p);
  if (total.num <= 0n) return { ok: false, reason: 'zero partition after expansion', order };
  const list: JointAssignment[] = expanded.map((e) => {
    const p = divR(e.p, total);
    return { assignment: e.assignment, p, probability: Number(formatRational(p, 6)) };
  }).sort((a, b) => {
    const cp = cmpR(b.p, a.p);
    if (cp !== 0) return cp;
    return qs.map((q) => a.assignment[q] ?? '').join(ASSIGN_SEP)
      .localeCompare(qs.map((q) => b.assignment[q] ?? '').join(ASSIGN_SEP));
  });
  return {
    ok: true, queryVars: qs, assignments: list,
    partition, expandedPartition: total, ...planMeta, order,
  };
}

export interface JointAssignment {
  assignment: Record<string, string>;
  p: Rational;
  probability: number;
}

export interface MapResult {
  ok: boolean;
  reason?: string;
  assignment?: Record<string, string>;
  p?: Rational;
  probability?: number;
  tie?: boolean;
  /** All assignments achieving the maximum posterior weight (best first). */
  ties?: JointAssignment[];
  tiedAssignments?: JointAssignment[];
  order?: string[];
}

/** Exact MAP assignment for the query variables, deterministic tie-break. */
export function mapQuery(
  model: BayesModel,
  queryVars: readonly string[],
  evidence: Record<string, string> = {},
): MapResult {
  const joint = inferJoint(model, queryVars, evidence);
  if (!joint.ok || !joint.assignments?.length) return { ok: false, reason: joint.reason || 'no assignments', order: joint.order };
  const best = joint.assignments[0]!;
  const ties = joint.assignments.filter((a) => cmpR(a.p, best.p) === 0);
  return {
    ok: true,
    assignment: best.assignment,
    p: best.p,
    probability: best.probability,
    tie: ties.length > 1,
    ties,
    tiedAssignments: ties,
    order: joint.order,
  };
}

/** Build a conditional probability table factor from a node's parents. */
export function cptFactor(
  node: string,
  values: readonly string[],
  parents: readonly string[],
  parentDomains: Readonly<Record<string, readonly string[]>>,
  conditional: (parentAssignment: Record<string, string>) => Readonly<Record<string, ProbInput>>,
  id?: string,
): Factor {
  const scope = [...parents, node];
  const table: Record<string, ProbInput> = {};
  const parentAssignments: Array<Record<string, string>> = [{}];
  for (const p of parents) {
    const dom = parentDomains[p];
    if (!dom || !dom.length) throw new Error(`cptFactor: parent ${p} has no domain`);
    const next: Array<Record<string, string>> = [];
    for (const a of parentAssignments) for (const v of dom) next.push({ ...a, [p]: v });
    parentAssignments.splice(0, parentAssignments.length, ...next);
  }
  for (const pa of parentAssignments) {
    const dist = conditional(pa);
    const prefix = parents.map((p) => pa[p]!);
    for (const v of values) {
      if (dist[v] === undefined) throw new Error(`cptFactor: missing probability for ${node}=${v}`);
      const p = parseProb(dist[v]);
      if (!p) throw new Error(`cptFactor: invalid probability for ${node}=${v}`);
      setOwn(table, keyOf([...prefix, v]), p);
    }
  }
  return { ...(id ? { id } : {}), scope, table };
}

export { fromInternal as factorTableSnapshot };
