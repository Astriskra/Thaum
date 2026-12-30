// Exact discrete probabilistic inference over factor graphs.
//
// All probabilities are exact bigint rationals. Variable elimination is
// deterministic (min-fill order with lexicographic tie-break); same model,
// evidence and query produce the same distribution, elimination order and
// explanation. No floats are used in decisions; decimals are display only.

import { rat, addR, mulR, divR, cmpR, formatRational, type Rational } from './posterior.js';
import { entropyBits } from './stats.js';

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

export function parseProb(value: ProbInput): Rational | null {
  if (value && typeof value === 'object' && typeof (value as Rational).num === 'bigint') {
    const r = value as Rational;
    if (r.den <= 0n || r.num < 0n) return null;
    return rat(r.num, r.den);
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value) || value < 0) return null;
    const text = String(value);
    if (/^\d+$/.test(text)) return rat(BigInt(text), 1n);
    const [whole, frac = ''] = text.split('.');
    const den = 10n ** BigInt(frac.length);
    return rat(BigInt(whole || '0') * den + BigInt(frac || '0'), den);
  }
  if (typeof value === 'string') {
    const m = /^(\d+)\s*\/\s*(\d+)$/.exec(value.trim());
    if (m) {
      const num = BigInt(m[1]);
      const den = BigInt(m[2]);
      if (den <= 0n) return null;
      return rat(num, den);
    }
    const n = Number(value);
    if (Number.isFinite(n) && n >= 0) return parseProb(n);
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

interface InternalFactor {
  scope: string[];
  table: Map<string, Rational>;
}

function toInternal(f: Factor): InternalFactor {
  const table = new Map<string, Rational>();
  for (const [k, v] of Object.entries(f.table)) table.set(k, parseProb(v)!);
  return { scope: [...f.scope], table };
}

function fromInternal(f: InternalFactor): Record<string, string> {
  const out: Record<string, string> = {};
  const sorted = [...f.table.keys()].sort();
  for (const k of sorted) {
    const v = f.table.get(k)!;
    out[k] = `${v.num}/${v.den}`;
  }
  return out;
}

function assignments(scope: readonly string[], domains: Map<string, readonly string[]>): string[][] {
  let out: string[][] = [[]];
  for (const name of scope) {
    const values = domains.get(name)!;
    const next: string[][] = [];
    for (const prefix of out) for (const v of values) next.push([...prefix, v]);
    out = next;
  }
  return out;
}

function restrict(f: InternalFactor, evidence: Readonly<Record<string, string>>, domains: Map<string, readonly string[]>): InternalFactor {
  const kept: string[] = [];
  for (const s of f.scope) if (!(s in evidence)) kept.push(s);
  if (kept.length === f.scope.length) return f;
  const table = new Map<string, Rational>();
  for (const assign of assignments(kept, domains)) {
    const full: string[] = [];
    let ai = 0;
    for (const s of f.scope) full.push(s in evidence ? evidence[s]! : assign[ai++]!);
    const v = f.table.get(keyOf(full));
    if (v !== undefined) table.set(keyOf(assign), v);
  }
  return { scope: kept, table };
}

function multiply(a: InternalFactor, b: InternalFactor): InternalFactor {
  const scope = [...a.scope];
  for (const s of b.scope) if (!scope.includes(s)) scope.push(s);
  const table = new Map<string, Rational>();
  const domA = new Map<string, string[]>();
  const aIndex = new Map<string, number>();
  a.scope.forEach((s, i) => { aIndex.set(s, i); });
  const bIndex = new Map<string, number>();
  b.scope.forEach((s, i) => { bIndex.set(s, i); });
  // Enumerate keys present in a x b via scopes; build full tuple from a keys and b keys.
  for (const [ka, va] of a.table) {
    const aParts = ka ? ka.split(ASSIGN_SEP) : [];
    for (const [kb, vb] of b.table) {
      const bParts = kb ? kb.split(ASSIGN_SEP) : [];
      const merged: string[] = new Array(scope.length);
      let ok = true;
      for (let i = 0; i < scope.length; i += 1) {
        const s = scope[i]!;
        const ai = aIndex.get(s);
        const bi = bIndex.get(s);
        const av = ai !== undefined ? aParts[ai] : undefined;
        const bv = bi !== undefined ? bParts[bi] : undefined;
        if (av !== undefined && bv !== undefined && av !== bv) { ok = false; break; }
        merged[i] = (av ?? bv)!;
      }
      if (!ok) continue;
      const k = keyOf(merged);
      table.set(k, mulR(va, vb));
    }
  }
  void domA;
  return { scope, table };
}

function sumOut(f: InternalFactor, variable: string): InternalFactor {
  if (!f.scope.includes(variable)) return f;
  const idx = f.scope.indexOf(variable);
  const scope = f.scope.filter((_, i) => i !== idx);
  const table = new Map<string, Rational>();
  for (const [k, v] of f.table) {
    const parts = k ? k.split(ASSIGN_SEP) : [];
    parts.splice(idx, 1);
    const nk = keyOf(parts);
    table.set(nk, addR(table.get(nk) ?? rat(0n, 1n), v));
  }
  return { scope, table };
}

function minFillOrder(vars: readonly string[], factors: readonly InternalFactor[]): string[] {
  const remaining = new Set(vars);
  const order: string[] = [];
  while (remaining.size) {
    let best: { name: string; fill: number; degree: number } | null = null;
    for (const name of remaining) {
      const incident = factors.filter((f) => f.scope.includes(name));
      const neigh = new Set<string>();
      for (const f of incident) for (const s of f.scope) if (s !== name && remaining.has(s)) neigh.add(s);
      const list = [...neigh].sort();
      let fill = 0;
      for (let i = 0; i < list.length; i += 1) {
        for (let j = i + 1; j < list.length; j += 1) {
          const has = factors.some((f) => f.scope.includes(list[i]!) && f.scope.includes(list[j]!));
          if (!has) fill += 1;
        }
      }
      if (!best || fill < best.fill || (fill === best.fill && list.length < best.degree)
        || (fill === best.fill && list.length === best.degree && name < best.name)) {
        best = { name, fill, degree: list.length };
      }
    }
    order.push(best!.name);
    remaining.delete(best!.name);
  }
  return order;
}

export interface InferenceResult {
  ok: boolean;
  reason?: string;
  query?: string;
  queryValues?: readonly string[];
  /** Normalised exact posterior P(query | evidence) as rationals + decimals. */
  distribution?: Record<string, { p: Rational; probability: number }>;
  partition?: Rational;
  entropyBits?: number;
  order?: string[];
  evidence?: Record<string, string>;
  explanation?: string[];
}

/** Exact posterior P(query | evidence) by variable elimination. */
export function infer(
  model: BayesModel,
  query: string,
  evidence: Record<string, string> = {},
): InferenceResult {
  const valid = validateModel(model);
  if (!valid.ok) return { ok: false, reason: valid.reason };
  const domains = variableMap(model.variables);
  const qValues = domains.get(query);
  if (!qValues) return { ok: false, reason: `unknown query variable ${query}` };
  for (const [name, value] of Object.entries(evidence)) {
    const dom = domains.get(name);
    if (!dom) return { ok: false, reason: `evidence references unknown variable ${name}` };
    if (!dom.includes(value)) return { ok: false, reason: `evidence value ${value} is not in domain of ${name}` };
  }
  let factors = model.factors.map(toInternal).map((f) => restrict(f, evidence, domains));
  const vars = model.variables.map((v) => v.name);
  const order = minFillOrder(vars, factors);
  const steps: string[] = [`evidence: ${Object.keys(evidence).sort().map((k) => `${k}=${evidence[k]}`).join(', ') || '(none)'}`];
  for (const v of order) {
    if (v === query) continue;
    const incident = factors.filter((f) => f.scope.includes(v));
    if (!incident.length) continue;
    let combined: InternalFactor = { scope: [], table: new Map([['', rat(1n, 1n)]]) };
    for (const f of incident) combined = multiply(combined, f);
    const summed = sumOut(combined, v);
    steps.push(`eliminate ${v}: multiply ${incident.length} factor(s) (${incident.map((f) => `[${f.scope.join(',')}]`).join(' ')}), sum out`);
    factors = factors.filter((f) => !f.scope.includes(v));
    factors.push(summed);
  }
  let marginal: InternalFactor = { scope: [], table: new Map([['', rat(1n, 1n)]]) };
  for (const f of factors) marginal = multiply(marginal, f);
  // After eliminating all non-query vars, marginal scope should be just query (or empty when no factor).
  let partition = rat(0n, 1n);
  const raw = new Map<string, Rational>();
  for (const qv of qValues) {
    let value = rat(0n, 1n);
    if (marginal.scope.length === 0) {
      // No dependence on query: uniform factor? Keep 1 only if query not in any factor.
      value = marginal.table.get('') ?? rat(0n, 1n);
    } else {
      for (const [k, v] of marginal.table) {
        const parts = k ? k.split(ASSIGN_SEP) : [];
        const idx = marginal.scope.indexOf(query);
        if (idx < 0 || parts[idx] === qv) value = addR(value, v);
      }
    }
    raw.set(qv, value);
    partition = addR(partition, value);
  }
  if (partition.num <= 0n) {
    return { ok: false, reason: `evidence has zero probability (partition=0)`, order, evidence, explanation: steps };
  }
  const distribution: Record<string, { p: Rational; probability: number }> = {};
  const probs: Rational[] = [];
  for (const qv of qValues) {
    const p = divR(raw.get(qv)!, partition);
    probs.push(p);
    distribution[qv] = { p, probability: Number(formatRational(p, 6)) };
  }
  void targetKeyUnused();
  return {
    ok: true,
    query,
    queryValues: qValues,
    distribution,
    partition,
    entropyBits: entropyBits(probs),
    order,
    evidence,
    explanation: [...steps, `partition Z=${partition.num}/${partition.den}`],
  };
}

function targetKeyUnused(): void { /* keep helper stable for future annotations */ }
/** Joint posterior over several query variables. */
export interface JointInferenceResult {
  ok: boolean;
  reason?: string;
  queryVars?: string[];
  assignments?: Array<{ assignment: Record<string, string>; p: Rational; probability: number }>;
  partition?: Rational;
  order?: string[];
}

export function inferJoint(
  model: BayesModel,
  queryVars: readonly string[],
  evidence: Record<string, string> = {},
): JointInferenceResult {
  const valid = validateModel(model);
  if (!valid.ok) return { ok: false, reason: valid.reason };
  const domains = variableMap(model.variables);
  const qs = [...new Set(queryVars)];
  for (const q of qs) if (!domains.has(q)) return { ok: false, reason: `unknown query variable ${q}` };
  for (const [name, value] of Object.entries(evidence)) {
    const dom = domains.get(name);
    if (!dom) return { ok: false, reason: `evidence references unknown variable ${name}` };
    if (!dom.includes(value)) return { ok: false, reason: `evidence value ${value} is not in domain of ${name}` };
  }
  let factors = model.factors.map(toInternal).map((f) => restrict(f, evidence, domains));
  const vars = model.variables.map((v) => v.name);
  const order = minFillOrder(vars, factors).filter((v) => !qs.includes(v));
  for (const v of order) {
    const incident = factors.filter((f) => f.scope.includes(v));
    if (!incident.length) continue;
    let combined: InternalFactor = { scope: [], table: new Map([['', rat(1n, 1n)]]) };
    for (const f of incident) combined = multiply(combined, f);
    const summed = sumOut(combined, v);
    factors = factors.filter((f) => !f.scope.includes(v));
    factors.push(summed);
  }
  let joint: InternalFactor = { scope: [], table: new Map([['', rat(1n, 1n)]]) };
  for (const f of factors) joint = multiply(joint, f);
  // Align joint scope with requested query order.
  const entries: Array<{ assignment: Record<string, string>; p: Rational }> = [];
  let partition = rat(0n, 1n);
  for (const [k, v] of joint.table) {
    const parts = k ? k.split(ASSIGN_SEP) : [];
    const assignment: Record<string, string> = {};
    for (let i = 0; i < joint.scope.length; i += 1) assignment[joint.scope[i]!] = parts[i]!;
    // Fill missing query vars uniformly? Missing variable means factor had no dependency;
    // enumerate later below if needed.
    entries.push({ assignment, p: v });
    partition = addR(partition, v);
  }
  if (partition.num <= 0n) return { ok: false, reason: 'evidence has zero probability (partition=0)', order };
  // Expand query vars absent from joint scope with uniform weight? A variable with no
  // factors has flat likelihood 1 per value; expand cleanly.
  let expanded: Array<{ assignment: Record<string, string>; p: Rational }> = entries;
  for (const q of qs) {
    if (joint.scope.includes(q)) continue;
    const vals = domains.get(q)!;
    expanded = expanded.flatMap((e) => vals.map((val) => ({ assignment: { ...e.assignment, [q]: val }, p: e.p })));
  }
  // Normalize expanded partition (missing-uniform variables multiply partition).
  let total = rat(0n, 1n);
  for (const e of expanded) total = addR(total, e.p);
  if (total.num <= 0n) return { ok: false, reason: 'zero partition after expansion', order };
  const list = expanded.map((e) => {
    const p = divR(e.p, total);
    return { assignment: e.assignment, p, probability: Number(formatRational(p, 6)) };
  }).sort((a, b) => {
    const cp = cmpR(b.p, a.p);
    if (cp !== 0) return cp;
    return qs.map((q) => a.assignment[q] ?? '').join(ASSIGN_SEP)
      .localeCompare(qs.map((q) => b.assignment[q] ?? '').join(ASSIGN_SEP));
  });
  return { ok: true, queryVars: qs, assignments: list, partition: total, order };
}

export interface MapResult {
  ok: boolean;
  reason?: string;
  assignment?: Record<string, string>;
  p?: Rational;
  probability?: number;
  tie?: boolean;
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
  const tied = joint.assignments.filter((a) => cmpR(a.p, best.p) === 0).length > 1;
  return {
    ok: true,
    assignment: best.assignment,
    p: best.p,
    probability: best.probability,
    tie: tied,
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
    const dom = parentDomains[p] || [];
    const next: Array<Record<string, string>> = [];
    for (const a of parentAssignments) for (const v of dom) next.push({ ...a, [p]: v });
    parentAssignments.splice(0, parentAssignments.length, ...next);
  }
  for (const pa of parentAssignments) {
    const dist = conditional(pa);
    const prefix = parents.map((p) => pa[p]!);
    for (const v of values) {
      const p = parseProb(dist[v] ?? 0);
      if (!p) throw new Error(`cptFactor: invalid probability for ${node}=${v}`);
      table[keyOf([...prefix, v])] = p;
    }
  }
  return { ...(id ? { id } : {}), scope, table };
}

export { fromInternal as factorTableSnapshot };
