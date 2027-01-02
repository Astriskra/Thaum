// Structural causal models, interventions, counterfactuals and do-calculus — exact.
//
// Association P(y|x), intervention P(y|do(x)) by graph surgery, and
// counterfactuals P(y_x|evidence) by abduction-action-prediction. Everything is
// exact bigint rational arithmetic; decimal probability fields are display only.
// The compiled model is a BayesModel from bayes.ts, so one variable elimination
// serves all three layers. Backdoor/front-door criteria are proved before use;
// ID algorithm, partial-identification bounds and sensitivity analysis are not
// implemented and identifyEffect says so instead of guessing.
import { rat, addR, subR, mulR, divR, cmpR, formatRational, type Rational } from './posterior.js';
import {
  infer,
  inferJoint,
  parseProb,
  validateModel,
  type BayesModel,
  type Factor,
  type InferenceResult,
  type ProbInput,
  type VariableSpec,
} from './bayes.js';

/** Separates values inside a structural-equation key and a factor key. */
export const EQ_SEP = '\u001f';

export interface NoiseSpec {
  name: string;
  values: readonly string[];
  /** Exact masses; they must sum to 1. */
  mass: Record<string, ProbInput>;
}

export interface StructuralEquation {
  variable: string;
  parents: readonly string[];
  /** Exogenous input. Omit for a deterministic equation. */
  noise?: string;
  /**
   * Deterministic structural function. Key = parent values in `parents` order,
   * then the noise value (when present), joined by EQ_SEP. Value = child value.
   */
  table: Record<string, string>;
}

export interface Scm {
  name?: string;
  variables: readonly VariableSpec[];
  noises: readonly NoiseSpec[];
  equations: readonly StructuralEquation[];
}

/* ------------------------------- primitives ------------------------------- */

function eqKey(parentValues: readonly string[], noiseValue: string | undefined): string {
  return noiseValue === undefined
    ? parentValues.join(EQ_SEP)
    : [...parentValues, noiseValue].join(EQ_SEP);
}

/** Cartesian product of the domains of `scopes`, in order. */
export function assignments(
  scopes: readonly string[],
  domains: ReadonlyMap<string, readonly string[]>,
): string[][] {
  let out: string[][] = [[]];
  for (const s of scopes) {
    const values = domains.get(s);
    if (!values) return [];
    const next: string[][] = [];
    for (const prefix of out) for (const v of values) next.push([...prefix, v]);
    out = next;
  }
  return out;
}

/** All k-subsets of `items`, lexicographic, deterministic. */
export function combinations<T>(items: readonly T[], size: number): T[][] {
  if (size < 0 || size > items.length) return [];
  const out: T[][] = [];
  const idx: number[] = [];
  const walk = (start: number): void => {
    if (idx.length === size) {
      out.push(idx.map((i) => items[i]!));
      return;
    }
    for (let i = start; i <= items.length - (size - idx.length); i += 1) {
      idx.push(i);
      walk(i + 1);
      idx.pop();
    }
  };
  walk(0);
  return out;
}

/* -------------------------------- validation ------------------------------ */

export function validateScm(scm: Scm): { ok: boolean; reason?: string } {
  if (!scm || !Array.isArray(scm.variables) || !Array.isArray(scm.noises) || !Array.isArray(scm.equations)) {
    return { ok: false, reason: 'an SCM needs variables, noises and equations arrays' };
  }
  const domains = new Map<string, readonly string[]>();
  const checkValues = (name: string, values: unknown): string | null => {
    if (!Array.isArray(values) || !values.length) return `${name} has no values`;
    for (const v of values) {
      if (typeof v !== 'string' || !v) return `${name} has a non-string or empty value`;
      if (v.includes(EQ_SEP)) return `${name} has a value containing the reserved separator`;
    }
    if (new Set(values).size !== values.length) return `${name} has duplicate values`;
    return null;
  };
  for (const v of scm.variables) {
    if (!v || typeof v.name !== 'string' || !v.name) return { ok: false, reason: 'a variable has no name' };
    if (domains.has(v.name)) return { ok: false, reason: `duplicate variable ${v.name}` };
    const err = checkValues(`variable ${v.name}`, v.values);
    if (err) return { ok: false, reason: err };
    domains.set(v.name, v.values as readonly string[]);
  }
  for (const n of scm.noises) {
    if (!n || typeof n.name !== 'string' || !n.name) return { ok: false, reason: 'a noise term has no name' };
    if (domains.has(n.name)) return { ok: false, reason: `noise ${n.name} collides with a variable name` };
    const err = checkValues(`noise ${n.name}`, n.values);
    if (err) return { ok: false, reason: err };
    domains.set(n.name, n.values as readonly string[]);
    let total = rat(0n, 1n);
    for (const value of n.values as readonly string[]) {
      const p = parseProb(n.mass?.[value] ?? 0);
      if (!p) return { ok: false, reason: `noise ${n.name} has an invalid mass for ${value}` };
      total = addR(total, p);
    }
    if (cmpR(total, rat(1n, 1n)) !== 0) {
      return { ok: false, reason: `noise ${n.name} masses sum to ${formatRational(total)}, not 1` };
    }
    for (const key of Object.keys(n.mass ?? {})) {
      if (!(n.values as readonly string[]).includes(key)) {
        return { ok: false, reason: `noise ${n.name} has a mass for the unknown value ${key}` };
      }
    }
  }
  const eqByVar = new Map<string, StructuralEquation>();
  for (const eq of scm.equations) {
    if (!eq || typeof eq.variable !== 'string' || !eq.variable) {
      return { ok: false, reason: 'a structural equation has no variable' };
    }
    if (eqByVar.has(eq.variable)) return { ok: false, reason: `duplicate structural equation for ${eq.variable}` };
    if (!domains.has(eq.variable)) {
      return { ok: false, reason: `structural equation for the unknown variable ${eq.variable}` };
    }
    if (!Array.isArray(eq.parents)) return { ok: false, reason: `the equation for ${eq.variable} has no parents array` };
    for (const p of eq.parents) {
      if (!domains.has(p)) return { ok: false, reason: `the equation for ${eq.variable} names the unknown parent ${p}` };
      if (p === eq.variable) return { ok: false, reason: `the equation for ${eq.variable} names itself as a parent` };
    }
    if (new Set(eq.parents).size !== eq.parents.length) {
      return { ok: false, reason: `the equation for ${eq.variable} repeats a parent` };
    }
    if (eq.noise !== undefined && !domains.has(eq.noise)) {
      return { ok: false, reason: `the equation for ${eq.variable} names the unknown noise ${eq.noise}` };
    }
    if (!eq.table || typeof eq.table !== 'object') {
      return { ok: false, reason: `the equation for ${eq.variable} has no table` };
    }
    eqByVar.set(eq.variable, eq);
  }
  for (const v of scm.variables) {
    if (!eqByVar.has(v.name)) return { ok: false, reason: `variable ${v.name} has no structural equation` };
  }
  const topo = topoOrder(scm);
  if (!topo.ok) return { ok: false, reason: `the structural equations are cyclic: ${topo.cycle.join(' -> ')}` };
  for (const eq of scm.equations) {
    const childDomain = domains.get(eq.variable)!;
    const noiseDomain = eq.noise === undefined ? [undefined] : domains.get(eq.noise)!;
    const expected = new Set<string>();
    for (const pa of assignments(eq.parents, domains)) {
      for (const nv of noiseDomain) {
        const key = eqKey(pa, nv);
        expected.add(key);
        const value = eq.table[key];
        if (value === undefined) {
          return { ok: false, reason: `the equation for ${eq.variable} has no entry for ${JSON.stringify(key)}` };
        }
        if (!childDomain.includes(value)) {
          return {
            ok: false,
            reason: `the equation for ${eq.variable} maps ${JSON.stringify(key)} to ${value}, which is outside its domain`,
          };
        }
      }
    }
    for (const key of Object.keys(eq.table)) {
      if (!expected.has(key)) {
        return { ok: false, reason: `the equation for ${eq.variable} has an unexpected entry ${JSON.stringify(key)}` };
      }
    }
  }
  return { ok: true };
}

/** Deterministic topological order, or the nodes left in a cycle. */
export function topoOrder(scm: Scm): { ok: true; order: string[] } | { ok: false; cycle: string[] } {
  const nodes = scm.variables.map((v) => v.name);
  const indeg = new Map<string, number>();
  const kids = new Map<string, string[]>();
  for (const n of nodes) {
    indeg.set(n, 0);
    kids.set(n, []);
  }
  const eqByVar = new Map(scm.equations.map((e) => [e.variable, e] as const));
  for (const n of nodes) {
    const ps = eqByVar.get(n)?.parents ?? [];
    indeg.set(n, ps.length);
    for (const p of ps) kids.get(p)?.push(n);
  }
  const ready = nodes.filter((n) => indeg.get(n) === 0).sort();
  const order: string[] = [];
  while (ready.length) {
    const n = ready.shift()!;
    order.push(n);
    for (const c of kids.get(n) ?? []) {
      indeg.set(c, indeg.get(c)! - 1);
      if (indeg.get(c) === 0) {
        ready.push(c);
        ready.sort();
      }
    }
  }
  if (order.length !== nodes.length) return { ok: false, cycle: nodes.filter((n) => !order.includes(n)) };
  return { ok: true, order };
}

/* ---------------------------------- graph --------------------------------- */

export interface Digraph {
  nodes: readonly string[];
  parents: ReadonlyMap<string, readonly string[]>;
  children: ReadonlyMap<string, readonly string[]>;
}

export function graphOf(scm: Scm): Digraph {
  const nodes = scm.variables.map((v) => v.name);
  const parents = new Map<string, readonly string[]>();
  const children = new Map<string, readonly string[]>();
  for (const n of nodes) {
    parents.set(n, []);
    children.set(n, []);
  }
  const eqByVar = new Map(scm.equations.map((e) => [e.variable, e] as const));
  const childLists = new Map<string, string[]>(nodes.map((n) => [n, []]));
  for (const n of nodes) {
    const ps = [...(eqByVar.get(n)?.parents ?? [])].sort();
    parents.set(n, ps);
    for (const p of ps) childLists.get(p)?.push(n);
  }
  for (const n of nodes) children.set(n, [...childLists.get(n)!].sort());
  return { nodes, parents, children };
}

export function descendants(g: Digraph, node: string): Set<string> {
  const out = new Set<string>();
  const stack = [...(g.children.get(node) ?? [])];
  while (stack.length) {
    const n = stack.pop()!;
    if (out.has(n)) continue;
    out.add(n);
    for (const c of g.children.get(n) ?? []) stack.push(c);
  }
  return out;
}

export function ancestors(g: Digraph, node: string): Set<string> {
  const out = new Set<string>();
  const stack = [...(g.parents.get(node) ?? [])];
  while (stack.length) {
    const n = stack.pop()!;
    if (out.has(n)) continue;
    out.add(n);
    for (const p of g.parents.get(n) ?? []) stack.push(p);
  }
  return out;
}

function withoutEdgesInto(g: Digraph, drop: ReadonlySet<string>): Digraph {
  const parents = new Map<string, readonly string[]>();
  const children = new Map<string, readonly string[]>();
  const childLists = new Map<string, string[]>(g.nodes.map((n) => [n, []]));
  for (const n of g.nodes) {
    const ps = drop.has(n) ? [] : [...g.parents.get(n)!];
    parents.set(n, ps);
    for (const p of ps) childLists.get(p)?.push(n);
  }
  for (const n of g.nodes) children.set(n, [...childLists.get(n)!].sort());
  return { nodes: g.nodes, parents, children };
}

function withoutEdgesOutOf(g: Digraph, drop: ReadonlySet<string>): Digraph {
  const parents = new Map<string, readonly string[]>();
  const children = new Map<string, readonly string[]>();
  const childLists = new Map<string, string[]>(g.nodes.map((n) => [n, []]));
  for (const n of g.nodes) {
    const ps = [...g.parents.get(n)!].filter((p) => !drop.has(p));
    parents.set(n, ps);
    for (const p of ps) childLists.get(p)?.push(n);
  }
  for (const n of g.nodes) children.set(n, [...childLists.get(n)!].sort());
  return { nodes: g.nodes, parents, children };
}

/**
 * d-separation by the moralized ancestral graph: take the ancestral set of
 * X ∪ Y ∪ Z, marry co-parents, drop directions, delete Z, and ask whether X
 * still reaches Y.
 */
export function dSeparated(
  g: Digraph,
  x: readonly string[],
  y: readonly string[],
  z: readonly string[],
): { separated: boolean; reason: string; witness?: string[] } {
  const xs = [...new Set(x)].filter((n) => g.nodes.includes(n));
  const ys = [...new Set(y)].filter((n) => g.nodes.includes(n));
  const zs = new Set(z);
  if (!xs.length || !ys.length) {
    return { separated: false, reason: 'd-separation needs at least one node on each side' };
  }
  if (xs.some((n) => ys.includes(n))) {
    return { separated: false, reason: 'the two sides share a node' };
  }
  const keep = new Set<string>();
  const stack = [...xs, ...ys, ...zs];
  while (stack.length) {
    const n = stack.pop()!;
    if (keep.has(n)) continue;
    keep.add(n);
    for (const p of g.parents.get(n) ?? []) stack.push(p);
  }
  const adj = new Map<string, Set<string>>();
  for (const n of keep) adj.set(n, new Set());
  const link = (a: string, b: string): void => {
    if (a === b) return;
    adj.get(a)?.add(b);
    adj.get(b)?.add(a);
  };
  for (const n of keep) {
    const ps = (g.parents.get(n) ?? []).filter((p) => keep.has(p));
    for (const p of ps) link(n, p);
    for (let i = 0; i < ps.length; i += 1) {
      for (let j = i + 1; j < ps.length; j += 1) link(ps[i]!, ps[j]!);
    }
  }
  for (const zz of zs) adj.delete(zz);
  for (const set of adj.values()) for (const zz of zs) set.delete(zz);
  const prev = new Map<string, string | null>();
  const queue = [...xs];
  for (const s of xs) prev.set(s, null);
  let hit: string | null = null;
  while (queue.length) {
    const n = queue.shift()!;
    if (ys.includes(n)) {
      hit = n;
      break;
    }
    for (const m of adj.get(n) ?? []) {
      if (prev.has(m)) continue;
      prev.set(m, n);
      queue.push(m);
    }
  }
  if (!hit) {
    return {
      separated: true,
      reason: `{${x.join(', ')}} and {${y.join(', ')}} are d-separated by {${[...zs].sort().join(', ')}}`,
    };
  }
  const path: string[] = [];
  let cur: string | null = hit;
  while (cur) {
    path.unshift(cur);
    cur = prev.get(cur) ?? null;
  }
  return {
    separated: false,
    reason: `a path survives the moralized ancestral graph: ${path.join(' -- ')}`,
    witness: path,
  };
}

/* -------------------------------- compilation ----------------------------- */

/**
 * The SCM induces a Bayesian network over its endogenous and exogenous
 * variables: each noise is a root with its prior, each equation is a 0/1 CPT.
 */
export function compileScm(scm: Scm): { ok: true; model: BayesModel } | { ok: false; reason: string } {
  const valid = validateScm(scm);
  if (!valid.ok) return { ok: false, reason: valid.reason! };
  const vars: VariableSpec[] = scm.variables.map((v) => ({ name: v.name, values: [...v.values] }));
  for (const n of scm.noises) vars.push({ name: n.name, values: [...n.values] });
  const domains = new Map<string, readonly string[]>(vars.map((v) => [v.name, v.values]));
  const factors: Factor[] = [];
  for (const n of scm.noises) {
    const table: Record<string, ProbInput> = {};
    for (const value of n.values) table[value] = parseProb(n.mass[value] ?? 0)!;
    factors.push({ id: `noise:${n.name}`, scope: [n.name], table });
  }
  for (const eq of scm.equations) {
    const childDomain = domains.get(eq.variable)!;
    const noiseDomain = eq.noise === undefined ? [undefined] : [...domains.get(eq.noise)!];
    const scope = [...eq.parents, ...(eq.noise === undefined ? [] : [eq.noise]), eq.variable];
    const table: Record<string, ProbInput> = {};
    for (const pa of assignments(eq.parents, domains)) {
      for (const nv of noiseDomain) {
        const child = eq.table[eqKey(pa, nv)]!;
        const prefix = nv === undefined ? [...pa] : [...pa, nv];
        for (const cv of childDomain) {
          table[[...prefix, cv].join(EQ_SEP)] = cv === child ? 1 : 0;
        }
      }
    }
    factors.push({ id: `eq:${eq.variable}`, scope, table });
  }
  const model: BayesModel = {
    ...(scm.name ? { name: scm.name } : {}),
    variables: vars,
    factors,
    exogenous: scm.noises.map((n) => n.name),
  };
  const checked = validateModel(model);
  if (!checked.ok) return { ok: false, reason: `the compiled model is not valid: ${checked.reason}` };
  return { ok: true, model };
}

/* ------------------------------- the three layers ------------------------- */

/** Layer 1: P(query | evidence) on the compiled network. */
export function observe(scm: Scm, query: string, evidence: Record<string, string> = {}): InferenceResult {
  const compiled = compileScm(scm);
  if (!compiled.ok) return { ok: false, reason: compiled.reason };
  return infer(compiled.model, query, evidence);
}

/**
 * Layer 2: graph surgery. The structural factor of every intervened variable
 * is removed and replaced by a point mass: delete every arrow into X and set
 * X = x, changing nothing else.
 */
export function mutilate(
  scm: Scm,
  interventions: Record<string, string>,
): { ok: true; model: BayesModel } | { ok: false; reason: string } {
  const compiled = compileScm(scm);
  if (!compiled.ok) return compiled;
  const domains = new Map(compiled.model.variables.map((v) => [v.name, v.values] as const));
  const noiseNames = new Set(scm.noises.map((n) => n.name));
  const intervened = new Set<string>();
  for (const [v, val] of Object.entries(interventions)) {
    const dom = domains.get(v);
    if (!dom) return { ok: false, reason: `cannot intervene on unknown variable ${v}` };
    if (noiseNames.has(v)) {
      return { ok: false, reason: `cannot intervene on the exogenous noise ${v}; condition on it instead` };
    }
    if (!dom.includes(val)) return { ok: false, reason: `${val} is not a value of ${v}` };
    intervened.add(v);
  }
  const factors = compiled.model.factors.filter((f) => {
    const id = f.id ?? '';
    return !(id.startsWith('eq:') && intervened.has(id.slice(3)));
  });
  for (const [v, val] of Object.entries(interventions)) {
    const table: Record<string, ProbInput> = {};
    for (const x of domains.get(v)!) table[x] = x === val ? 1 : 0;
    factors.push({ id: `do:${v}`, scope: [v], table });
  }
  const model: BayesModel = { ...compiled.model, factors };
  const checked = validateModel(model);
  if (!checked.ok) return { ok: false, reason: `the mutilated model is invalid: ${checked.reason}` };
  return { ok: true, model };
}

/** P(query | do(do), evidence) — the interventional distribution. */
export function interventional(
  scm: Scm,
  interventions: Record<string, string>,
  query: string,
  evidence: Record<string, string> = {},
): InferenceResult {
  const cut = mutilate(scm, interventions);
  if (!cut.ok) return { ok: false, reason: cut.reason };
  return infer(cut.model, query, evidence);
}

/**
 * Deterministic propagation of one fixed exogenous world: action and
 * prediction halves of a counterfactual, and the honest way to answer a query
 * that fixes a noise term.
 */
export function propagate(
  scm: Scm,
  interventions: Record<string, string> = {},
  noiseAssign: Record<string, string> = {},
): { ok: true; values: Record<string, string> } | { ok: false; reason: string } {
  const topo = topoOrder(scm);
  if (!topo.ok) return { ok: false, reason: `the structural equations are cyclic (${topo.cycle.join(' -> ')})` };
  const eqByVar = new Map(scm.equations.map((e) => [e.variable, e] as const));
  const values: Record<string, string> = {};
  for (const [v, val] of Object.entries(interventions)) {
    if (!scm.variables.some((x) => x.name === v)) {
      return { ok: false, reason: `cannot intervene on unknown variable ${v}` };
    }
    values[v] = val;
  }
  for (const v of topo.order) {
    if (Object.prototype.hasOwnProperty.call(values, v)) continue;
    const eq = eqByVar.get(v);
    if (!eq) return { ok: false, reason: `no structural equation for ${v}` };
    for (const p of eq.parents) {
      if (!Object.prototype.hasOwnProperty.call(values, p)) {
        return { ok: false, reason: `parent ${p} of ${v} has no value` };
      }
    }
    const nv = eq.noise === undefined ? undefined : noiseAssign[eq.noise];
    if (eq.noise !== undefined && nv === undefined) {
      return { ok: false, reason: `no value for the exogenous noise ${eq.noise}` };
    }
    const key = eqKey(eq.parents.map((p) => values[p]!), nv);
    const val = eq.table[key];
    if (val === undefined) {
      return { ok: false, reason: `the equation for ${v} has no entry for ${JSON.stringify(key)}` };
    }
    values[v] = val;
  }
  return { ok: true, values };
}

export interface CounterfactualWorld {
  noise: Record<string, string>;
  weight: Rational;
  values: Record<string, string>;
  queryValue: string;
}

export interface CounterfactualResult {
  ok: boolean;
  reason?: string;
  query?: string;
  distribution?: Record<string, { p: Rational; probability: number }>;
  /** Every exogenous world that carried mass, with its abduction weight. */
  worlds?: CounterfactualWorld[];
  /** Consistency axiom Y_x = Y when X = x, checked against every world. */
  consistency?: { ok: boolean; violations: string[] };
  explanation?: string;
}

/**
 * Layer 3: abduction (posterior over noises given evidence), action (do),
 * prediction (deterministic propagation per world). The answer is the exact
 * weighted sum over exogenous worlds, returned with those worlds for audit.
 */
export function counterfactual(
  scm: Scm,
  opts: { query: string; evidence?: Record<string, string>; do?: Record<string, string> },
): CounterfactualResult {
  const compiled = compileScm(scm);
  if (!compiled.ok) return { ok: false, reason: compiled.reason };
  const noiseNames = scm.noises.map((n) => n.name);
  const evidence = opts.evidence ?? {};
  for (const ev of Object.keys(evidence)) {
    if (noiseNames.includes(ev)) {
      return {
        ok: false,
        reason: `evidence on the exogenous noise ${ev} is not a counterfactual; fix it with propagate() instead`,
      };
    }
  }
  const abduction = inferJoint(compiled.model, noiseNames, evidence);
  if (!abduction.ok) return { ok: false, reason: abduction.reason };
  const worlds: CounterfactualWorld[] = [];
  const acc = new Map<string, Rational>();
  const violations: string[] = [];
  for (const a of abduction.assignments ?? []) {
    if (a.p.num <= 0n) continue;
    const noise: Record<string, string> = {};
    for (const n of noiseNames) noise[n] = a.assignment[n]!;
    const factual = propagate(scm, {}, noise);
    if (!factual.ok) return { ok: false, reason: factual.reason };
    const run = propagate(scm, opts.do ?? {}, noise);
    if (!run.ok) return { ok: false, reason: run.reason };
    const qv = run.values[opts.query];
    if (qv === undefined) return { ok: false, reason: `${opts.query} is not an endogenous variable of this SCM` };
    const agrees = Object.entries(opts.do ?? {}).every(([k, v]) => factual.values[k] === v);
    if (agrees && factual.values[opts.query] !== qv) {
      violations.push(`world ${JSON.stringify(noise)}: the intervention agrees with the facts but ${opts.query} differs`);
    }
    acc.set(qv, addR(acc.get(qv) ?? rat(0n, 1n), a.p));
    worlds.push({ noise, weight: a.p, values: run.values, queryValue: qv });
  }
  let total = rat(0n, 1n);
  for (const p of acc.values()) total = addR(total, p);
  if (total.num <= 0n) return { ok: false, reason: 'the evidence has zero probability under this SCM' };
  const distribution: Record<string, { p: Rational; probability: number }> = {};
  for (const [v, raw] of acc) {
    const p = divR(raw, total);
    distribution[v] = { p, probability: Number(formatRational(p, 6)) };
  }
  worlds.sort((a, b) => cmpR(b.weight, a.weight) || JSON.stringify(a.noise).localeCompare(JSON.stringify(b.noise)));
  return {
    ok: true,
    query: opts.query,
    distribution,
    worlds,
    consistency: { ok: violations.length === 0, violations },
    explanation: `${worlds.length} exogenous world${worlds.length === 1 ? '' : 's'} carry the evidence; the query is their exact weighted sum`,
  };
}

/* ------------------------- identification by adjustment -------------------- */

export type EffectDistribution = Record<string, { p: Rational; probability: number }>;

/** The backdoor criterion, checked before any formula is evaluated. */
export function backdoorHolds(
  g: Digraph,
  x: string,
  y: string,
  z: readonly string[],
): { holds: boolean; reason: string } {
  const desc = descendants(g, x);
  const bad = z.filter((n) => desc.has(n));
  if (bad.length) return { holds: false, reason: `${bad.join(', ')} is a descendant of ${x}` };
  const sep = dSeparated(withoutEdgesOutOf(g, new Set([x])), [x], [y], z);
  return { holds: sep.separated, reason: sep.reason };
}

function* combinationsLazy<T>(items: readonly T[], size: number): Generator<T[]> {
  if (size < 0 || size > items.length) return;
  const idx: number[] = [];
  function* walk(start: number): Generator<T[]> {
    if (idx.length === size) {
      yield idx.map((i) => items[i]!);
      return;
    }
    for (let i = start; i <= items.length - (size - idx.length); i += 1) {
      idx.push(i);
      yield* walk(i + 1);
      idx.pop();
    }
  }
  yield* walk(0);
}

export function backdoorSets(
  scm: Scm,
  x: string,
  y: string,
  opts: { maxCardinality?: number; maxSets?: number; observed?: readonly string[] } = {},
): { ok: boolean; reason?: string; sets?: string[][] } {
  const g = graphOf(scm);
  if (!g.nodes.includes(x) || !g.nodes.includes(y)) return { ok: false, reason: 'unknown variable' };
  const desc = descendants(g, x);
  const allowed = opts.observed ? new Set(opts.observed) : null;
  const candidates = g.nodes
    .filter((n) => n !== x && n !== y && !desc.has(n) && (!allowed || allowed.has(n)))
    .sort();
  const maxCard = Math.max(0, Math.min(5, Math.floor(opts.maxCardinality ?? 3)));
  const limit = Math.max(1, Math.min(64, Math.floor(opts.maxSets ?? 8)));
  const sets: string[][] = [];
  for (let size = 0; size <= maxCard && sets.length < limit; size += 1) {
    for (const combo of combinationsLazy(candidates, size)) {
      if (backdoorHolds(g, x, y, combo).holds) {
        sets.push(combo);
        if (sets.length >= limit) break;
      }
    }
  }
  return { ok: true, sets };
}

/**
 * P(y | do(x)) = Σ_z P(y | x, z) P(z), valid exactly when Z satisfies the
 * backdoor criterion; positivity is checked, not assumed.
 */
export function backdoorAdjustment(
  scm: Scm,
  x: string,
  y: string,
  z: readonly string[],
  xValue: string,
): { ok: boolean; reason?: string; distribution?: EffectDistribution; adjustmentSet?: string[] } {
  const compiled = compileScm(scm);
  if (!compiled.ok) return { ok: false, reason: compiled.reason };
  const g = graphOf(scm);
  const holds = backdoorHolds(g, x, y, z);
  if (!holds.holds) return { ok: false, reason: holds.reason };
  const domains = new Map(compiled.model.variables.map((v) => [v.name, v.values] as const));
  const yDomain = domains.get(y);
  if (!yDomain) return { ok: false, reason: `unknown variable ${y}` };
  if (!domains.get(x)?.includes(xValue)) return { ok: false, reason: `${xValue} is not a value of ${x}` };
  const joint = inferJoint(compiled.model, [...z], {});
  if (!joint.ok) return { ok: false, reason: joint.reason };
  const jointYZ = inferJoint(compiled.model, [y, ...z], { [x]: xValue });
  if (!jointYZ.ok) {
    return {
      ok: false,
      reason: `the adjustment is inapplicable: ${jointYZ.reason} (P(${y}|${x},z) is undefined for some stratum)`,
    };
  }
  const byZ = new Map<string, Map<string, Rational>>();
  for (const row of jointYZ.assignments ?? []) {
    const zKey = z.map((name) => row.assignment[name] ?? '').join(EQ_SEP);
    let bucket = byZ.get(zKey);
    if (!bucket) { bucket = new Map(); byZ.set(zKey, bucket); }
    const yv = row.assignment[y] ?? '';
    bucket.set(yv, addR(bucket.get(yv) ?? rat(0n, 1n), row.p));
  }
  const acc = new Map<string, Rational>();
  let covered = rat(0n, 1n);
  for (const za of joint.assignments ?? []) {
    if (za.p.num <= 0n) continue;
    const zKey = z.map((name) => za.assignment[name] ?? '').join(EQ_SEP);
    const weighted = byZ.get(zKey);
    let stratumMass = rat(0n, 1n);
    if (weighted) for (const v of yDomain) stratumMass = addR(stratumMass, weighted.get(v) ?? rat(0n, 1n));
    if (stratumMass.num <= 0n) {
      const ev: Record<string, string> = { [x]: xValue };
      for (const name of z) ev[name] = za.assignment[name]!;
      return {
        ok: false,
        reason: `the adjustment is inapplicable: P(${y}|${x},z) is undefined in the stratum ${JSON.stringify(ev)}`,
      };
    }
    for (const v of yDomain) {
      const pYZ = weighted?.get(v) ?? rat(0n, 1n);
      const p = divR(pYZ, stratumMass);
      acc.set(v, addR(acc.get(v) ?? rat(0n, 1n), mulR(za.p, p)));
    }
    covered = addR(covered, za.p);
  }
  if (cmpR(covered, rat(1n, 1n)) !== 0) {
    return { ok: false, reason: `the adjustment weights sum to ${formatRational(covered)}, not 1` };
  }
  const distribution: EffectDistribution = {};
  for (const v of yDomain) {
    const p = acc.get(v) ?? rat(0n, 1n);
    distribution[v] = { p, probability: Number(formatRational(p, 6)) };
  }
  return { ok: true, distribution, adjustmentSet: [...z] };
}

/** The front-door criterion for a mediator set M. */
export function frontDoorHolds(
  g: Digraph,
  x: string,
  y: string,
  m: readonly string[],
): { holds: boolean; reason: string } {
  if (!m.length) return { holds: false, reason: 'the mediator set is empty' };
  if (m.includes(x) || m.includes(y)) return { holds: false, reason: 'the mediator set must not contain X or Y' };
  const blocked = new Set(m);
  if (hasDirectedPath(g, x, y, blocked)) {
    return { holds: false, reason: `a directed path from ${x} to ${y} avoids {${m.join(', ')}}` };
  }
  const sep = dSeparated(withoutEdgesOutOf(g, new Set([x])), [x], [...m], []);
  if (!sep.separated) {
    return { holds: false, reason: `${x} and {${m.join(', ')}} are d-connected once ${x}'s outgoing edges are removed: ${sep.reason}` };
  }
  for (const mm of m) {
    const bd = backdoorHolds(g, mm, y, [x]);
    if (!bd.holds) return { holds: false, reason: `{${x}} does not block the backdoor from ${mm} to ${y}: ${bd.reason}` };
  }
  return { holds: true, reason: `{${m.join(', ')}} satisfies the front-door criterion for ${x} → ${y}` };
}

function hasDirectedPath(g: Digraph, from: string, to: string, blocked: ReadonlySet<string>): boolean {
  const seen = new Set<string>();
  const stack = [from];
  while (stack.length) {
    const n = stack.pop()!;
    for (const c of g.children.get(n) ?? []) {
      if (c === to) return true;
      if (blocked.has(c) || seen.has(c)) continue;
      seen.add(c);
      stack.push(c);
    }
  }
  return false;
}

/**
 * P(y | do(x)) = Σ_m P(m | x) Σ_{x'} P(y | m, x') P(x').
 * Valid exactly when the front-door criterion holds and positivity does not
 * fail; both are checked.
 */
export function frontDoorAdjustment(
  scm: Scm,
  x: string,
  y: string,
  m: readonly string[],
  xValue: string,
): { ok: boolean; reason?: string; distribution?: EffectDistribution; mediators?: string[] } {
  const compiled = compileScm(scm);
  if (!compiled.ok) return { ok: false, reason: compiled.reason };
  const g = graphOf(scm);
  const holds = frontDoorHolds(g, x, y, m);
  if (!holds.holds) return { ok: false, reason: holds.reason };
  const domains = new Map(compiled.model.variables.map((v) => [v.name, v.values] as const));
  const yDomain = domains.get(y)!;
  if (!domains.get(x)?.includes(xValue)) return { ok: false, reason: `${xValue} is not a value of ${x}` };
  const px = infer(compiled.model, x, {});
  if (!px.ok) return { ok: false, reason: px.reason };
  const mGiven = inferJoint(compiled.model, [...m], { [x]: xValue });
  if (!mGiven.ok) return { ok: false, reason: mGiven.reason };
  const acc = new Map<string, Rational>();
  let covered = rat(0n, 1n);
  for (const ma of mGiven.assignments ?? []) {
    if (ma.p.num <= 0n) continue;
    covered = addR(covered, ma.p);
    const inner = new Map<string, Rational>();
    let innerMass = rat(0n, 1n);
    for (const xv of domains.get(x)!) {
      const wx = px.distribution?.[xv]?.p ?? rat(0n, 1n);
      if (wx.num <= 0n) continue;
      const ev: Record<string, string> = { [x]: xv };
      for (const name of m) ev[name] = ma.assignment[name]!;
      const cond = infer(compiled.model, y, ev);
      if (!cond.ok) {
        // A zero-probability (m, x') stratum contributes zero joint mass; only
        // fail when the stratum has positive probability but conditioning fails.
        const mm = inferJoint(compiled.model, [...m], { [x]: xv });
        const pM = mm.ok ? mm.assignments?.find((a) => m.every((name) => a.assignment[name] === ma.assignment[name]))?.p : undefined;
        if (!pM || pM.num > 0n) {
          return { ok: false, reason: `the front-door formula is undefined in stratum ${JSON.stringify(ev)}: ${cond.reason}` };
        }
        innerMass = addR(innerMass, wx);
        continue;
      }
      for (const v of yDomain) {
        const p = cond.distribution?.[v]?.p ?? rat(0n, 1n);
        inner.set(v, addR(inner.get(v) ?? rat(0n, 1n), mulR(wx, p)));
      }
      innerMass = addR(innerMass, wx);
    }
    if (cmpR(innerMass, rat(1n, 1n)) !== 0) {
      return {
        ok: false,
        reason: `the front-door inner sum covers ${formatRational(innerMass)} of the ${x} distribution; positivity fails`,
      };
    }
    for (const [v, p] of inner) acc.set(v, addR(acc.get(v) ?? rat(0n, 1n), mulR(ma.p, p)));
  }
  if (cmpR(covered, rat(1n, 1n)) !== 0) {
    return { ok: false, reason: `the mediator distribution given do(${x}=${xValue}) sums to ${formatRational(covered)}` };
  }
  const distribution: EffectDistribution = {};
  for (const v of yDomain) {
    const p = acc.get(v) ?? rat(0n, 1n);
    distribution[v] = { p, probability: Number(formatRational(p, 6)) };
  }
  return { ok: true, distribution, mediators: [...m] };
}

export interface Identification {
  ok: boolean;
  reason?: string;
  method?: 'backdoor' | 'front-door';
  adjustmentSet?: string[];
  distribution?: EffectDistribution;
}

/**
 * Try backdoor then front-door over observed variables, smallest set first.
 * If neither applies, say so: ID and partial-identification bounds are not
 * implemented here.
 */
export function identifyEffect(
  scm: Scm,
  x: string,
  y: string,
  xValue: string,
  opts: { observed?: readonly string[]; maxCardinality?: number; maxMediators?: number } = {},
): Identification {
  const sets = backdoorSets(scm, x, y, opts);
  if (!sets.ok) return { ok: false, reason: sets.reason };
  for (const z of sets.sets ?? []) {
    const res = backdoorAdjustment(scm, x, y, z, xValue);
    if (res.ok) return { ok: true, method: 'backdoor', adjustmentSet: z, distribution: res.distribution };
  }
  const g = graphOf(scm);
  const allowed = opts.observed ? new Set(opts.observed) : null;
  const candidates = g.nodes
    .filter((n) => n !== x && n !== y && (!allowed || allowed.has(n)))
    .sort();
  const maxMed = Math.max(1, Math.min(3, Math.floor(opts.maxMediators ?? 2)));
  for (let size = 1; size <= maxMed; size += 1) {
    for (const m of combinations(candidates, size)) {
      const res = frontDoorAdjustment(scm, x, y, m, xValue);
      if (res.ok) return { ok: true, method: 'front-door', adjustmentSet: m, distribution: res.distribution };
    }
  }
  return {
    ok: false,
    reason:
      `no backdoor set up to cardinality ${Math.max(0, Math.min(5, Math.floor(opts.maxCardinality ?? 3)))} and ` +
      `no front-door set up to cardinality ${maxMed} identifies the effect of ${x} on ${y}; ` +
      'the ID algorithm and bounds for partial identification are not implemented',
  };
}

/* -------------------------------- do-calculus ----------------------------- */

export type DoCalculusRule = 1 | 2 | 3;

export interface DoCalculusVerdict {
  rule: DoCalculusRule;
  applies: boolean;
  condition: string;
  reason: string;
}

/**
 * Pearl's three rules, checked graphically via d-separation in the mutilated
 * graphs, with the separating set or surviving path shown.
 */
export function doCalculusRule(
  scm: Scm,
  rule: DoCalculusRule,
  x: readonly string[],
  y: readonly string[],
  z: readonly string[],
  w: readonly string[] = [],
): DoCalculusVerdict {
  const base = graphOf(scm);
  const xs = new Set(x);
  const zw = [...new Set(z)].filter((n) => !w.includes(n));
  if ([...xs].some((n) => zw.includes(n))) {
    return { rule, applies: false, condition: '', reason: 'the intervened set and the exchanged set must be disjoint' };
  }
  let g = base;
  let label = '';
  if (rule === 1) {
    g = withoutEdgesInto(base, xs);
    label = 'G with the arrows into X deleted';
  } else if (rule === 2) {
    g = withoutEdgesOutOf(withoutEdgesInto(base, xs), new Set(zw));
    label = 'G with the arrows into X and out of Z(W) deleted';
  } else {
    g = withoutEdgesInto(withoutEdgesInto(base, xs), new Set(zw));
    label = 'G with the arrows into X and into Z(W) deleted';
  }
  const cond = [...new Set([...x, ...w])];
  const sep = dSeparated(g, y, z, cond);
  const condition = `(Y ⟂ Z | X, W) in ${label}`;
  return {
    rule,
    applies: sep.separated,
    condition,
    reason: sep.separated ? `the rule applies: ${sep.reason}` : `the rule does not apply: ${sep.reason}`,
  };
}

/* ------------------------------- effect sizes ----------------------------- */

/** Σ_v value(v) · P(v | do(do)), with values supplied by the caller. */
export function interventionalMean(
  scm: Scm,
  interventions: Record<string, string>,
  target: string,
  valueOf: Record<string, Rational>,
): { ok: boolean; reason?: string; mean?: Rational; probability?: number } {
  const res = interventional(scm, interventions, target);
  if (!res.ok) return { ok: false, reason: res.reason };
  let mean = rat(0n, 1n);
  for (const [v, cell] of Object.entries(res.distribution ?? {})) {
    const weight = valueOf[v];
    if (!weight) return { ok: false, reason: `no numeric value supplied for ${target}=${v}` };
    mean = addR(mean, mulR(weight, cell.p));
  }
  return { ok: true, mean, probability: Number(formatRational(mean, 6)) };
}

/**
 * E[Y | do(X = treatment)] − E[Y | do(X = control)]. Default codomain {0,1};
 * supply valueOf for other numeric codings.
 */
export function averageTreatmentEffect(
  scm: Scm,
  x: string,
  y: string,
  opts?: { treatment?: string; control?: string; codomain?: Record<string, Rational> } & Record<string, unknown>,
): {
  ok: boolean;
  reason?: string;
  effect?: Rational;
  probability?: number;
  treated?: Rational;
  control?: Rational;
} {
  const treatment = opts?.treatment ?? '1';
  const control = opts?.control ?? '0';
  const supplied = opts ? (opts as Record<string, unknown>).valueOf : undefined;
  const valueOf = (supplied && typeof supplied === 'object' && !Array.isArray(supplied))
    ? supplied as Record<string, Rational>
    : (opts?.codomain ?? { '0': rat(0n, 1n), '1': rat(1n, 1n) });
  const t = interventionalMean(scm, { [x]: treatment }, y, valueOf);
  if (!t.ok) return { ok: false, reason: t.reason };
  const c = interventionalMean(scm, { [x]: control }, y, valueOf);
  if (!c.ok) return { ok: false, reason: c.reason };
  const effect = subR(t.mean!, c.mean!);
  return {
    ok: true,
    effect,
    probability: Number(formatRational(effect, 6)),
    treated: t.mean,
    control: c.mean,
  };
}

/* ----------------------------- partial ID -------------------------------- */

export interface ManskiObservations {
  /** P(Y=1 | X=treatment). */
  p1?: ProbInput;
  /** P(Y=1 | X=control). */
  p0?: ProbInput;
  /** P(X=treatment). */
  pi?: ProbInput;
  /** Aliases accepted for review/client convenience. */
  pX1?: ProbInput;
  treatmentShare?: ProbInput;
}

export interface ManskiScmOptions {
  treatment?: string;
  control?: string;
  /** Outcome value treated as Y=1; defaults to the second binary domain value. */
  outcomeHigh?: string;
}

export interface ManskiBoundsResult {
  ok: boolean;
  reason?: string;
  lower?: Rational;
  upper?: Rational;
  width?: Rational;
  treated?: Rational;
  control?: Rational;
  treatmentShare?: Rational;
  probability?: number;
  bounds?: { lower: Rational; upper: Rational; width: Rational };
  explanation?: string;
}

function manskiFromRates(p1: Rational, p0: Rational, pi: Rational): ManskiBoundsResult {
  const one = rat(1n, 1n);
  const fail = (reason: string): ManskiBoundsResult => ({ ok: false, reason });
  for (const [name, value] of [['p1', p1], ['p0', p0], ['pi', pi]] as const) {
    if (value.num < 0n || cmpR(value, one) > 0) return fail(`Manski bound input ${name} must be in [0,1]`);
  }
  const q = subR(one, pi);
  // No-assumption bounds: E[Y(1)] in [pi*p1, pi*p1 + q], E[Y(0)] in [q*p0, q*p0 + pi].
  const lower = subR(mulR(pi, subR(p1, one)), mulR(q, p0));
  const upper = subR(addR(mulR(pi, p1), q), mulR(q, p0));
  const width = subR(upper, lower);
  const probability = Number(formatRational(mulR(addR(lower, upper), rat(1n, 2n)), 6));
  return {
    ok: true,
    lower,
    upper,
    width,
    treated: p1,
    control: p0,
    treatmentShare: pi,
    probability,
    bounds: { lower, upper, width },
    explanation: `no-assumption binary Manski ATE bounds [${lower.num}/${lower.den}, ${upper.num}/${upper.den}] (width ${width.num}/${width.den})`,
  };
}

/**
 * Manski (1990) partial-identification bounds for the average treatment effect
 * with binary treatment and outcome, without confounding assumptions. With
 * p1=P(Y=1|X=treatment), p0=P(Y=1|X=control), pi=P(X=treatment):
 *   ATE in [pi*(p1-1) - (1-pi)*p0, pi*p1 + (1-pi)*(1-p0)]
 * and the width is exactly 1. Accepts an SCM, observed rates, or (p1,p0,pi).
 */
export function manskiBounds(scm: Scm, x: string, y: string, opts?: ManskiScmOptions): ManskiBoundsResult;
export function manskiBounds(obs: ManskiObservations): ManskiBoundsResult;
export function manskiBounds(p1: ProbInput, p0: ProbInput, pi: ProbInput): ManskiBoundsResult;
export function manskiBounds(
  first: Scm | ManskiObservations | ProbInput,
  second?: string | ProbInput,
  third?: string | ProbInput,
  opts: ManskiScmOptions = {},
): ManskiBoundsResult {
  const isScm = Boolean(first && typeof first === 'object' && 'equations' in first);
  if (isScm) {
    const scm = first as Scm;
    if (typeof second !== 'string' || typeof third !== 'string') {
      return { ok: false, reason: 'manskiBounds(scm, x, y) requires treatment and outcome variable names' };
    }
    const xVar = second;
    const yVar = third;
    const domainOf = (name: string): readonly string[] | null => {
      for (const v of scm.variables) if (v.name === name) return v.values;
      return null;
    };
    const xVals = domainOf(xVar);
    const yVals = domainOf(yVar);
    if (!xVals || !yVals) return { ok: false, reason: 'treatment or outcome variable is not in the SCM' };
    const treatment = opts.treatment ?? (xVals.includes('1') ? '1' : xVals[xVals.length - 1]);
    const control = opts.control ?? (xVals.includes('0') ? '0' : xVals[0]);
    if (!xVals.includes(treatment) || !xVals.includes(control) || treatment === control) {
      return { ok: false, reason: `binary treatment values not found for ${xVar}` };
    }
    if (xVals.length !== 2) return { ok: false, reason: 'Manski binary-treatment bounds require a binary treatment variable' };
    if (yVals.length !== 2) return { ok: false, reason: 'Manski binary-outcome bounds require a binary outcome variable' };
    const outcomeHigh = opts.outcomeHigh ?? yVals[1]!;
    const px = observe(scm, xVar, {});
    if (!px.ok || !px.distribution?.[treatment]) {
      return { ok: false, reason: px.reason || `cannot observe treatment share for ${xVar}` };
    }
    const py1 = observe(scm, yVar, { [xVar]: treatment });
    const py0 = observe(scm, yVar, { [xVar]: control });
    if (!py1.ok || !py0.ok || !py1.distribution?.[outcomeHigh] || !py0.distribution?.[outcomeHigh]) {
      return { ok: false, reason: py1.reason || py0.reason || `cannot observe outcome probabilities for ${yVar}` };
    }
    return manskiFromRates(
      py1.distribution[outcomeHigh]!.p,
      py0.distribution[outcomeHigh]!.p,
      px.distribution[treatment]!.p,
    );
  }
  if (first && typeof first === 'object' && !('num' in first) && !('den' in first)) {
    const obs = first as ManskiObservations;
    const p1 = parseProb(obs.p1 ?? '');
    const p0 = parseProb(obs.p0 ?? '');
    const pi = parseProb(obs.pi ?? obs.pX1 ?? obs.treatmentShare ?? '');
    if (!p1 || !p0 || !pi) {
      return { ok: false, reason: 'Manski bounds require valid rational p1, p0 and pi/treatmentShare' };
    }
    return manskiFromRates(p1, p0, pi);
  }
  const p1 = parseProb(first as ProbInput);
  const p0 = parseProb(second as ProbInput);
  const pi = parseProb(third as ProbInput);
  if (!p1 || !p0 || !pi) return { ok: false, reason: 'Manski bounds require valid rational p1, p0 and pi' };
  return manskiFromRates(p1, p0, pi);
}

/* --------------------------------- journal -------------------------------- */

function probText(v: ProbInput): string {
  if (v && typeof v === 'object' && typeof (v as Rational).num === 'bigint') {
    const r = v as Rational;
    return `${r.num}/${r.den}`;
  }
  return String(v);
}

/** JSON-safe snapshot: every mass becomes an exact `num/den` string. */
export function scmToJson(scm: Scm): Record<string, unknown> {
  return {
    ...(scm.name ? { name: scm.name } : {}),
    variables: scm.variables.map((v) => ({ name: v.name, values: [...v.values] })),
    noises: scm.noises.map((n) => ({
      name: n.name,
      values: [...n.values],
      mass: Object.fromEntries(Object.entries(n.mass).map(([k, v]) => [k, probText(v)])),
    })),
    equations: scm.equations.map((e) => ({
      variable: e.variable,
      parents: [...e.parents],
      ...(e.noise === undefined ? {} : { noise: e.noise }),
      table: { ...e.table },
    })),
  };
}

export function scmFromJson(value: unknown): { ok: true; scm: Scm } | { ok: false; reason: string } {
  if (!value || typeof value !== 'object') return { ok: false, reason: 'the SCM must be an object' };
  const raw = value as Record<string, unknown>;
  const variables = Array.isArray(raw.variables) ? (raw.variables as VariableSpec[]) : [];
  const noises = Array.isArray(raw.noises) ? (raw.noises as NoiseSpec[]) : [];
  const equations = Array.isArray(raw.equations) ? (raw.equations as StructuralEquation[]) : [];
  const scm: Scm = {
    ...(typeof raw.name === 'string' && raw.name ? { name: raw.name } : {}),
    variables,
    noises,
    equations,
  };
  const valid = validateScm(scm);
  return valid.ok ? { ok: true, scm } : { ok: false, reason: valid.reason! };
}

/* ------------------------------- query facade ----------------------------- */

function jsonSafe(value: unknown): unknown {
  if (value && typeof value === 'object' && typeof (value as Rational).num === 'bigint'
    && typeof (value as Rational).den === 'bigint') {
    const r = value as Rational;
    return `${r.num}/${r.den}`;
  }
  if (Array.isArray(value)) return value.map(jsonSafe);
  if (value && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) out[k] = jsonSafe(v);
    return out;
  }
  return value;
}

function stringRecord(value: unknown): Record<string, string> | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
    if (v === null || v === undefined) return null;
    out[k] = String(v);
  }
  return out;
}

function stringList(value: unknown): string[] {
  if (Array.isArray(value)) return value.map(String).map((s) => s.trim()).filter(Boolean);
  if (typeof value === 'string') return value.split(',').map((s) => s.trim()).filter(Boolean);
  return [];
}

/**
 * JSON-safe facade for CLI/MCP/HTTP. Accepts `{scm, kind, ...}` where kind is
 * observe, intervene, counterfactual, identify or do-calculus, returns the same
 * exact result as the direct API with Rational fields as `num/den` strings.
 */
export function runCausalQuery(input: unknown): Record<string, unknown> {
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    return { ok: false, kind: 'unknown', reason: 'causal query must be a JSON object' };
  }
  const req = input as Record<string, unknown>;
  const parsed = scmFromJson(req.scm);
  const kindRaw = String(req.kind ?? 'identify').trim().toLowerCase().replace(/_/g, '-');
  if (!parsed.ok) return { ok: false, kind: kindRaw, reason: parsed.reason };
  const scm = parsed.scm;
  if (kindRaw === 'observe' || kindRaw === 'observational' || kindRaw === 'association') {
    const query = String(req.y ?? req.query ?? req.variable ?? '').trim();
    if (!query) return { ok: false, kind: kindRaw, reason: 'observe requires y (or query)' };
    const evidence = stringRecord(req.evidence ?? {});
    if (!evidence) return { ok: false, kind: kindRaw, reason: 'evidence must be an object of variable -> value' };
    return jsonSafe({ ...observe(scm, query, evidence), kind: kindRaw }) as Record<string, unknown>;
  }
  if (kindRaw === 'intervene' || kindRaw === 'intervention' || kindRaw === 'do') {
    const query = String(req.y ?? req.query ?? req.variable ?? '').trim();
    if (!query) return { ok: false, kind: kindRaw, reason: 'intervene requires y (or query)' };
    const interventions = stringRecord(req.do ?? req.interventions ?? req.doMap ?? {});
    if (!interventions) return { ok: false, kind: kindRaw, reason: 'do must be an object of variable -> value' };
    const evidence = stringRecord(req.evidence ?? {});
    if (!evidence) return { ok: false, kind: kindRaw, reason: 'evidence must be an object of variable -> value' };
    return jsonSafe({ ...interventional(scm, interventions, query, evidence), kind: kindRaw }) as Record<string, unknown>;
  }
  if (kindRaw === 'counterfactual') {
    const query = String(req.y ?? req.query ?? req.variable ?? '').trim();
    if (!query) return { ok: false, kind: kindRaw, reason: 'counterfactual requires y (or query)' };
    const evidence = stringRecord(req.evidence ?? {});
    if (!evidence) return { ok: false, kind: kindRaw, reason: 'evidence must be an object of variable -> value' };
    const interventions = stringRecord(req.do ?? req.interventions ?? req.doMap ?? {});
    if (!interventions) return { ok: false, kind: kindRaw, reason: 'do must be an object of variable -> value' };
    const res = counterfactual(scm, { query, evidence, do: interventions });
    return jsonSafe({ ...res, kind: kindRaw }) as Record<string, unknown>;
  }
  if (kindRaw === 'identify') {
    const x = String(req.x ?? '').trim();
    const y = String(req.y ?? req.query ?? '').trim();
    if (!x || !y) return { ok: false, kind: kindRaw, reason: 'identify requires x and y' };
    const observed = req.observed === undefined ? undefined : stringList(req.observed);
    const maxCardinality = req.maxCardinality === undefined ? undefined : Number(req.maxCardinality);
    const maxMediators = req.maxMediators === undefined ? undefined : Number(req.maxMediators);
    const res = identifyEffect(scm, x, y, String(req.value ?? req.xValue ?? '1'), {
      ...(observed ? { observed } : {}),
      ...(Number.isFinite(maxCardinality) ? { maxCardinality } : {}),
      ...(Number.isFinite(maxMediators) ? { maxMediators } : {}),
    });
    return jsonSafe({ ...res, kind: kindRaw }) as Record<string, unknown>;
  }
  if (kindRaw === 'do-calculus' || kindRaw === 'docalculus') {
    const rule = Number(req.rule ?? 2);
    if (rule !== 1 && rule !== 2 && rule !== 3) {
      return { ok: false, kind: kindRaw, reason: 'do-calculus rule must be 1, 2 or 3' };
    }
    const xs = stringList(req.x ?? req['x-set'] ?? req.xSet);
    const ys = stringList(req.y ?? req['y-set'] ?? req.ySet);
    const zs = stringList(req.z ?? req['z-set'] ?? req.zSet);
    const ws = stringList(req.w);
    if (!xs.length || !ys.length) {
      return { ok: false, kind: kindRaw, reason: 'do-calculus requires non-empty x and y sets' };
    }
    const verdict = doCalculusRule(scm, rule as DoCalculusRule, xs, ys, zs, ws);
    return jsonSafe({ ok: verdict.applies, kind: kindRaw, ...verdict }) as Record<string, unknown>;
  }
  if (kindRaw === 'ate') {
    const x = String(req.x ?? '').trim();
    const y = String(req.y ?? '').trim();
    if (!x || !y) return { ok: false, kind: kindRaw, reason: 'ate requires x and y' };
    const res = averageTreatmentEffect(scm, x, y, {
      ...(req.treatment !== undefined ? { treatment: String(req.treatment) } : {}),
      ...(req.control !== undefined ? { control: String(req.control) } : {}),
    });
    return jsonSafe({ ...res, kind: kindRaw }) as Record<string, unknown>;
  }
  return { ok: false, kind: kindRaw, reason: `unknown causal query kind '${kindRaw}' (try observe, intervene, counterfactual, identify, do-calculus)` };
}
