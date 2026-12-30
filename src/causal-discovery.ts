// Constraint-based causal discovery over an exact joint distribution.
//
// PC's logic does not need a p-value: given a joint distribution in exact
// arithmetic, conditional independence is a theorem. For every conditioning
// assignment with positive probability, check P(x,y|z) = P(x|z)P(y|z) by
// cross-multiplication. Skeleton, v-structures and Meek rules return a Markov
// equivalence class, never a claim about the true graph.
import { rat, addR, mulR, divR, cmpR, formatRational, type Rational } from './posterior.js';
import { inferJoint, type BayesModel } from './bayes.js';
import { EQ_SEP, assignments, combinations } from './causal.js';

export interface JointTable {
  vars: readonly string[];
  domains: Readonly<Record<string, readonly string[]>>;
  /** Key: values in `vars` order, joined by EQ_SEP. */
  p: Record<string, Rational>;
}

export function jointFromModel(model: BayesModel): { ok: true; joint: JointTable } | { ok: false; reason: string } {
  const names = model.variables.map((v) => v.name);
  let cells = 1;
  for (const v of model.variables) {
    cells *= v.values.length;
    if (cells > 65536) {
      return { ok: false, reason: `the joint over ${names.length} variable(s) has more than 65536 cells` };
    }
  }
  const res = inferJoint(model, names, {});
  if (!res.ok) return { ok: false, reason: res.reason ?? 'joint inference failed' };
  const domains: Record<string, readonly string[]> = {};
  for (const v of model.variables) domains[v.name] = v.values;
  const p: Record<string, Rational> = {};
  for (const a of res.assignments ?? []) {
    const key = names.map((n) => a.assignment[n]!).join(EQ_SEP);
    p[key] = addR(p[key] ?? rat(0n, 1n), a.p);
  }
  return { ok: true, joint: { vars: names, domains, p } };
}

/** A joint built from a dataset, with exact count/total masses. */
export function jointFromCounts(
  rows: ReadonlyArray<Record<string, string>>,
  domains: Readonly<Record<string, readonly string[]>>,
  vars: readonly string[],
): { ok: true; joint: JointTable } | { ok: false; reason: string } {
  if (!rows.length) return { ok: false, reason: 'no rows' };
  const counts = new Map<string, bigint>();
  for (const row of rows) {
    const key = vars.map((v) => row[v] ?? '').join(EQ_SEP);
    counts.set(key, (counts.get(key) ?? 0n) + 1n);
  }
  const total = BigInt(rows.length);
  const p: Record<string, Rational> = {};
  for (const [key, n] of counts) p[key] = rat(n, total);
  return { ok: true, joint: { vars, domains, p } };
}

/** Marginal over `names`, keyed by their values in `names` order. */
export function marginalMap(joint: JointTable, names: readonly string[]): Map<string, Rational> {
  const out = new Map<string, Rational>();
  const idx = names.map((n) => joint.vars.indexOf(n));
  for (const [key, prob] of Object.entries(joint.p)) {
    const vals = key.split(EQ_SEP);
    const sub = idx.map((i) => vals[i]!).join(EQ_SEP);
    out.set(sub, addR(out.get(sub) ?? rat(0n, 1n), prob));
  }
  return out;
}

export interface CiVerdict {
  independent: boolean;
  reason: string;
}

/** Exact conditional independence: X ⟂ Y | Z iff every positive stratum factorizes. */
export function ciTest(joint: JointTable, x: string, y: string, z: readonly string[]): CiVerdict {
  const zs = [...new Set(z)].sort();
  const dom = joint.domains;
  if (!dom[x] || !dom[y]) return { independent: false, reason: 'unknown variable' };
  if (x === y) return { independent: false, reason: 'a variable is not independent of itself' };
  const mZ = marginalMap(joint, zs);
  const mXZ = marginalMap(joint, [x, ...zs]);
  const mYZ = marginalMap(joint, [y, ...zs]);
  const mXYZ = marginalMap(joint, [x, y, ...zs]);
  const domMap = new Map(Object.entries(dom));
  for (const za of assignments(zs, domMap)) {
    const zKey = za.join(EQ_SEP);
    const pz = mZ.get(zKey) ?? rat(0n, 1n);
    if (pz.num <= 0n) continue;
    for (const xv of dom[x]!) {
      for (const yv of dom[y]!) {
        const pxyz = divR(mXYZ.get([xv, yv, ...za].join(EQ_SEP)) ?? rat(0n, 1n), pz);
        const pxz = divR(mXZ.get([xv, ...za].join(EQ_SEP)) ?? rat(0n, 1n), pz);
        const pyz = divR(mYZ.get([yv, ...za].join(EQ_SEP)) ?? rat(0n, 1n), pz);
        if (cmpR(pxyz, mulR(pxz, pyz)) !== 0) {
          return {
            independent: false,
            reason:
              `P(${x}=${xv}, ${y}=${yv} | ${zs.length ? zs.map((n, i) => `${n}=${za[i]}`).join(', ') : '∅'}) = ` +
              `${formatRational(pxyz)} but P(x|z)P(y|z) = ${formatRational(mulR(pxz, pyz))}`,
          };
        }
      }
    }
  }
  return { independent: true, reason: `${x} ⟂ ${y} | {${zs.join(', ')}} holds exactly in the joint` };
}

export interface SkeletonResult {
  ok: boolean;
  reason?: string;
  adjacency?: Record<string, string[]>;
  sepsets?: Record<string, string[]>;
}

/** PC skeleton: remove an edge as soon as some subset separates its ends. */
export function pcSkeleton(
  joint: JointTable,
  opts: { maxConditioning?: number } = {},
): SkeletonResult {
  const nodes = [...joint.vars].sort();
  const adj = new Map<string, Set<string>>();
  for (const a of nodes) adj.set(a, new Set(nodes.filter((b) => b !== a)));
  const sepsets = new Map<string, string[]>();
  const maxCond = Math.max(0, Math.min(6, Math.floor(opts.maxConditioning ?? 3)));
  const pairKey = (a: string, b: string): string => [a, b].sort().join('|');
  for (let depth = 0; depth <= maxCond; depth += 1) {
    for (const x of nodes) {
      for (const y of [...(adj.get(x) ?? [])].sort()) {
        if (!adj.get(x)?.has(y)) continue;
        let removed = false;
        for (const s of combinations([...(adj.get(x) ?? [])].filter((n) => n !== y).sort(), depth)) {
          if (ciTest(joint, x, y, s).independent) {
            adj.get(x)!.delete(y);
            adj.get(y)!.delete(x);
            sepsets.set(pairKey(x, y), s);
            removed = true;
            break;
          }
        }
        if (removed) continue;
        for (const s of combinations([...(adj.get(y) ?? [])].filter((n) => n !== x).sort(), depth)) {
          if (ciTest(joint, x, y, s).independent) {
            adj.get(x)!.delete(y);
            adj.get(y)!.delete(x);
            sepsets.set(pairKey(x, y), s);
            break;
          }
        }
      }
    }
  }
  const adjacency: Record<string, string[]> = {};
  for (const n of nodes) adjacency[n] = [...(adj.get(n) ?? [])].sort();
  const seps: Record<string, string[]> = {};
  for (const [k, v] of sepsets) seps[k] = [...v];
  return { ok: true, adjacency, sepsets: seps };
}

/** Orient every unshielded collider whose middle node is absent from the sepset. */
export function orientVStructures(
  adjacency: Readonly<Record<string, readonly string[]>>,
  sepsets: Readonly<Record<string, readonly string[]>>,
): { directed: Set<string>; reason: string } {
  const directed = new Set<string>();
  const nodes = Object.keys(adjacency).sort();
  const adj = (n: string): readonly string[] => adjacency[n] ?? [];
  const pairKey = (a: string, b: string): string => [a, b].sort().join('|');
  for (let i = 0; i < nodes.length; i += 1) {
    for (let j = i + 1; j < nodes.length; j += 1) {
      const a = nodes[i]!;
      const b = nodes[j]!;
      if (adj(a).includes(b)) continue;
      const sep = sepsets[pairKey(a, b)];
      if (!sep) continue;
      for (const z of nodes) {
        if (z === a || z === b) continue;
        if (!adj(a).includes(z) || !adj(b).includes(z)) continue;
        if (!sep.includes(z)) {
          directed.add(`${a}->${z}`);
          directed.add(`${b}->${z}`);
        }
      }
    }
  }
  return { directed, reason: `${directed.size} arrow(s) oriented from v-structures` };
}

/** Meek's R1-R3, applied to a fixed point, deterministically. */
export function meekRules(
  adjacency: Readonly<Record<string, readonly string[]>>,
  initial: ReadonlySet<string>,
): Set<string> {
  const directed = new Set(initial);
  const nodes = Object.keys(adjacency).sort();
  const adj = (n: string): readonly string[] => adjacency[n] ?? [];
  const has = (a: string, b: string): boolean => adj(a).includes(b);
  const arrow = (a: string, b: string): boolean => directed.has(`${a}->${b}`);
  const undirected = (a: string, b: string): boolean => has(a, b) && !arrow(a, b) && !arrow(b, a);
  let changed = true;
  while (changed) {
    changed = false;
    for (const a of nodes) {
      for (const b of nodes) {
        if (a === b) continue;
        // R1: a -> b, b - c, a and c non-adjacent => b -> c
        if (arrow(a, b)) {
          for (const c of nodes) {
            if (c === a || c === b) continue;
            if (undirected(b, c) && !has(a, c) && !has(c, a) && !arrow(c, b) && !arrow(b, c)) {
              directed.add(`${b}->${c}`);
              changed = true;
            }
          }
        }
        // R2: a -> c -> b and a - b => a -> b
        if (undirected(a, b)) {
          for (const c of nodes) {
            if (c === a || c === b) continue;
            if (arrow(a, c) && arrow(c, b)) {
              directed.add(`${a}->${b}`);
              changed = true;
              break;
            }
          }
        }
        // R3: a - b, a - c, a - d, c -> b, d -> b, c and d non-adjacent => a -> b
        if (undirected(a, b)) {
          const intoB = nodes.filter((c) => c !== a && c !== b && arrow(c, b) && undirected(a, c));
          let done = false;
          for (let i = 0; i < intoB.length && !done; i += 1) {
            for (let j = i + 1; j < intoB.length; j += 1) {
              const c = intoB[i]!;
              const d = intoB[j]!;
              if (!has(c, d) && !has(d, c)) {
                directed.add(`${a}->${b}`);
                changed = true;
                done = true;
                break;
              }
            }
          }
        }
      }
    }
  }
  return directed;
}

export interface DiscoveryResult {
  ok: boolean;
  reason?: string;
  skeleton?: Record<string, string[]>;
  sepsets?: Record<string, string[]>;
  directed?: string[];
  note?: string;
}

/** Marginalise a joint to a subset of variables, preserving exact probabilities. */
function projectJoint(joint: JointTable, vars: readonly string[]): JointTable {
  const idx = vars.map((v) => joint.vars.indexOf(v));
  const p: Record<string, Rational> = {};
  for (const [key, prob] of Object.entries(joint.p)) {
    const vals = key.split(EQ_SEP);
    const sub = idx.map((i) => vals[i]!).join(EQ_SEP);
    p[sub] = addR(p[sub] ?? rat(0n, 1n), prob);
  }
  const domains: Record<string, readonly string[]> = {};
  for (const v of vars) domains[v] = joint.domains[v]!;
  return { vars, domains, p };
}

/** Skeleton + v-structures + Meek, over an exact joint. */
export function discoverFromModel(
  model: BayesModel,
  opts: { maxConditioning?: number } = {},
): DiscoveryResult {
  const joint = jointFromModel(model);
  if (!joint.ok) return { ok: false, reason: joint.reason };
  const exogenous = new Set(model.exogenous ?? []);
  const observed = model.variables.map((v) => v.name).filter((n) => !exogenous.has(n));
  if (!observed.length) return { ok: false, reason: 'no observed variables to discover over' };
  const table = observed.length === joint.joint.vars.length
    ? joint.joint
    : projectJoint(joint.joint, observed);
  const sk = pcSkeleton(table, opts);
  if (!sk.ok) return { ok: false, reason: sk.reason };
  const v = orientVStructures(sk.adjacency!, sk.sepsets!);
  const directed = meekRules(sk.adjacency!, v.directed);
  return {
    ok: true,
    skeleton: sk.adjacency,
    sepsets: sk.sepsets,
    directed: [...directed].sort(),
    note:
      'constraint-based discovery over an exact joint; the output is a Markov equivalence class, not a proof of the true graph',
  };
}

/** The same pipeline over counted rows. */
export function discoverFromCounts(
  rows: ReadonlyArray<Record<string, string>>,
  domains: Readonly<Record<string, readonly string[]>>,
  vars: readonly string[],
  opts: { maxConditioning?: number } = {},
): DiscoveryResult {
  const joint = jointFromCounts(rows, domains, vars);
  if (!joint.ok) return { ok: false, reason: joint.reason };
  const sk = pcSkeleton(joint.joint, opts);
  if (!sk.ok) return { ok: false, reason: sk.reason };
  const v = orientVStructures(sk.adjacency!, sk.sepsets!);
  const directed = meekRules(sk.adjacency!, v.directed);
  return {
    ok: true,
    skeleton: sk.adjacency,
    sepsets: sk.sepsets,
    directed: [...directed].sort(),
    note: 'discovery from exact counts; the output is a Markov equivalence class',
  };
}
