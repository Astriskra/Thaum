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
      return { ok: false, reason: `the joint over ${names.length} variable${names.length === 1 ? '' : 's'} has more than 65536 cells` };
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
  let cells = 1;
  for (const v of vars) {
    cells *= domains[v]?.length ?? 0;
    if (cells > 65536) return { ok: false, reason: `the joint over ${vars.length} variable${vars.length === 1 ? '' : 's'} has more than 65536 cells` };
  }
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

interface DenseJoint {
  lcm: bigint;
  counts: bigint[];
  sizes: number[];
  strides: number[];
}

interface JointCaches {
  marginals: Map<string, Map<string, Rational>>;
  ci: Map<string, CiVerdict>;
  dense?: DenseJoint;
}
const JOINT_CACHES = new WeakMap<object, JointCaches>();
function jointCaches(joint: JointTable): JointCaches {
  const key = joint as unknown as object;
  let caches = JOINT_CACHES.get(key);
  if (!caches) {
    caches = { marginals: new Map(), ci: new Map() };
    JOINT_CACHES.set(key, caches);
  }
  return caches;
}

function denseJoint(joint: JointTable): DenseJoint {
  const caches = jointCaches(joint);
  if (caches.dense) return caches.dense;
  const vars = joint.vars;
  const sizes = vars.map((name) => joint.domains[name]?.length ?? 0);
  const cellCount = sizes.reduce((p, n) => p * n, 1);
  if (!Number.isFinite(cellCount) || cellCount > 65536) throw new RangeError('joint has more than 65536 cells');
  const strides = new Array<number>(vars.length);
  let stride = 1;
  for (let i = vars.length - 1; i >= 0; i -= 1) {
    strides[i] = stride;
    stride *= sizes[i]!;
  }
  const indexByVar = vars.map((name) => {
    const map = new Map<string, number>();
    (joint.domains[name] ?? []).forEach((v, i) => map.set(v, i));
    return map;
  });
  const entries = Object.entries(joint.p);
  let lcm = 1n;
  for (const [, prob] of entries) {
    const d = prob.den;
    if (d <= 0n) continue;
    const a = lcm < 0n ? -lcm : lcm;
    const b = d;
    let x = a;
    let y = b;
    while (y) { [x, y] = [y, x % y]; }
    lcm = (lcm / x) * d;
  }
  if (lcm <= 0n) lcm = 1n;
  const counts = new Array<bigint>(cellCount).fill(0n);
  for (const [key, prob] of entries) {
    if (prob.num === 0n) continue;
    const vals = key ? key.split(EQ_SEP) : [];
    let idx = 0;
    let valid = true;
    for (let i = 0; i < vars.length; i += 1) {
      const pos = indexByVar[i]!.get(vals[i] ?? '');
      if (pos === undefined) { valid = false; break; }
      idx += pos * strides[i]!;
    }
    if (!valid || idx < 0 || idx >= cellCount) continue;
    counts[idx]! += prob.num * (lcm / prob.den);
  }
  const dense: DenseJoint = { lcm, counts, sizes, strides };
  caches.dense = dense;
  return dense;
}

/** Marginal over `names`, keyed by their values in `names` order. */
export function marginalMap(joint: JointTable, names: readonly string[]): Map<string, Rational> {
  const cache = jointCaches(joint).marginals;
  const cacheKey = names.join(EQ_SEP);
  const hit = cache.get(cacheKey);
  if (hit) return hit;
  const out = new Map<string, bigint>();
  const dense = denseJoint(joint);
  const idx = names.map((n) => joint.vars.indexOf(n));
  const doms = names.map((n) => joint.domains[n] ?? []);
  if (idx.some((i) => i < 0)) return new Map();
  for (let cell = 0; cell < dense.counts.length; cell += 1) {
    const count = dense.counts[cell]!;
    if (count === 0n) continue;
    const parts: string[] = [];
    for (let k = 0; k < names.length; k += 1) {
      const varIndex = idx[k]!;
      const pos = Math.floor(cell / dense.strides[varIndex]!) % dense.sizes[varIndex]!;
      parts.push(doms[k]![pos] ?? '');
    }
    const sub = parts.join(EQ_SEP);
    out.set(sub, (out.get(sub) ?? 0n) + count);
  }
  const rationals = new Map<string, Rational>();
  for (const [key, count] of out) rationals.set(key, rat(count, dense.lcm));
  cache.set(cacheKey, rationals);
  return rationals;
}

export interface CiVerdict {
  independent: boolean;
  reason: string;
}

/** Exact conditional independence: X ⟂ Y | Z iff every positive stratum factorizes. */
export function ciTest(joint: JointTable, x: string, y: string, z: readonly string[]): CiVerdict {
  const zs = [...new Set(z)].sort();
  const ciKey = `${[x, y].sort().join(EQ_SEP)}|${zs.join(EQ_SEP)}`;
  const cache = jointCaches(joint).ci;
  const cached = cache.get(ciKey);
  if (cached) return cached;
  const store = (verdict: CiVerdict): CiVerdict => {
    cache.set(ciKey, verdict);
    return verdict;
  };
  const dom = joint.domains;
  if (!dom[x] || !dom[y]) return store({ independent: false, reason: 'unknown variable' });
  if (x === y) return store({ independent: false, reason: 'a variable is not independent of itself' });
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
          return store({
            independent: false,
            reason:
              `P(${x}=${xv}, ${y}=${yv} | ${zs.length ? zs.map((n, i) => `${n}=${za[i]}`).join(', ') : '∅'}) = ` +
              `${formatRational(pxyz)} but P(x|z)P(y|z) = ${formatRational(mulR(pxz, pyz))}`,
          });
        }
      }
    }
  }
  return store({ independent: true, reason: `${x} ⟂ ${y} | {${zs.join(', ')}} holds exactly in the joint` });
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
    // PC-stable: conditioning sets for every pair at this depth come from the
    // adjacency snapshot taken before any edge removals at this depth.
    const snapshot = new Map<string, string[]>();
    for (const n of nodes) snapshot.set(n, [...(adj.get(n) ?? [])].sort());
    for (const x of nodes) {
      for (const y of snapshot.get(x) ?? []) {
        if (!adj.get(x)?.has(y)) continue;
        let removed = false;
        for (const s of combinations((snapshot.get(x) ?? []).filter((n) => n !== y), depth)) {
          if (ciTest(joint, x, y, s).independent) {
            adj.get(x)!.delete(y);
            adj.get(y)!.delete(x);
            sepsets.set(pairKey(x, y), s);
            removed = true;
            break;
          }
        }
        if (removed) continue;
        for (const s of combinations((snapshot.get(y) ?? []).filter((n) => n !== x), depth)) {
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
  return { directed, reason: `${directed.size} arrow${directed.size === 1 ? '' : 's'} oriented from v-structures` };
}

/** Meek's R1-R3, applied to a fixed point, deterministically using bitsets. */
export function meekRules(
  adjacency: Readonly<Record<string, readonly string[]>>,
  initial: ReadonlySet<string>,
): Set<string> {
  const nodes = Object.keys(adjacency).sort();
  const n = nodes.length;
  const index = new Map<string, number>();
  nodes.forEach((name, i) => index.set(name, i));
  const bit = (i: number): bigint => 1n << BigInt(i);
  const allMask = (1n << BigInt(n)) - 1n;
  const adjMask: bigint[] = nodes.map((name) => {
    let mask = 0n;
    for (const other of adjacency[name] ?? []) {
      const j = index.get(other);
      if (j !== undefined) mask |= bit(j);
    }
    return mask;
  });
  const outMask: bigint[] = new Array<bigint>(n).fill(0n);
  const inMask: bigint[] = new Array<bigint>(n).fill(0n);
  const addArrow = (from: number, to: number): boolean => {
    if (from === to) return false;
    const b = bit(to);
    if ((outMask[from]! & b) !== 0n) return false;
    outMask[from] = outMask[from]! | b;
    inMask[to] = inMask[to]! | bit(from);
    return true;
  };
  for (const edge of initial) {
    const at = edge.indexOf('->');
    if (at <= 0) continue;
    const a = index.get(edge.slice(0, at));
    const b = index.get(edge.slice(at + 2));
    if (a !== undefined && b !== undefined) addArrow(a, b);
  }
  const undirectedMask = (i: number): bigint =>
    adjMask[i]! & ~outMask[i]! & ~inMask[i]!;
  let changed = true;
  while (changed) {
    changed = false;
    // R1: a -> b, b - c, a and c non-adjacent => b -> c
    for (let b = 0; b < n; b += 1) {
      if (!inMask[b]) continue;
      let sources = inMask[b]!;
      while (sources) {
        const low = sources & -sources;
        const a = low.toString(2).length - 1;
        sources &= sources - 1n;
        let cand = undirectedMask(b) & ~adjMask[a]! & ~bit(a) & ~bit(b);
        while (cand) {
          const cbit = cand & -cand;
          const c = cbit.toString(2).length - 1;
          cand &= cand - 1n;
          if (addArrow(b, c)) changed = true;
        }
      }
    }
    // R2: a -> c -> b and a - b => a -> b
    for (let a = 0; a < n; a += 1) {
      let targets = undirectedMask(a);
      while (targets) {
        const bbit = targets & -targets;
        const b = bbit.toString(2).length - 1;
        targets &= targets - 1n;
        if ((outMask[a]! & inMask[b]!) !== 0n) {
          if (addArrow(a, b)) changed = true;
        }
      }
    }
    // R3: a - b, a - c, a - d, c -> b, d -> b, c and d non-adjacent => a -> b
    for (let a = 0; a < n; a += 1) {
      let targets = undirectedMask(a);
      while (targets) {
        const bbit = targets & -targets;
        const b = bbit.toString(2).length - 1;
        targets &= targets - 1n;
        const candidates = allMask & ~bit(a) & ~bit(b) & inMask[b]! & undirectedMask(a);
        if (!candidates) continue;
        let hasPair = false;
        let cset = candidates;
        while (cset && !hasPair) {
          const cbit = cset & -cset;
          const c = cbit.toString(2).length - 1;
          cset &= cset - 1n;
          const nonAdjacent = candidates & ~adjMask[c]! & ~bit(c);
          if (nonAdjacent) { hasPair = true; break; }
        }
        if (hasPair && addArrow(a, b)) changed = true;
      }
    }
  }
  const result = new Set<string>(initial);
  for (let a = 0; a < n; a += 1) {
    let targets = outMask[a]!;
    while (targets) {
      const bbit = targets & -targets;
      const b = bbit.toString(2).length - 1;
      targets &= targets - 1n;
      result.add(`${nodes[a]}->${nodes[b]}`);
    }
  }
  return result;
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
