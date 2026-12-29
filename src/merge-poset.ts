// Three-way merge as a span pushout over ordered base-line identities.
//
// Each side states which base lines it deletes/keeps and where it inserts new
// lines. Every side induces a total order on the tokens it emits. The pushout
// exists iff the union of those order relations is acyclic; each cycle is a
// conflict witness (the strongly-connected component's base lines). Tarjan's
// algorithm is deterministic and linear, and the topological order emits the
// merged text when no cycle exists.

export type Range = readonly [start: number, end: number];

export interface SideInsertion {
  /** Number of base lines before this insertion (0..base.length). */
  at: number;
  text: readonly string[];
  id?: string;
}

export interface SideClaims {
  keep?: readonly Range[];
  del?: readonly Range[];
  ins?: readonly SideInsertion[];
}

export interface PosetWitness {
  /** 1-based base line numbers participating in the cycle. */
  lines: number[];
  kind: 'order-cycle';
  tokens: string[];
}

export interface PosetMergeResult {
  ok: boolean;
  text: string;
  conflicts: PosetWitness[];
  order: string[];
}

function tokenForBase(index: number): string {
  return `b:${index}`;
}

interface SideGraph {
  tokens: string[];
  edges: Array<[string, string]>;
  texts: Map<string, string[]>;
  deleted: Set<number>;
  explicitKeep: Set<number>;
}

function sideGraph(baseLength: number, claims: SideClaims, side: 'ours' | 'theirs'): SideGraph {
  const deleted = new Set<number>();
  for (const [start, end] of claims.del ?? []) {
    const lo = Math.max(0, Math.min(baseLength, Math.floor(start)));
    const hi = Math.max(lo - 1, Math.min(baseLength - 1, Math.floor(end)));
    for (let i = lo; i <= hi; i += 1) deleted.add(i);
  }
  const keptOnly = claims.keep
    ? new Set<number>()
    : null;
  if (keptOnly) {
    for (const [start, end] of claims.keep!) {
      const lo = Math.max(0, Math.min(baseLength, Math.floor(start)));
      const hi = Math.max(lo - 1, Math.min(baseLength - 1, Math.floor(end)));
      for (let i = lo; i <= hi; i += 1) keptOnly.add(i);
    }
  }
  const explicitKeep = keptOnly ?? new Set<number>();
  const byAt = new Map<number, Array<{ token: string; lines: string[] }>>();
  (claims.ins ?? []).forEach((ins, i) => {
    const at = Math.max(0, Math.min(baseLength, Math.floor(ins.at)));
    const token = `${side}:i:${ins.id ?? i}`;
    const list = byAt.get(at) ?? [];
    list.push({ token, lines: [...ins.text] });
    byAt.set(at, list);
  });
  const tokens: string[] = [];
  const texts = new Map<string, string[]>();
  for (let pos = 0; pos <= baseLength; pos += 1) {
    for (const insert of byAt.get(pos) ?? []) {
      tokens.push(insert.token);
      texts.set(insert.token, insert.lines);
    }
    if (pos < baseLength && !deleted.has(pos) && (!keptOnly || keptOnly.has(pos))) {
      tokens.push(tokenForBase(pos));
    }
  }
  const edges: Array<[string, string]> = [];
  for (let i = 0; i + 1 < tokens.length; i += 1) edges.push([tokens[i]!, tokens[i + 1]!]);
  return { tokens, edges, texts, deleted, explicitKeep };
}

/** Tarjan SCCs in deterministic node order. Returns components + their topo order. */
export function tarjanScc(
  nodes: readonly string[],
  edges: readonly (readonly [string, string])[],
): { components: string[][]; topo: string[] } {
  const adj = new Map<string, string[]>();
  for (const n of nodes) adj.set(n, []);
  for (const [a, b] of edges) {
    if (!adj.has(a)) adj.set(a, []);
    if (!adj.has(b)) adj.set(b, []);
    adj.get(a)!.push(b);
  }
  for (const list of adj.values()) list.sort();
  let index = 0;
  const idx = new Map<string, number>();
  const low = new Map<string, number>();
  const stack: string[] = [];
  const onStack = new Set<string>();
  const components: string[][] = [];
  const visit = (v: string): void => {
    idx.set(v, index);
    low.set(v, index);
    index += 1;
    stack.push(v);
    onStack.add(v);
    for (const w of adj.get(v) ?? []) {
      if (!idx.has(w)) {
        visit(w);
        low.set(v, Math.min(low.get(v)!, low.get(w)!));
      } else if (onStack.has(w)) {
        low.set(v, Math.min(low.get(v)!, idx.get(w)!));
      }
    }
    if (low.get(v) === idx.get(v)) {
      const comp: string[] = [];
      let w: string;
      do {
        w = stack.pop()!;
        onStack.delete(w);
        comp.push(w);
      } while (w !== v);
      comp.sort();
      components.push(comp);
    }
  };
  const allNodes = [...new Set([...adj.keys()])].sort();
  for (const n of allNodes) if (!idx.has(n)) visit(n);
  // Tarjan emits SCCs in reverse topological order; reverse to get source-first.
  const topo = [...components].reverse().flat();
  return { components, topo };
}

function tokenRank(token: string): number {
  if (token.startsWith('b:')) return Number(token.slice(2)) * 1000;
  return 1000 * 100000 + (token.startsWith('ours') ? 0 : 500000);
}

/** Merge side claims by checking the union of order relations for cycles. */
export function mergeByPoset(
  base: readonly string[],
  ours: SideClaims,
  theirs: SideClaims,
): PosetMergeResult {
  const a = sideGraph(base.length, ours, 'ours');
  const b = sideGraph(base.length, theirs, 'theirs');
  const nodes = [...new Set([...a.tokens, ...b.tokens])];
  const edges = [...a.edges, ...b.edges];
  const { components } = tarjanScc(nodes, edges);
  const conflicts: PosetWitness[] = [];
  for (const comp of components) {
    if (comp.length <= 1) continue;
    const lines = comp
      .filter((t) => t.startsWith('b:'))
      .map((t) => Number(t.slice(2)) + 1)
      .sort((x, y) => x - y);
    conflicts.push({ lines, kind: 'order-cycle', tokens: comp });
  }
  for (let i = 0; i < base.length; i += 1) {
    const ad = a.deleted.has(i);
    const bd = b.deleted.has(i);
    if (ad === bd) continue;
    if ((ad && b.explicitKeep.has(i)) || (bd && a.explicitKeep.has(i))) {
      conflicts.push({ lines: [i + 1], kind: 'order-cycle', tokens: [tokenForBase(i)] });
    }
  }
  if (conflicts.length) return { ok: false, text: '', conflicts, order: [] };
  // Concurrent insertions at the same boundary have no relative order in the
  // union of side orders. If both sides inserted different text there, the
  // pushout is not unique: report the tokens and the neighbouring base line.
  const aAt = new Map<number, string[]>();
  const bAt = new Map<number, string[]>();
  for (const ins of ours.ins ?? []) {
    const at = Math.max(0, Math.min(base.length, Math.floor(ins.at)));
    const list = aAt.get(at) ?? [];
    for (const line of ins.text) list.push(line);
    aAt.set(at, list);
  }
  for (const ins of theirs.ins ?? []) {
    const at = Math.max(0, Math.min(base.length, Math.floor(ins.at)));
    const list = bAt.get(at) ?? [];
    for (const line of ins.text) list.push(line);
    bAt.set(at, list);
  }
  for (const [at, al] of [...aAt.entries()].sort((x, y) => x[0] - y[0])) {
    const bl = bAt.get(at);
    if (!bl) continue;
    if (al.length === bl.length && al.every((line, i) => line === bl[i])) continue;
    const lines = at < base.length ? [at + 1] : [];
    conflicts.push({
      lines,
      kind: 'order-cycle',
      tokens: [...new Set([...a.tokens, ...b.tokens].filter((t) => t.includes(':i:')))].sort(),
    });
  }
  if (conflicts.length) return { ok: false, text: '', conflicts, order: [] };
  // Deterministic Kahn topological sort over singleton SCCs.
  const indeg = new Map<string, number>();
  const adj = new Map<string, string[]>();
  for (const n of nodes) { indeg.set(n, 0); adj.set(n, []); }
  for (const [x, y] of edges) {
    if (x === y) continue;
    adj.get(x)!.push(y);
    indeg.set(y, (indeg.get(y) ?? 0) + 1);
  }
  const ready = nodes.filter((n) => (indeg.get(n) ?? 0) === 0);
  ready.sort((x, y) => tokenRank(x) - tokenRank(y) || x.localeCompare(y));
  const order: string[] = [];
  while (ready.length) {
    const n = ready.shift()!;
    order.push(n);
    for (const m of adj.get(n) ?? []) {
      indeg.set(m, (indeg.get(m) ?? 1) - 1);
      if ((indeg.get(m) ?? 0) === 0) {
        ready.push(m);
        ready.sort((x, y) => tokenRank(x) - tokenRank(y) || x.localeCompare(y));
      }
    }
  }
  if (order.length !== nodes.length) {
    const remaining = nodes.filter((n) => !order.includes(n)).sort();
    return {
      ok: false,
      text: '',
      conflicts: [{ lines: [], kind: 'order-cycle', tokens: remaining }],
      order,
    };
  }
  const texts = new Map([...a.texts, ...b.texts]);
  const out: string[] = [];
  for (const token of order) {
    if (token.startsWith('b:')) out.push(base[Number(token.slice(2))] ?? '');
    else {
      const lines = texts.get(token) ?? [];
      for (const line of lines) out.push(line);
    }
  }
  return { ok: true, text: out.join('\n'), conflicts: [], order };
}
