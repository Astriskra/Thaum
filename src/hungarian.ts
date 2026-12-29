// Exact Hungarian (Kuhn-Munkres) minimum-cost assignment over integer costs.
// Deterministic O(n^2 m) potentials algorithm; no floats, no randomness.

export interface Assignment {
  /** For each row i, the assigned column `assignment[i]`. */
  assignment: number[];
  cost: bigint;
}

export function hungarianMinCost(cost: readonly (readonly bigint[])[]): Assignment | null {
  const n = cost.length;
  if (!n) return { assignment: [], cost: 0n };
  if (cost.some((row) => row.length !== cost[0]!.length)) return null;
  const m = cost[0]!.length;
  if (n > m) return null;
  // 1-indexed potentials and matching arrays (quoted n,m are 0-indexed).
  const u: bigint[] = new Array(n + 1).fill(0n);
  const v: bigint[] = new Array(m + 1).fill(0n);
  const p: number[] = new Array(m + 1).fill(0);
  const way: number[] = new Array(m + 1).fill(0);
  for (let i = 1; i <= n; i += 1) {
    p[0] = i;
    let j0 = 0;
    const minv: Array<bigint | null> = new Array(m + 1).fill(null);
    const used: boolean[] = new Array(m + 1).fill(false);
    do {
      used[j0] = true;
      const i0 = p[j0]!;
      let delta: bigint | null = null;
      let j1 = 0;
      for (let j = 1; j <= m; j += 1) {
        if (used[j]) continue;
        const cur = cost[i0 - 1]![j - 1]! - u[i0]! - v[j]!;
        if (minv[j] === null || cur < minv[j]!) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (delta === null || minv[j]! < delta) {
          delta = minv[j]!;
          j1 = j;
        }
      }
      if (delta === null) return null;
      for (let j = 0; j <= m; j += 1) {
        if (used[j]) {
          u[p[j]!] = (u[p[j]!] ?? 0n) + delta;
          v[j] = (v[j] ?? 0n) - delta;
        } else if (minv[j] !== null) {
          minv[j] = minv[j]! - delta;
        }
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do {
      const j1 = way[j0]!;
      p[j0] = p[j1]!;
      j0 = j1;
    } while (j0 !== 0);
  }
  const assignment = new Array<number>(n).fill(-1);
  for (let j = 1; j <= m; j += 1) {
    const row = p[j]!;
    if (row >= 1 && row <= n) assignment[row - 1] = j - 1;
  }
  if (assignment.some((j) => j < 0)) return null;
  let total = 0n;
  for (let i = 0; i < n; i += 1) total += cost[i]![assignment[i]!]!;
  return { assignment, cost: total };
}
