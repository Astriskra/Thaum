// Reed-Solomon over GF(256) for journal row stripes.
//
// Each stripe of K journal lines is treated as K data shards padded to the
// longest line. M parity shards are systematic evaluations: parity_r =
// sum_i data_i * alpha^(r*i). Erasure decoding repairs up to M known-bad rows
// by solving the exact GF(256) linear system per byte; no probabilistic guess.

const PRIMITIVE = 0x11d;
const EXP = new Uint8Array(512);
const LOG = new Uint8Array(256);
{
  let x = 1;
  for (let i = 0; i < 255; i += 1) {
    EXP[i] = x;
    LOG[x] = i;
    x <<= 1;
    if (x & 0x100) x ^= PRIMITIVE;
  }
  for (let i = 255; i < 512; i += 1) EXP[i] = EXP[i - 255]!;
}

export function gfMul(a: number, b: number): number {
  if (a === 0 || b === 0) return 0;
  return EXP[(LOG[a]! + LOG[b]!) % 255]!;
}

export function gfDiv(a: number, b: number): number {
  if (a === 0) return 0;
  if (b === 0) throw new Error('division by zero in GF(256)');
  return EXP[(LOG[a]! + 255 - LOG[b]!) % 255]!;
}

export function gfPow(a: number, e: number): number {
  if (e === 0) return 1;
  if (a === 0) return 0;
  return EXP[(LOG[a]! * e) % 255]!;
}

function coef(r: number, i: number): number {
  // r=0 -> all ones; r=1 -> alpha^i, giving a Vandermonde parity matrix.
  return gfPow(2, r * i);
}

export interface StripeCode {
  parity: Uint8Array[];
}

export function encodeStripe(data: readonly Uint8Array[], parityCount = 2): StripeCode {
  const k = data.length;
  const len = data[0]?.length ?? 0;
  const parity: Uint8Array[] = [];
  for (let r = 0; r < parityCount; r += 1) {
    const out = new Uint8Array(len);
    for (let i = 0; i < k; i += 1) {
      const d = data[i]!;
      const c = coef(r, i);
      for (let p = 0; p < len; p += 1) out[p] = out[p]! ^ gfMul(d[p]!, c);
    }
    parity.push(out);
  }
  return { parity };
}

/**
 * Recover known-erased data shards from parity. `bad` are 0-based data shard
 * indices (all < data.length). Returns recovered full-size shards or null when
 * more than `parity.length` rows are missing/rank deficient.
 */
export function decodeStripeErasures(
  data: ReadonlyArray<Uint8Array | null>,
  parity: readonly Uint8Array[],
  bad: readonly number[],
): Uint8Array[] | null {
  const k = data.length;
  const m = parity.length;
  if (!k || bad.length > m) return null;
  const len = parity[0]?.length ?? data.find((d) => d)?.length ?? 0;
  const badSet = new Set(bad);
  if (badSet.size === 0) return data.map((d) => d ?? new Uint8Array(len));
  const good = data.map((d, i) => (badSet.has(i) ? null : (d ?? null)));
  const out: Uint8Array[] = [];
  for (let i = 0; i < k; i += 1) {
    if (badSet.has(i)) out.push(new Uint8Array(len));
    else out.push(good[i] ? new Uint8Array(good[i]!) : new Uint8Array(len));
  }
  const unknown = [...badSet].sort((a, b) => a - b);
  const e = unknown.length;
  const rows = Math.min(m, e);
  // Solve for each byte position with the first e parity equations.
  // Precompute inverse matrix of coefficients once (same across bytes).
  const mat: number[][] = [];
  for (let r = 0; r < rows; r += 1) {
    const row: number[] = [];
    for (let j = 0; j < e; j += 1) row.push(coef(r, unknown[j]!));
    mat.push(row);
  }
  const inv = invertMatrix(mat);
  if (!inv) return null;
  for (let p = 0; p < len; p += 1) {
    const rhs: number[] = [];
    for (let r = 0; r < rows; r += 1) {
      let v = parity[r]?.[p] ?? 0;
      for (let i = 0; i < k; i += 1) {
        if (badSet.has(i)) continue;
        const d = good[i];
        if (d) v ^= gfMul(d[p]!, coef(r, i));
      }
      rhs.push(v);
    }
    for (let j = 0; j < e; j += 1) {
      let v = 0;
      for (let r = 0; r < rows; r += 1) v ^= gfMul(inv[j]![r]!, rhs[r]!);
      out[unknown[j]!]![p] = v;
    }
  }
  return out;
}

function invertMatrix(matrix: number[][]): number[][] | null {
  const n = matrix.length;
  if (!n) return [];
  const a = matrix.map((row, i) => [...row, ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))]);
  for (let col = 0; col < n; col += 1) {
    let pivot = -1;
    for (let r = col; r < n; r += 1) {
      if (a[r]![col] !== 0) { pivot = r; break; }
    }
    if (pivot < 0) return null;
    if (pivot !== col) { const tmp = a[col]!; a[col] = a[pivot]!; a[pivot] = tmp; }
    const pv = a[col]![col]!;
    for (let j = 0; j < 2 * n; j += 1) a[col]![j] = gfDiv(a[col]![j]!, pv);
    for (let r = 0; r < n; r += 1) {
      if (r === col) continue;
      const f = a[r]![col]!;
      if (f === 0) continue;
      for (let j = 0; j < 2 * n; j += 1) a[r]![j] = a[r]![j]! ^ gfMul(f, a[col]![j]!);
    }
  }
  return a.map((row) => row.slice(n));
}
