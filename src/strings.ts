/** Locale-independent string ordering (UTF-16 code-unit order). */
export function cmpString(a: unknown, b: unknown): number {
  const x = String(a ?? '');
  const y = String(b ?? '');
  return x < y ? -1 : x > y ? 1 : 0;
}

/** Stable compare for tuples of primitive strings/default code-unit order. */
export function cmpStrings(a: readonly unknown[], b: readonly unknown[]): number {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i += 1) {
    const c = cmpString(a[i], b[i]);
    if (c !== 0) return c;
  }
  return a.length - b.length;
}
