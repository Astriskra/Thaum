// One canonical JSON serialization for every digest in Thaum.
//
// Sorted object keys, undefined/function-valued object fields omitted, arrays
// in order. Non-finite numbers and bigints are tagged so they cannot collide
// with null or with ordinary strings. Version is stamped into plan bodies and
// policy digests so a hash always cites the encoding it used.

import { createHash } from 'node:crypto';

export const CANONICAL_VERSION = 'canon-v2';

export function canonicalJson(value: unknown): string {
  if (value === null || value === undefined) return 'null';
  const t = typeof value;
  if (t === 'number') {
    const n = value as number;
    return Number.isFinite(n) ? JSON.stringify(n) : JSON.stringify(`\u0000nonfinite:${String(n)}`);
  }
  if (t === 'bigint') return JSON.stringify(`\u0000bigint:${String(value)}`);
  if (t === 'boolean' || t === 'string') {
    if (t === 'string') {
      const s = value as string;
      // Reserve the NUL prefix for tagged special values; escape user strings
      // that start with NUL so they can never collide with bigint/nonfinite tags.
      return JSON.stringify(s.charAt(0) === '\u0000' ? `\u0000s${s}` : s);
    }
    return JSON.stringify(value);
  }
  if (t === 'function' || t === 'symbol') return 'null';
  if (value instanceof Date) {
    const time = value.getTime();
    return JSON.stringify(`\u0000date:${Number.isFinite(time) ? value.toISOString() : 'invalid'}`);
  }
  if (value instanceof Set) {
    const items = [...value].map((v) => canonicalJson(v)).sort();
    return JSON.stringify(`\u0000set:${items.join(',')}`);
  }
  if (value instanceof Map) {
    const items = [...value.entries()]
      .map(([k, v]) => `${canonicalJson(k)}=>${canonicalJson(v)}`)
      .sort();
    return JSON.stringify(`\u0000map:${items.join(',')}`);
  }
  if (Array.isArray(value)) return `[${value.map((v) => canonicalJson(v)).join(',')}]`;
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj)
    .filter((k) => obj[k] !== undefined && typeof obj[k] !== 'function' && typeof obj[k] !== 'symbol')
    .sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalJson(obj[k])}`).join(',')}}`;
}

export function canonicalDigest(value: unknown): string {
  return createHash('sha256').update(canonicalJson(value)).digest('hex');
}

/** Small fixed vectors used by conformance tests and version checks. */
export const CANONICAL_VECTORS: ReadonlyArray<{ input: unknown; json: string }> = [
  { input: { b: 1, a: 2 }, json: '{"a":2,"b":1}' },
  { input: [{ z: 1, a: 2 }], json: '[{"a":2,"z":1}]' },
  { input: { a: undefined, b: 1 }, json: '{"b":1}' },
  { input: [undefined, null], json: '[null,null]' },
  { input: Number.NaN, json: '"\\u0000nonfinite:NaN"' },
];
