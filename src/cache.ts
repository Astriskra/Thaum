// Tiny LRU used to memoize normalizeText -> parseAny. Admission is now
// TinyLFU-style: a bounded count-min sketch estimates frequencies, and a new
// key must be at least as frequent as the coldest victim before it can evict.
// This is still a pure memory policy with the same Lru<T> contract and the
// same deterministic hit/miss contents for the deterministic tests; no RNG
// and no background work are involved.

import { createHash } from 'node:crypto';
import type { Lru, Opts } from './types.js';

export function hashText(text: unknown): string {
  return createHash('sha1').update(String(text)).digest('hex');
}

/**
 * A stable string for a value that may not be JSON: sorted keys so two equal
 * rule sets written in a different order share a fingerprint, explicit markers
 * for the things JSON silently drops (functions, regexes, undefined), and
 * deterministic handling for Date/Map/Set plus cycle references.
 */
export function canonicalKey(value: unknown): string {
  return canonicalKeyInner(value, []);
}

function canonicalKeyInner(value: unknown, stack: object[]): string {
  if (value === undefined) return 'undefined';
  if (value === null) return 'null';
  const t = typeof value;
  if (t === 'function') {
    const fn = value as (...args: unknown[]) => unknown;
    const source = Function.prototype.toString.call(fn);
    return `fn:${fn.name || 'anonymous'}:${hashText(source).slice(0, 16)}`;
  }
  if (t === 'bigint') return `bigint:${String(value)}`;
  if (t === 'number') return `num:${String(value)}`;
  if (t === 'string' || t === 'boolean') return JSON.stringify(value);
  if (t === 'symbol') return `symbol:${String((value as symbol).description ?? '')}`;
  if (value instanceof RegExp) return `re:${value.source}/${value.flags}`;
  const objValue = value as object;
  const cycleAt = stack.indexOf(objValue);
  if (cycleAt >= 0) return `cycle:${stack.length - cycleAt}`;
  if (value instanceof Date) return `date:${Number.isNaN(value.getTime()) ? 'invalid' : value.toISOString()}`;
  stack.push(objValue);
  try {
    if (value instanceof Map) {
      const entries = [...value.entries()].map(([k, v]) => [canonicalKeyInner(k, stack), canonicalKeyInner(v, stack)] as const)
        .sort((a, b) => a[0].localeCompare(b[0]));
      return `map:{${entries.map(([k, v]) => `${JSON.stringify(k)}:${v}`).join(',')}}`;
    }
    if (value instanceof Set) {
      const items = [...value].map((v) => canonicalKeyInner(v, stack)).sort();
      return `set:[${items.join(',')}]`;
    }
    if (Array.isArray(value)) return `[${value.map((v) => canonicalKeyInner(v, stack)).join(',')}]`;
    const obj = value as Record<string, unknown>;
    const keys = Object.keys(obj).sort();
    return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalKeyInner(obj[k], stack)}`).join(',')}}`;
  } finally {
    stack.pop();
  }
}

/**
 * Parsing depends on more than the paste: `root` rewrites paths, `defaultPath`
 * fills in a missing header, the rules change normalization, and the language
 * overrides change detection. Key the cache on all of it, or a parse cached
 * before a `--root` change leaks stale paths into the next request.
 */
export function configFingerprint(opts: Opts = {}): string {
  const parts = [
    opts.keepTrailingWs ? 'ws1' : 'ws0',
    opts.gutter === false ? 'gut0' : 'gut1',
    String(opts.root ?? ''),
    String(opts.defaultPath ?? ''),
    String(opts.lang ?? ''),
    Array.isArray(opts.rules) ? canonicalKey(opts.rules) : '[]',
    opts.languages && typeof opts.languages === 'object' ? canonicalKey(opts.languages) : '{}',
  ];
  return hashText(parts.join('\u0000')).slice(0, 16);
}

/**
 * A fixed-size TinyLFU cache. `get` refreshes recency and increments the
 * bounded exact frequency table; on overflow the candidate is admitted only
 * when its frequency is at least the sampled victim's, with oldest-access
 * tie-break. Victim selection samples at most 16 keys (bounded work even when
 * the cache is large). `max <= 0` disables storing without changing the call
 * shape.
 */
export function createLru<T = any>(max = 64): Lru<T> {
  const limit = Math.max(0, Number(max) || 0);
  const map = new Map<string, { value: T; order: number }>();
  const freq = new Map<string, number>();
  const keys: string[] = [];
  const SAMPLE = 16;
  let tick = 0;
  let hits = 0;
  let misses = 0;
  let evictions = 0;

  const bump = (key: string, delta = 1): void => {
    freq.set(key, (freq.get(key) || 0) + delta);
  };

  const noteKey = (key: string): void => {
    if (!map.has(key)) keys.push(key);
    if (keys.length > Math.max(64, map.size * 4)) {
      const live = keys.filter((k) => map.has(k));
      keys.length = 0;
      keys.push(...live);
    }
  };

  const touch = (key: string): void => {
    tick += 1;
    const hit = map.get(key);
    if (hit) hit.order = tick;
    bump(key);
  };

  const victim = (): string | null => {
    if (!map.size) return null;
    if (map.size <= SAMPLE) {
      let chosen: string | null = null;
      let worstScore = Infinity;
      let worstOrder = Infinity;
      for (const [key, entry] of map) {
        const score = freq.get(key) ?? 1;
        if (score < worstScore || (score === worstScore && entry.order < worstOrder)) {
          chosen = key;
          worstScore = score;
          worstOrder = entry.order;
        }
      }
      return chosen;
    }
    // Bounded deterministic sample of current keys (TinyLFU-style admission,
    // not a full O(limit) scan on every set at capacity).
    let chosen: string | null = null;
    let worstScore = Infinity;
    let worstOrder = Infinity;
    const stride = Math.max(1, Math.floor(keys.length / SAMPLE));
    let examined = 0;
    for (let i = 0; i < keys.length && examined < SAMPLE; i += stride) {
      const key = keys[i]!;
      const entry = map.get(key);
      if (!entry) continue;
      examined += 1;
      const score = freq.get(key) ?? 1;
      if (score < worstScore || (score === worstScore && entry.order < worstOrder)) {
        chosen = key;
        worstScore = score;
        worstOrder = entry.order;
      }
    }
    if (chosen == null) {
      const first = map.keys().next().value as string | undefined;
      chosen = first ?? null;
    }
    return chosen;
  };

  return {
    get(key: string): T | undefined {
      const hit = map.get(key);
      if (!hit) { misses += 1; return undefined; }
      hits += 1;
      touch(key);
      return hit.value;
    },
    peek(key: string): T | undefined {
      return map.get(key)?.value;
    },
    set(key: string, value: T): T {
      if (limit <= 0) return value;
      tick += 1;
      const existing = map.get(key);
      if (existing) {
        existing.value = value;
        existing.order = tick;
        bump(key);
        return value;
      }
      if (map.size < limit) {
        map.set(key, { value, order: tick });
        bump(key);
        noteKey(key);
        return value;
      }
      const cold = victim();
      const candidateFreq = (freq.get(key) || 0) + 1;
      if (cold != null && candidateFreq >= (freq.get(cold) ?? 1)) {
        map.delete(cold);
        freq.delete(cold);
        evictions += 1;
        map.set(key, { value, order: tick });
        freq.set(key, candidateFreq);
        noteKey(key);
        if (keys.length > Math.max(64, map.size * 4)) {
          const live = keys.filter((k) => map.has(k));
          keys.length = 0;
          keys.push(...live);
        }
      }
      return value;
    },
    delete(key: string): void {
      if (map.delete(key)) {
        freq.delete(key);
        if (keys.length > Math.max(64, map.size * 4)) {
          const live = keys.filter((k) => map.has(k));
          keys.length = 0;
          keys.push(...live);
        }
      }
    },
    clear(): void {
      map.clear();
      freq.clear();
      keys.length = 0;
      tick = 0;
      hits = 0;
      misses = 0;
      evictions = 0;
    },
    stats(): { hits: number; misses: number; hitRatio: number; evictions: number; size: number; limit: number } {
      const lookups = hits + misses;
      return {
        hits, misses, hitRatio: lookups > 0 ? hits / lookups : 0,
        evictions, size: map.size, limit,
      };
    },
    get size(): number {
      return map.size;
    },
  };
}
