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
 * rule sets written in a different order share a fingerprint, and explicit
 * markers for the things JSON silently drops (functions, regexes, undefined)
 * so two *different* rule sets can never collide on `{}`.
 */
export function canonicalKey(value: unknown): string {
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
  if (Array.isArray(value)) return `[${value.map(canonicalKey).join(',')}]`;
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalKey(obj[k])}`).join(',')}}`;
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

const WIDTH = 4096;
const DEPTH = 4;

function fnv1a(text: string, seed: number): number {
  let hash = (2166136261 ^ seed) >>> 0;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 16777619) >>> 0;
  }
  return hash >>> 0;
}

class CountMinSketch {
  private readonly rows: Uint32Array[];
  private readonly width: number;
  private counters = 0;

  constructor(width = WIDTH, depth = DEPTH) {
    this.width = width;
    this.rows = Array.from({ length: depth }, () => new Uint32Array(width));
  }

  add(key: string, delta = 1): void {
    this.counters += 1;
    // Periodically halve counters so stale hot keys do not freeze admission.
    if (this.counters > 4096) {
      for (const row of this.rows) {
        for (let i = 0; i < row.length; i += 1) row[i] = row[i]! >> 1;
      }
      this.counters = 0;
    }
    for (let d = 0; d < this.rows.length; d += 1) {
      const idx = fnv1a(key, d + 1) % this.width;
      this.rows[d]![idx] = Math.min(0xffffffff, this.rows[d]![idx]! + delta);
    }
  }

  estimate(key: string): number {
    let min = 0xffffffff;
    for (let d = 0; d < this.rows.length; d += 1) {
      const idx = fnv1a(key, d + 1) % this.width;
      const v = this.rows[d]![idx]!;
      if (v < min) min = v;
    }
    return min;
  }
}

/**
 * A fixed-size TinyLFU cache. `get` refreshes recency and increments the
 * count-min estimate; on overflow the candidate is admitted only when its
 * estimated frequency is at least the victim's, with oldest-access tie-break.
 * `max <= 0` disables storing without changing the call shape.
 */
export function createLru<T = any>(max = 64): Lru<T> {
  const limit = Math.max(0, Number(max) || 0);
  const map = new Map<string, { value: T; order: number }>();
  const sketch = new CountMinSketch();
  let tick = 0;

  const touch = (key: string): void => {
    tick += 1;
    const hit = map.get(key);
    if (hit) hit.order = tick;
    sketch.add(key, 1);
  };

  const victim = (): string | null => {
    let chosen: string | null = null;
    let worstScore = Infinity;
    let worstOrder = Infinity;
    for (const [key, entry] of map) {
      const score = sketch.estimate(key);
      if (score < worstScore || (score === worstScore && entry.order < worstOrder)) {
        chosen = key;
        worstScore = score;
        worstOrder = entry.order;
      }
    }
    return chosen;
  };

  return {
    get(key: string): T | undefined {
      const hit = map.get(key);
      if (!hit) return undefined;
      touch(key);
      return hit.value;
    },
    set(key: string, value: T): T {
      if (limit <= 0) return value;
      tick += 1;
      sketch.add(key, 1);
      const existing = map.get(key);
      if (existing) {
        existing.value = value;
        existing.order = tick;
        return value;
      }
      if (map.size < limit) {
        map.set(key, { value, order: tick });
        return value;
      }
      const cold = victim();
      if (cold != null && sketch.estimate(key) >= sketch.estimate(cold)) {
        map.delete(cold);
        map.set(key, { value, order: tick });
      }
      return value;
    },
    delete(key: string): void {
      map.delete(key);
    },
    clear(): void {
      map.clear();
      tick = 0;
    },
    get size(): number {
      return map.size;
    },
  };
}
