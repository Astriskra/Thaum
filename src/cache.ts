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
const CANONICAL_FUNCTION_IDS = new WeakMap<object, number>();
let nextCanonicalFunctionId = 1;
const CANONICAL_SYMBOL_IDS = new Map<symbol, number>();
let nextCanonicalSymbolId = 1;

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
    let id = CANONICAL_FUNCTION_IDS.get(fn);
    if (id === undefined) { id = nextCanonicalFunctionId++; CANONICAL_FUNCTION_IDS.set(fn, id); }
    return `fn:${fn.name || 'anonymous'}:${hashText(source).slice(0, 16)}:${id}`;
  }
  if (t === 'bigint') return `bigint:${String(value)}`;
  if (t === 'number') return `num:${String(value)}`;
  if (t === 'string' || t === 'boolean') return JSON.stringify(value);
  if (t === 'symbol') {
    const sym = value as symbol;
    let id = CANONICAL_SYMBOL_IDS.get(sym);
    if (id === undefined) { id = nextCanonicalSymbolId++; CANONICAL_SYMBOL_IDS.set(sym, id); }
    return `symbol:${String(sym.description ?? '')}:${id}`;
  }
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

const CM_DEPTH = 4;

function nextPow2(value: number): number {
  let n = 1;
  while (n < value) n <<= 1;
  return n;
}

function cmIndices(key: string, width: number): [number, number, number, number] {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < key.length; i += 1) {
    const c = key.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ c, 0x85ebca6b) >>> 0;
  }
  const h3 = Math.imul(h1 ^ h2, 0xc2b2ae35) >>> 0;
  const h4 = Math.imul(h2 ^ (h1 >>> 1), 0x27d4eb2f) >>> 0;
  return [h1 % width, h2 % width, h3 % width, h4 % width];
}

class CountMinSketch {
  private readonly rows: Uint16Array[];
  private readonly width: number;
  private total = 0;

  constructor(width: number) {
    this.width = Math.max(64, nextPow2(width));
    this.rows = Array.from({ length: CM_DEPTH }, () => new Uint16Array(this.width));
  }

  inc(key: string): boolean {
    const indices = cmIndices(key, this.width);
    for (let d = 0; d < CM_DEPTH; d += 1) {
      const idx = indices[d]!;
      const row = this.rows[d]!;
      if (row[idx]! < 0xffff) row[idx]! += 1;
    }
    this.total += 1;
    if (this.total >= 4096) {
      for (const row of this.rows) {
        for (let i = 0; i < row.length; i += 1) row[i] = row[i]! >> 1;
      }
      this.total = 0;
      return true;
    }
    return false;
  }

  estimate(key: string): number {
    const indices = cmIndices(key, this.width);
    let min = 0xffff;
    for (let d = 0; d < CM_DEPTH; d += 1) {
      const value = this.rows[d]![indices[d]!]!;
      if (value < min) min = value;
    }
    return min;
  }

  clear(): void {
    for (const row of this.rows) row.fill(0);
    this.total = 0;
  }
}

/**
 * A fixed-size TinyLFU cache. `get` refreshes recency and increments the
 * bounded aged count-min sketch; on overflow the candidate is admitted only
 * when its estimated frequency is at least the sampled victim's, with
 * oldest-access tie-break. Victim selection samples at most 16 keys (bounded
 * work even when the cache is large). `max <= 0` disables storing without
 * changing the call shape.
 */
export function createLru<T = any>(max = 64): Lru<T> {
  const limit = Math.max(0, Number(max) || 0);
  const map = new Map<string, { value: T; order: number; freq: number }>();
  const freq = new CountMinSketch(Math.max(64, limit * 4));
  const liveKeys: string[] = [];
  const livePos = new Map<string, number>();
  const novelQueue: string[] = [];
  const windowSize = Math.max(1, Math.min(4, Math.floor(limit / 2) || 1));
  const SAMPLE = 16;
  let tick = 0;
  let hits = 0;
  let misses = 0;
  let evictions = 0;

  const bump = (key: string): void => {
    const halved = freq.inc(key);
    if (halved) {
      for (const entry of map.values()) entry.freq = Math.max(0, Math.floor(entry.freq / 2));
    }
  };

  const addLive = (key: string): void => {
    if (livePos.has(key)) return;
    livePos.set(key, liveKeys.length);
    liveKeys.push(key);
  };

  const removeLive = (key: string): void => {
    const novelAt = novelQueue.indexOf(key);
    if (novelAt >= 0) novelQueue.splice(novelAt, 1);
    const at = livePos.get(key);
    if (at === undefined) return;
    const last = liveKeys.pop()!;
    livePos.delete(key);
    if (at < liveKeys.length) {
      liveKeys[at] = last;
      livePos.set(last, at);
    }
  };

  const rememberNovel = (key: string, windowSize: number): void => {
    const oldAt = novelQueue.indexOf(key);
    if (oldAt >= 0) novelQueue.splice(oldAt, 1);
    novelQueue.push(key);
    while (novelQueue.length > windowSize) novelQueue.shift();
  };

  const touch = (key: string): void => {
    tick += 1;
    const hit = map.get(key);
    if (hit) {
      hit.order = tick;
      hit.freq += 1;
    }
    bump(key);
  };

  const victim = (): string | null => {
    if (!liveKeys.length) return null;
    let chosen: string | null = null;
    let worstScore = Infinity;
    let worstOrder = Infinity;
    const n = liveKeys.length;
    const take = Math.min(SAMPLE, n);
    for (let s = 0; s < take; s += 1) {
      const idx = n <= SAMPLE ? s : Math.floor((s * n) / SAMPLE);
      const key = liveKeys[idx]!;
      const entry = map.get(key);
      if (!entry) continue;
      // Victim frequency comes from the aged sketch (bounded), not the exact
      // per-entry counter, so long-lived hot keys cannot freeze admission.
      const score = freq.estimate(key);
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
        existing.freq += 1;
        bump(key);
        return value;
      }
      if (map.size < limit) {
        map.set(key, { value, order: tick, freq: 1 });
        addLive(key);
        rememberNovel(key, windowSize);
        bump(key);
        return value;
      }
      // Probation window: the newest inserted keys are protected briefly so novel
      // keys always get a trial, while older main-cache keys compete by aged
      // sketch frequency. This guarantees recent inserts survive and prevents
      // the cache from freezing after hot traffic.
      const leavingWindow = novelQueue.length >= windowSize ? novelQueue[0]! : null;
      if (leavingWindow !== null) novelQueue.shift();
      const protectedKeys = new Set(novelQueue);
      if (leavingWindow !== null) protectedKeys.add(key); // new key enters the window
      let victimKey: string | null = null;
      let worstScore = Infinity;
      let worstOrder = Infinity;
      const allKeys = [...liveKeys];
      const take = Math.min(SAMPLE, allKeys.length);
      for (let s = 0; s < take; s += 1) {
        const idx = allKeys.length <= SAMPLE ? s : Math.floor((s * allKeys.length) / SAMPLE);
        const candidateKey = allKeys[idx]!;
        if (candidateKey === key || protectedKeys.has(candidateKey)) continue;
        const entry = map.get(candidateKey);
        if (!entry) continue;
        const score = freq.estimate(candidateKey);
        if (score < worstScore || (score === worstScore && entry.order < worstOrder)) {
          victimKey = candidateKey;
          worstScore = score;
          worstOrder = entry.order;
        }
      }
      if (victimKey === null) victimKey = leavingWindow ?? victim();
      if (victimKey !== null && map.has(victimKey)) {
        map.delete(victimKey);
        removeLive(victimKey);
        evictions += 1;
        map.set(key, { value, order: tick, freq: 1 });
        addLive(key);
        rememberNovel(key, windowSize);
        bump(key);
      } else if (leavingWindow !== null) {
        rememberNovel(leavingWindow, windowSize);
      }
      return value;
    },
    delete(key: string): void {
      if (map.delete(key)) removeLive(key);
    },
    clear(): void {
      map.clear();
      freq.clear();
      liveKeys.length = 0;
      livePos.clear();
      novelQueue.length = 0;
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
