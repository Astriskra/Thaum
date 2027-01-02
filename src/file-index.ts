// One index per (file text, tier), built at most once and shared by every hunk,
// every re-anchor window and every read-back candidate that asks about it.
//
// Before this module, `locate` and `reanchorHunk` re-split the file, re-derived
// the tier key of *every* line and re-scanned the whole text once per candidate
// window: `maxContext x candidates` full passes, each of them allocating a
// string per line. Anchoring a single ambiguous hunk on a 20k-line file paid
// millions of temporary allocations. The work here is the same work, done once:
//
//   * `lines` and `lineStarts` are materialised once per text;
//   * each tier's key array and inverse map are built lazily, on first use, so
//     a file whose hunk matches exactly never pays for loose/collapsed/fuzzy;
//   * a tier query starts from the inverse map's candidate list for the first
//     target line instead of scanning every offset of the file;
//   * exact occurrence counting stops as soon as the caller has its answer
//     (callers need `0`, `1` or `>1`, never the total).
//
// Key collisions are never trusted: a candidate offset is confirmed by
// comparing the actual key sequence at that offset, exactly as the linear scan
// did. The index changes how candidates are *found*, not what counts as a match.

import type { LangProfile, LocateResult, Opts } from './types.js';
import { findTokenMatches, tokenKey } from './unify.js';

export type KeyFn = (line: string) => string;

/** Leading whitespace of a line. */
export const lead = (s: string): string => (s.match(/^[ \t]*/) || [''])[0];
export const collapse = (s: string): string => String(s).replace(/\s+/g, ' ').trim();
export const squash = (s: string): string => String(s).replace(/\s+/g, '');

const LOOSE: KeyFn = (s: string) => String(s).trim();
const COLLAPSED: KeyFn = collapse;
const FUZZY: KeyFn = squash;

/**
 * For an indentation-significant language a dedent is not "loose" whitespace:
 * it changes which block the line belongs to, so a `loose`/`collapsed` match
 * there would re-anchor a hunk into a different scope. Those tiers then require
 * the same leading whitespace. Blank lines carry no indentation of their own, so
 * they stay free to match.
 */
const withIndent = (keyFn: KeyFn) => (line: unknown): string => {
  const s = String(line);
  return s.trim() ? `${lead(s)}\u0000${keyFn(s)}` : '';
};

const INDENT_LOOSE: KeyFn = withIndent(LOOSE);
const INDENT_COLLAPSED: KeyFn = withIndent(COLLAPSED);

/** The key functions for one file, chosen by whether indentation is significant. */
export function keyFns(profile?: LangProfile | null): Record<string, KeyFn> {
  return profile?.indentSignificant
    ? { loose: INDENT_LOOSE, collapsed: INDENT_COLLAPSED, fuzzy: FUZZY }
    : { loose: LOOSE, collapsed: COLLAPSED, fuzzy: FUZZY };
}

/** How many placements `locate` will enumerate before it stops caring. */
const MAX_PLACEMENTS = 512;

/** How far the header's line number may drift before we stop trusting it. */
export const DRIFT_WINDOW = 200;

/** One tier's view of a file: CSR buckets over interned keys. */
export interface TierKeys {
  fn: KeyFn;
  /** Compatibility views, materialized lazily; hot paths use the CSR arrays. */
  keys: string[];
  byKey: Map<string, number[]>;
  readonly lineCount: number;
  /** Interned key id per line, parallel to `index.lines`. */
  readonly keyIds: Uint32Array;
  readonly distinctKeys: readonly string[];
  /** Offsets into `bucketItems` for each distinct key id (length distinct + 1). */
  readonly bucketStart: Uint32Array;
  /** Line numbers grouped by key id; each bucket is ascending. */
  readonly bucketItems: Uint32Array;
  readonly keyToId: ReadonlyMap<string, number>;
  /** CSR candidates for key id `id`, a zero-copy subarray view. */
  bucketRange(id: number): Uint32Array;
}

class CsrTierKeys implements TierKeys {
  readonly fn: KeyFn;
  readonly lineCount: number;
  readonly keyIds: Uint32Array;
  readonly distinctKeys: readonly string[];
  readonly bucketStart: Uint32Array;
  readonly bucketItems: Uint32Array;
  readonly keyToId: ReadonlyMap<string, number>;
  private cachedKeys?: string[];
  private cachedByKey?: Map<string, number[]>;

  constructor(fn: KeyFn, lines: readonly string[]) {
    this.fn = fn;
    this.lineCount = lines.length;
    const keyIds = new Uint32Array(lines.length);
    const distinct: string[] = [];
    const keyToId = new Map<string, number>();
    const counts: number[] = [];
    for (let i = 0; i < lines.length; i += 1) {
      const key = fn(lines[i]!);
      let id = keyToId.get(key);
      if (id === undefined) {
        id = distinct.length;
        keyToId.set(key, id);
        distinct.push(key);
        counts.push(0);
      }
      keyIds[i] = id;
      counts[id] = counts[id]! + 1;
    }
    const bucketStart = new Uint32Array(distinct.length + 1);
    let offset = 0;
    for (let id = 0; id < distinct.length; id += 1) {
      bucketStart[id] = offset;
      offset += counts[id]!;
    }
    bucketStart[distinct.length] = offset;
    const cursor = bucketStart.slice(0, distinct.length);
    const bucketItems = new Uint32Array(lines.length);
    for (let i = 0; i < lines.length; i += 1) {
      const id = keyIds[i]!;
      const pos = cursor[id]!;
      bucketItems[pos] = i;
      cursor[id] = pos + 1;
    }
    this.keyIds = keyIds;
    this.distinctKeys = distinct;
    this.bucketStart = bucketStart;
    this.bucketItems = bucketItems;
    this.keyToId = keyToId;
  }

  get keys(): string[] {
    if (!this.cachedKeys) {
      const keys = new Array<string>(this.lineCount);
      for (let i = 0; i < this.lineCount; i += 1) keys[i] = this.distinctKeys[this.keyIds[i]!]!;
      this.cachedKeys = keys;
    }
    return this.cachedKeys;
  }

  get byKey(): Map<string, number[]> {
    if (!this.cachedByKey) {
      const map = new Map<string, number[]>();
      for (let id = 0; id < this.distinctKeys.length; id += 1) {
        const from = this.bucketStart[id]!;
        const to = this.bucketStart[id + 1]!;
        const list = new Array<number>(to - from);
        for (let k = from; k < to; k += 1) list[k - from] = this.bucketItems[k]!;
        map.set(this.distinctKeys[id]!, list);
      }
      this.cachedByKey = map;
    }
    return this.cachedByKey;
  }

  bucketRange(id: number): Uint32Array {
    if (id < 0 || id >= this.distinctKeys.length) return EMPTY;
    return this.bucketItems.subarray(this.bucketStart[id]!, this.bucketStart[id + 1]!);
  }
}

/** A file text, indexed once. */
export interface FileIndex {
  readonly text: string;
  readonly lines: readonly string[];
  readonly lineStarts: Uint32Array;
  /** Build (or reuse) one tier's keys. */
  tier(name: string, fn: KeyFn): TierKeys;
  /** Line-start placements of `needle`, bounded by `cap`. */
  findExact(needle: string, cap?: number): number[];
  /** How many line-start placements of `needle` exist, bounded by `cap`. */
  countExact(needle: string, cap?: number): number;
  /** 0-based line whose start is the last one at or before `offset`. */
  lineOf(offset: number): number;
  /** Byte offset of the start of 0-based `line`. */
  offsetOf(line: number): number;
}

const EMPTY = new Uint32Array(0);

function buildLineStarts(text: string): Uint32Array {
  let lines = 1;
  for (let i = text.indexOf('\n'); i !== -1; i = text.indexOf('\n', i + 1)) lines += 1;
  // A file with more than 4 billion lines cannot be addressed by a Uint32Array;
  // fail loudly rather than silently returning an empty index.
  if (lines > 0xffffffff) throw new RangeError('file has more than 4,294,967,295 lines; cannot build a Uint32 line index');
  const starts = new Uint32Array(lines);
  let at = 0;
  for (let i = 0; i < lines; i += 1) {
    starts[i] = at;
    if (i + 1 < lines) at = text.indexOf('\n', at) + 1;
  }
  return starts;
}

class IndexedFile implements FileIndex {
  readonly text: string;
  readonly lines: string[];
  readonly lineStarts: Uint32Array;

  private readonly tiers = new Map<string, TierKeys>();

  constructor(text: string) {
    this.text = text;
    this.lines = text.split('\n');
    this.lineStarts = buildLineStarts(text);
  }

  tier(name: string, fn: KeyFn): TierKeys {
    const hit = this.tiers.get(name);
    if (hit && hit.fn === fn) return hit;
    const built = new CsrTierKeys(fn, this.lines);
    this.tiers.set(name, built);
    return built;
  }

  findExact(needle: string, cap = MAX_PLACEMENTS): number[] {
    const out: number[] = [];
    if (!needle) return out;
    const text = this.text;
    let i = 0;
    while ((i = text.indexOf(needle, i)) !== -1) {
      const line = this.lineOf(i);
      out.push(line);
      if (out.length >= cap) break;
      // Additional hits on this line are the same placement; jump to the next line.
      const nl = text.indexOf('\n', i);
      if (nl === -1) break;
      i = nl + 1;
    }
    return out;
  }

  countExact(needle: string, cap = MAX_PLACEMENTS): number {
    if (!needle) return 0;
    const text = this.text;
    let count = 0;
    let i = 0;
    while ((i = text.indexOf(needle, i)) !== -1) {
      count += 1;
      if (count >= cap) return count;
      const nl = text.indexOf('\n', i);
      if (nl === -1) break;
      i = nl + 1;
    }
    return count;
  }

  lineOf(offset: number): number {
    const starts = this.lineStarts;
    if (!starts.length) return 0;
    let lo = 0;
    let hi = starts.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (starts[mid] <= offset) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  offsetOf(line: number): number {
    const starts = this.lineStarts;
    if (!starts.length) return 0;
    const at = Math.max(0, Math.min(starts.length - 1, line | 0));
    return starts[at];
  }
}

/**
 * Index a file text. Callers that touch the same text repeatedly must hold on to
 * the result: building one is O(lines), and the whole point is that the second
 * hunk on a file pays nothing for the first hunk's work.
 */
export function indexOf(text: unknown): FileIndex {
  const s = String(text ?? '');
  if (!s.length) return new IndexedFile(s);
  const hit = INDEX_CACHE.get(s);
  if (hit) {
    INDEX_CACHE.delete(s);
    INDEX_CACHE.set(s, hit);
    return hit;
  }
  const built = new IndexedFile(s);
  if (s.length <= INDEX_CACHE_MAX_CHARS) {
    while (INDEX_CACHE.size >= INDEX_CACHE_LIMIT || INDEX_CACHE_CHARS + s.length > INDEX_CACHE_MAX_CHARS) {
      const oldest = INDEX_CACHE.keys().next().value;
      if (oldest === undefined) break;
      INDEX_CACHE_CHARS -= oldest.length;
      INDEX_CACHE.delete(oldest);
    }
    INDEX_CACHE.set(s, built);
    INDEX_CACHE_CHARS += s.length;
  }
  return built;
}

const INDEX_CACHE_LIMIT = 16;
const INDEX_CACHE_MAX_CHARS = 8 * 1024 * 1024;
const INDEX_CACHE = new Map<string, IndexedFile>();
let INDEX_CACHE_CHARS = 0;

const DEFAULT_TOKEN_KEY_FN: KeyFn = (line: string) => tokenKey(line, null);
const TOKEN_KEY_FNS = new WeakMap<object, KeyFn>();

function tokenKeyFn(profile?: LangProfile | null): KeyFn {
  if (!profile) return DEFAULT_TOKEN_KEY_FN;
  let fn = TOKEN_KEY_FNS.get(profile);
  if (!fn) {
    fn = (line: string) => tokenKey(line, profile);
    TOKEN_KEY_FNS.set(profile, fn);
  }
  return fn;
}

function tierMatchStarts(tier: TierKeys, want: readonly string[], cap = Infinity): number[] {
  const n = want.length;
  let anchor = -1;
  let anchorId = -1;
  let anchorLen = Infinity;
  const wantIds = new Int32Array(n);
  for (let j = 0; j < n; j += 1) {
    const id = tier.keyToId.get(want[j]!);
    if (id === undefined) return [];
    wantIds[j] = id;
    const len = tier.bucketStart[id + 1]! - tier.bucketStart[id]!;
    if (len < anchorLen) {
      anchor = j;
      anchorId = id;
      anchorLen = len;
    }
  }
  if (anchor < 0 || anchorId < 0) return [];
  const out: number[] = [];
  const items = tier.bucketItems;
  const from = tier.bucketStart[anchorId]!;
  const to = tier.bucketStart[anchorId + 1]!;
  for (let k = from; k < to; k += 1) {
    const candidate = items[k]!;
    const start = candidate - anchor;
    if (start < 0 || start + n > tier.lineCount) continue;
    let ok = true;
    for (let j = 0; j < n; j += 1) {
      if (tier.keyIds[start + j] !== wantIds[j]) { ok = false; break; }
    }
    if (ok) {
      out.push(start);
      if (out.length >= cap) break;
    }
  }
  out.sort((a, b) => a - b);
  return out;
}

/** Indices in `index` where `targetLines` matches under `fn`. */
export function tierIndicesOf(index: FileIndex, name: string, fn: KeyFn, targetLines: readonly string[]): number[] {
  const n = targetLines.length;
  if (!n || n > index.lines.length) return [];
  const tier = index.tier(name, fn);
  const want = targetLines.map((l) => fn(l));
  return tierMatchStarts(tier, want);
}

/** How many placements there are, stopping at `cap`. */
export function tierCount(
  index: FileIndex,
  name: string,
  fn: KeyFn,
  targetLines: readonly string[],
  cap = MAX_PLACEMENTS,
): number {
  const n = targetLines.length;
  if (!n || n > index.lines.length) return 0;
  const tier = index.tier(name, fn);
  const want = targetLines.map((l) => fn(l));
  const starts = tierMatchStarts(tier, want, cap);
  return Math.min(starts.length, cap);
}

/**
 * Token-level placements, indexed by the same trick: one token key per line,
 * cached on the index so the unified tier costs one lex per line per file rather
 * than one lex per line per window.
 */
export function tokenIndicesOf(
  index: FileIndex,
  targetLines: readonly string[],
  profile?: LangProfile | null,
): number[] {
  const n = targetLines.length;
  if (!n || n > index.lines.length) return [];
  // The profile decides how lines lex, so it is part of the tier's identity.
  const name = `token:${profile?.id ?? 'default'}`;
  const fn = tokenKeyFn(profile);
  const tier = index.tier(name, fn);
  const want = targetLines.map((l) => fn(l));
  return tierMatchStarts(tier, want);
}

/** Reference (unindexed) token search, kept for callers that hold no index. */
export function tokenIndicesByScan(
  lines: readonly string[],
  targetLines: readonly string[],
  profile?: LangProfile | null,
): number[] {
  return findTokenMatches(lines, targetLines, profile);
}

/**
 * The `@@ -N` header is a prior, not gospel. It decides only between candidates
 * the content match already produced, and only inside `driftWindow` lines; when
 * no candidate is that close the prior is discarded and content matching alone
 * decides. That is what turns "matches N regions" into a confident anchor for
 * the very common case of a repeated line (`}`, `return;`, a bare `import`).
 */
export function narrowByPrior(
  indices: readonly number[],
  priorLine: number | null,
  window: number,
): { start: number; drift: number } | null {
  if (!Number.isFinite(priorLine) || indices.length < 2) return null;
  let best: number | null = null;
  let drift = Infinity;
  for (const start of indices) {
    const d = Math.abs(start - (priorLine as number));
    if (d < drift) { drift = d; best = start; }
  }
  if (best == null || drift > window) return null;
  return { start: best, drift };
}

/** Where does oldString sit in the file, and how well does it match? */
export function locateIn(index: FileIndex, oldString: unknown, opts: Opts = {}): LocateResult {
  const old = String(oldString ?? '');
  if (!old) return { kind: 'context-free', count: 0, indices: [] };

  const prior = Number.isFinite(opts.startOld) ? Number(opts.startOld) - 1 : null;
  const window = Number.isFinite(opts.driftWindow) ? opts.driftWindow : DRIFT_WINDOW;
  const done = (kind: string, indices: number[]): LocateResult => {
    const narrowed = indices.length > 1 ? narrowByPrior(indices, prior, window) : null;
    const picked = narrowed ? [narrowed.start] : indices;
    const drift = prior != null && picked.length === 1 ? Math.abs(picked[0] - prior) : null;
    return {
      kind,
      count: picked.length,
      indices: picked,
      candidates: indices.length,
      prior: Boolean(narrowed),
      drift,
    };
  };

  const exactStarts = index.findExact(old);
  if (exactStarts.length) return done('exact', exactStarts);

  const oldLines = old.split('\n');
  const fns = keyFns(opts.profile);
  for (const kind of ['loose', 'collapsed'] as const) {
    const indices = tierIndicesOf(index, kind, fns[kind], oldLines);
    if (indices.length) return done(kind, indices);
  }
  if (opts.unify !== false) {
    const indices = tokenIndicesOf(index, oldLines, opts.profile);
    if (indices.length) return done('unified', indices);
  }
  if (opts.fuzzy) {
    const indices = tierIndicesOf(index, 'fuzzy', fns.fuzzy, oldLines);
    if (indices.length) return done('fuzzy', indices);
  }
  return done('none', []);
}

/**
 * How many distinct places can this needle sit in? The unit is a line start, not
 * a byte offset: two hits on the same line are one placement ("aa" inside "aaa"
 * is not ambiguous), while a block repeated on consecutive lines is genuinely
 * ambiguous. `locate`'s exact tier counts in the same unit, so an anchor that is
 * unique here is never sent through re-anchoring as if it were not.
 */
export function countPlacementsIn(index: FileIndex, needle: unknown, cap = MAX_PLACEMENTS): number {
  const target = String(needle ?? '');
  if (!target) return 0;
  return index.countExact(target, cap);
}

export function countPlacements(haystack: unknown, needle: unknown, cap = MAX_PLACEMENTS): number {
  const target = String(needle ?? '');
  if (!target) return 0;
  return countPlacementsIn(indexOf(String(haystack ?? '')), target, cap);
}
