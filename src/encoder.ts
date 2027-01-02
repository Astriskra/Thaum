// cl100k_base BPE encoder (count-only, faithful to tiktoken's algorithm).
//
// Data layout (downloaded by scripts/vendor-cl100k.js into
// src/vendor/cl100k_base/cl100k_base.json):
//
// {
//   pat:  "<regex>",                        // pre-tokenization chunks
//   b2i:  { "0": "0", … },                  // byte value -> token id
//   rank: { "<b64 of A++B>": priority, … },  // FULL byte sequence -> rank
// }
//
// The vendored .tiktoken is in the 2-field form ("b64 <rank>") where the
// single base64 field decodes to the *concatenated* bytes of the two merged
// tokens. The rank table is keyed by that full byte sequence, so every merge
// rule in the file is preserved (no first/last-byte folding, which is what
// makes the count match tiktoken exactly).
//
// Algorithm (same as tiktoken's `Encoding.encode`):
// 1. Pre-tokenize the text with the cl100k regex into chunks. Merges do NOT
//    cross chunk boundaries — this is the key insight that makes the count
//    match tiktoken exactly.
// 2. For each chunk, UTF-8 encode to bytes, map through b2i to token ids,
//    then greedily BPE-merge: repeatedly merge the adjacent pair with the
//    lowest rank (leftmost on ties), and stop once no adjacent pair is a
//    merge rule.
// 3. Sum the chunk token counts.
//
// Performance notes (vs. the naive "concat + Map.get for every pair in every
// round" port): each adjacency caches its rank in a flat numeric array, so a
// merge re-hashes only the two adjacencies it touches — O(n) Map lookups per
// chunk instead of O(rounds·n) — and the min search is a tight numeric scan
// with no string allocation. One occurrence is merged per round (tiktoken's
// own loop), so the round count is bounded by n-1 and no artificial cap is
// needed (the previous fixed cap of 512 rounds could silently truncate BPE on
// chunks longer than ~512 bytes and overcount tokens). Rank-priority BPE is
// confluent: merging one occurrence per round yields the same final token
// sequence as merging all occurrences per round, so token counts are
// unchanged.
//
// The pre-tokenization regex is the cl100k_base pattern from tiktoken's
// openai_public.py, JS-adapted (no `(?i:…)`, no `++` atomic groups; the
// matched text is identical at every position).
import { readFileSync, existsSync } from 'node:fs';
import { repoFile } from './paths.js';

// The vendor JSON lives at <root>/src/vendor/cl100k_base/ both in source
// (src/encoder.js next to src/vendor/) and in the build (dist/src/encoder.js
// two levels up from the repo root). It is not a .ts file, so tsc never
// copies it; locating it from the nearest package.json (src/paths.js) is
// the one rule that holds for a source run, a dist run and an installed CLI.

/** The three-field vendored .tiktoken payload. */
interface Cl100kData {
  b2i: Record<string, number>;
  rank: Record<string, number>;
  pat: string;
}

let instance: Cl100kEncoder | null = null;

/** Sentinel in the pair-rank table for "this adjacent pair is not a rule". */
const NO_RANK = -1;

// Greedy BPE merge on a list of token byte values (each base token is one
// byte; merged tokens carry their full byte sequence). Returns the final
// token count.
//
// rank: Map<latin1 byte sequence -> priority> — the key is exactly the
// decoded b64 field of the .tiktoken file, i.e. the FULL byte sequence of the
// merged pair.
//
// Representation:
//   cur[i]      token i's byte sequence as a latin1 string (one char per
//               byte). Base tokens are the interned one-char strings, so
//               building `cur` allocates nothing.
//   pairRank[i] rank of the pair (cur[i], cur[i+1]), or NO_RANK.
//               Invariant: pairRank.length === cur.length - 1.
//
// Each round merges the leftmost lowest-rank adjacency (exactly tiktoken's
// loop). Only the two adjacencies touching the merge are re-hashed; the min
// search is a plain scan over the packed SMI `pairRank` array. The loop ends
// when no adjacency has a rank, i.e. after at most n-1 merges.
function bpeMerge(ids: number[], rank: Map<string, number>): number {
  const n = ids.length;
  if (n <= 1) return n;

  const cur: string[] = ids.map((id) => String.fromCharCode(id));

  const pairRank: number[] = new Array(n - 1).fill(NO_RANK);
  for (let i = 0; i + 1 < n; i += 1) {
    const r = rank.get(cur[i] + cur[i + 1]);
    if (r !== undefined) pairRank[i] = r;
  }

  for (;;) {
    // Leftmost adjacency with the lowest rank.
    let bestRank = Infinity;
    let bestI = -1;
    const last = cur.length - 1;
    for (let i = 0; i < last; i += 1) {
      const r = pairRank[i];
      if (r !== NO_RANK && r < bestRank) {
        bestRank = r;
        bestI = i;
      }
    }
    if (bestI < 0) return cur.length; // no mergeable pair -> final count

    // Merge the pair at bestI into one token.
    const merged = cur[bestI] + cur[bestI + 1];
    cur[bestI] = merged;
    cur.splice(bestI + 1, 1);

    // Retire the two stale adjacencies around the removed token, then insert
    // the single new (merged, next) adjacency when a next token exists; this
    // keeps the pairRank.length === cur.length - 1 invariant.
    pairRank.splice(bestI, 2);
    const next = cur[bestI + 1];
    if (next !== undefined) {
      const r = rank.get(merged + next);
      pairRank.splice(bestI, 0, r === undefined ? NO_RANK : r);
    }
    // The (previous, merged) adjacency changed as well.
    if (bestI > 0) {
      const r = rank.get(cur[bestI - 1] + merged);
      pairRank[bestI - 1] = r === undefined ? NO_RANK : r;
    }
  }
}

export interface Cl100kEncodeInfo {
  tokens: number;
  chunkCount: number;
  firstChunk: string;
  firstTokens: number;
  lastChunk: string;
  lastTokens: number;
}

const CHUNK_CACHE_LIMIT = 65_536;
const CHUNK_CACHE_MAX_CHARS = 1024;
const CHUNK_CACHE_MAX_TOTAL_CHARS = 8 * 1024 * 1024;

class Cl100kEncoder {
  b2i: Int32Array;
  rank: Map<string, number>;
  pat: RegExp;
  chunkCache: Map<string, number>;
  chunkCacheChars = 0;
  /** Integer pair table: (leftId * vocab + rightId) -> (rank * BASE + mergedId). */
  private pairTable: Map<number, number> | null = null;
  private pairVocab = 0;
  private pairTableBuilt = false;
  private static readonly PAIR_BASE = 1 << 17;

  constructor(data: Cl100kData) {
    // Byte -> base token id as a flat 256-entry table; ids are 0..255.
    this.b2i = new Int32Array(256).fill(-1);
    for (const k in data.b2i) {
      const b = Number(k);
      if (b >= 0 && b < 256) this.b2i[b] = data.b2i[k];
    }

    // Rank table keyed by the raw byte sequence (latin1 string), decoded
    // once from the vendored base64 keys. No first/last-byte folding, so all
    // 100256 rules are preserved. `for…in` avoids materializing 100k
    // [key, value] pairs just to iterate them once.
    this.rank = new Map();
    for (const k in data.rank) {
      this.rank.set(Buffer.from(k, 'base64').toString('latin1'), data.rank[k]);
    }

    // The pre-tokenization regex, JS-adapted from the vendored pat.
    this.pat = new RegExp(data.pat, 'gu');
    this.chunkCache = new Map();
    // Pair table construction is deferred to the first long chunk (see
    // ensurePairTable), avoiding a large startup cost for small inputs.
  }

  private ensurePairTable(): void {
    if (this.pairTableBuilt) return;
    this.pairTableBuilt = true;
    this.buildPairTable();
  }

  private buildPairTable(): void {
    const base = Cl100kEncoder.PAIR_BASE;
    if (this.rank.size + 256 >= base) {
      this.pairTable = null;
      return;
    }
    const idOf = new Map<string, number>();
    for (let i = 0; i < 256; i += 1) idOf.set(String.fromCharCode(i), i);
    let nextId = 256;
    for (const key of this.rank.keys()) {
      if (!idOf.has(key)) idOf.set(key, nextId++);
    }
    const vocab = nextId;
    if (vocab >= base) { this.pairTable = null; return; }
    const table = new Map<number, number>();
    type TrieNode = { next: Map<number, number>; id: number };
    const buildTrie = (reverse: boolean): TrieNode[] => {
      const nodes: TrieNode[] = [{ next: new Map<number, number>(), id: -1 }];
      for (const [key, id] of idOf) {
        if (!key.length) continue;
        let cur = 0;
        for (let i = 0; i < key.length; i += 1) {
          const code = key.charCodeAt(reverse ? key.length - 1 - i : i);
          let nxt = nodes[cur]!.next.get(code);
          if (nxt === undefined) {
            nxt = nodes.length;
            nodes.push({ next: new Map<number, number>(), id: -1 });
            nodes[cur]!.next.set(code, nxt);
          }
          cur = nxt;
        }
        nodes[cur]!.id = id;
      }
      return nodes;
    };
    const fwd = buildTrie(false);
    const rev = buildTrie(true);
    for (const [key, rank] of this.rank) {
      if (key.length < 2 || rank >= base) continue;
      const mergedId = idOf.get(key);
      if (mergedId === undefined) continue;
      const packed = rank * base + mergedId;
      const len = key.length;
      const leftIds = new Int32Array(len);
      leftIds.fill(-1);
      let node = 0;
      for (let i = 0; i < len - 1; i += 1) {
        const nxt = fwd[node]!.next.get(key.charCodeAt(i));
        if (nxt === undefined) break;
        node = nxt;
        leftIds[i] = fwd[node]!.id;
      }
      const rightIds = new Int32Array(len + 1);
      rightIds.fill(-1);
      let rnode = 0;
      for (let i = len - 1; i >= 1; i -= 1) {
        const nxt = rev[rnode]!.next.get(key.charCodeAt(i));
        if (nxt === undefined) break;
        rnode = nxt;
        rightIds[i] = rev[rnode]!.id;
      }
      for (let split = 1; split < len; split += 1) {
        const left = leftIds[split - 1]!;
        const right = rightIds[split]!;
        if (left < 0 || right < 0) continue;
        const pairKey = left * vocab + right;
        // First rank wins if a duplicate split maps to the same pair; this is
        // the tiktoken table invariant (keys are unique byte sequences).
        if (!table.has(pairKey)) table.set(pairKey, packed);
      }
    }
    this.pairVocab = vocab;
    this.pairTable = table;
  }

  /** Fast exact heap-based BPE using integer token ids and lazy invalidation. */
  private bpeMergeFast(ids: readonly number[]): number {
    const n = ids.length;
    if (n <= 1) return n;
    const table = this.pairTable!;
    const vocab = this.pairVocab;
    const base = Cl100kEncoder.PAIR_BASE;
    const tok = Int32Array.from(ids);
    const prev = new Int32Array(n);
    const next = new Int32Array(n);
    const alive = new Uint8Array(n).fill(1);
    const adjRank = new Float64Array(n).fill(-1);
    const adjMerged = new Int32Array(n).fill(-1);
    for (let i = 0; i < n; i += 1) {
      prev[i] = i - 1;
      next[i] = i + 1 < n ? i + 1 : -1;
    }
    const heapRank: number[] = [];
    const heapNode: number[] = [];
    const less = (ar: number, an: number, br: number, bn: number): boolean =>
      ar < br || (ar === br && an < bn);
    const swap = (i: number, j: number): void => {
      const r = heapRank[i]!; heapRank[i] = heapRank[j]!; heapRank[j] = r;
      const nd = heapNode[i]!; heapNode[i] = heapNode[j]!; heapNode[j] = nd;
    };
    const push = (rank: number, node: number): void => {
      let i = heapRank.length;
      heapRank.push(rank);
      heapNode.push(node);
      while (i > 0) {
        const p = (i - 1) >> 1;
        if (!less(rank, node, heapRank[p]!, heapNode[p]!)) break;
        swap(i, p);
        i = p;
      }
    };
    const pop = (): { rank: number; node: number } | null => {
      if (!heapRank.length) return null;
      const rank = heapRank[0]!;
      const node = heapNode[0]!;
      const lastRank = heapRank.pop()!;
      const lastNode = heapNode.pop()!;
      if (heapRank.length) {
        heapRank[0] = lastRank;
        heapNode[0] = lastNode;
        let i = 0;
        for (;;) {
          const l = i * 2 + 1;
          const r = l + 1;
          let m = i;
          if (l < heapRank.length && less(heapRank[l]!, heapNode[l]!, heapRank[m]!, heapNode[m]!)) m = l;
          if (r < heapRank.length && less(heapRank[r]!, heapNode[r]!, heapRank[m]!, heapNode[m]!)) m = r;
          if (m === i) break;
          swap(i, m);
          i = m;
        }
      }
      return { rank, node };
    };
    const updateAdj = (i: number): void => {
      if (i < 0 || !alive[i]) return;
      const j = next[i]!;
      if (j < 0 || !alive[j]) { adjRank[i] = -1; adjMerged[i] = -1; return; }
      const packed = table.get(tok[i]! * vocab + tok[j]!);
      if (packed === undefined) { adjRank[i] = -1; adjMerged[i] = -1; return; }
      const rank = Math.floor(packed / base);
      adjRank[i] = rank;
      adjMerged[i] = packed - rank * base;
      push(rank, i);
    };
    for (let i = 0; i + 1 < n; i += 1) updateAdj(i);
    let count = n;
    for (;;) {
      const entry = pop();
      if (!entry) break;
      const i = entry.node;
      if (!alive[i]) continue;
      const j = next[i]!;
      if (j < 0 || !alive[j]) continue;
      if (adjRank[i] !== entry.rank) continue;
      const merged = adjMerged[i]!;
      if (merged < 0) continue;
      // Merge node j into i; node indices never move, preserving leftmost ties.
      tok[i] = merged;
      alive[j] = 0;
      count -= 1;
      const after = next[j]!;
      next[i] = after;
      if (after >= 0) prev[after] = i;
      const before = prev[i]!;
      updateAdj(before);
      updateAdj(i);
    }
    return count;
  }

  /** Count cl100k_base tokens in a string. Matches tiktoken exactly. */
  encode(text: unknown): number {
    const s = String(text ?? '');
    if (!s.length) return 0;
    const re = this.pat;
    re.lastIndex = 0;
    let total = 0;
    let m: RegExpExecArray | null;
    while ((m = re.exec(s)) !== null) {
      total += this.chunkTokens(m[0]);
      if (m.index === re.lastIndex) re.lastIndex += 1; // zero-width guard
    }
    return total;
  }

  /** Encode and retain the first/last chunk counts for boundary adjustments. */
  encodeInfo(text: unknown): Cl100kEncodeInfo {
    const s = String(text ?? '');
    if (!s.length) {
      return { tokens: 0, chunkCount: 0, firstChunk: '', firstTokens: 0, lastChunk: '', lastTokens: 0 };
    }
    const re = this.pat;
    re.lastIndex = 0;
    let total = 0;
    let chunkCount = 0;
    let firstChunk = '';
    let firstTokens = 0;
    let lastChunk = '';
    let lastTokens = 0;
    let m: RegExpExecArray | null;
    while ((m = re.exec(s)) !== null) {
      const chunk = m[0];
      const n = this.chunkTokens(chunk);
      total += n;
      chunkCount += 1;
      if (chunkCount === 1) {
        firstChunk = chunk;
        firstTokens = n;
      }
      lastChunk = chunk;
      lastTokens = n;
      if (m.index === re.lastIndex) re.lastIndex += 1; // zero-width guard
    }
    return { tokens: total, chunkCount, firstChunk, firstTokens, lastChunk, lastTokens };
  }

  /**
   * Count tokens for one pre-tokenized chunk, memoized across requests. BPE
   * is pure per chunk (merges never cross the regex boundary), so repeated
   * JSON syntax, common words and unchanged transcript messages are free
   * after the first pass. Very long chunks are not cached to keep the map
   * bounded.
   */
  chunkTokens(chunk: string): number {
    const cached = this.chunkCache.get(chunk);
    if (cached !== undefined) {
      // Delete+set makes the Map's insertion order approximate LRU.
      this.chunkCache.delete(chunk);
      this.chunkCache.set(chunk, cached);
      return cached;
    }
    const n = this._chunkCount(chunk);
    if (chunk.length <= CHUNK_CACHE_MAX_CHARS) {
      while (this.chunkCache.size && (
        this.chunkCache.size >= CHUNK_CACHE_LIMIT
        || this.chunkCacheChars + chunk.length > CHUNK_CACHE_MAX_TOTAL_CHARS
      )) {
        const oldest = this.chunkCache.keys().next();
        if (oldest.done) break;
        this.chunkCache.delete(oldest.value);
        this.chunkCacheChars = Math.max(0, this.chunkCacheChars - oldest.value.length);
      }
      this.chunkCache.set(chunk, n);
      this.chunkCacheChars += chunk.length;
    }
    return n;
  }

  _chunkCount(chunk: string): number {
    const bytes = Buffer.from(chunk, 'utf8');
    const byteLen = bytes.length;
    // 0- or 1-byte chunks cannot merge: the count is the byte count.
    if (byteLen <= 1) return byteLen;

    const b2i = this.b2i;
    const ids: number[] = [];
    for (let i = 0; i < byteLen; i += 1) {
      const id = b2i[bytes[i]];
      if (id >= 0) ids.push(id);
    }
    if (ids.length <= 1) return ids.length;
    if (ids.length >= 16) {
      this.ensurePairTable();
      if (this.pairTable) return this.bpeMergeFast(ids);
    }
    return bpeMerge(ids, this.rank);
  }
}

function load(): Cl100kEncoder {
  if (instance) return instance;
  const candidates = ['cl100k_base.json', 'tiktoken.json'].map((n) =>
    repoFile('src/vendor/cl100k_base', n),
  );
  let data: Cl100kData | null = null;
  for (const p of candidates) {
    if (existsSync(p)) {
      data = JSON.parse(readFileSync(p, 'utf8')) as Cl100kData;
      break;
    }
  }
  if (!data || !data.rank || !data.b2i || !data.pat) {
    throw new Error(
      'cl100k_base vendor data not found at src/vendor/cl100k_base/. ' +
      'Run: node scripts/vendor-cl100k.js',
    );
  }
  instance = new Cl100kEncoder(data);
  return instance;
}

/** Count cl100k_base tokens in a string. Synchronous (encoder cached). */
export function encodeCl100k(text: unknown): number {
  return load().encode(text);
}

/** Count cl100k_base tokens for one pre-tokenized chunk. */
export function encodeCl100kChunk(chunk: unknown): number {
  return load().chunkTokens(String(chunk ?? ''));
}

/** Count tokens and return boundary chunk data used by message-level caches. */
export function encodeCl100kInfo(text: unknown): Cl100kEncodeInfo {
  return load().encodeInfo(text);
}

/** Warm the encoder at startup so the first request is not slow. */
export function initEncoder(): void {
  try {
    load();
  } catch (err) {
    const message = (err as Error).message;
    // The CLI and server share this path, so keep the tone plain and useful.
    console.warn(`[symbolic] note: the exact tokenizer couldn't load (${message}); token counts will use the quick character estimate. Run the vendor step if you want exact counts.`);
  }
}
