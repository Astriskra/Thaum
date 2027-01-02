// Deterministic noisy-channel alignment for hunk anchoring.
//
// The hidden state is "which line offset in the current file emitted this
// hunk's old text". The observation is the file's lines, and every line pair
// has an integer emission cost: indentation drift is cheap, whitespace/token
// formatting is a little dearer, comment-only differences are cheap, and an
// unrelated identifier/substitution is expensive. A bounded semi-global DP
// yields the cost of every candidate offset; costs become exact rational
// posterior weights (2^-cost) and are normalised with bigint arithmetic.
//
// The existing exact/loose/collapsed/unified/fuzzy waterfall is the special
// case where costs are 0 or infinite. This module never invents bytes: it only
// scores candidate offsets, and callers still rebuild the edit from the file.

import { rat, compareRationals, formatRational, type Rational } from './posterior.js';
import { normalizeDistribution, sumRationals, entropyBits } from './stats.js';
import { locateIn, indexOf, type FileIndex } from './file-index.js';
import { resolveRankerPin, rankCandidates } from './ranker.js';
import type { EvidenceRef } from './claim.js';

export interface AlignmentCosts {
  indent: bigint;
  whitespace: bigint;
  token: bigint;
  comment: bigint;
  gap: bigint;
  substitute: bigint;
}

export const DEFAULT_ALIGNMENT_COSTS: AlignmentCosts = {
  indent: 1n,
  whitespace: 2n,
  token: 3n,
  comment: 1n,
  gap: 4n,
  substitute: 8n,
};

function costInt(value: unknown, fallback: bigint): bigint {
  if (typeof value === 'bigint' && value >= 0n) return value;
  const n = Number(value);
  if (Number.isFinite(n) && n >= 0) return BigInt(Math.floor(n));
  return fallback;
}

/** Read costs from a config-like object, falling back to the documented defaults. */
export function alignmentCostsFrom(value: unknown): AlignmentCosts {
  const raw = value && typeof value === 'object' ? value as Record<string, unknown> : {};
  return {
    indent: costInt(raw.indent, DEFAULT_ALIGNMENT_COSTS.indent),
    whitespace: costInt(raw.whitespace, DEFAULT_ALIGNMENT_COSTS.whitespace),
    token: costInt(raw.token, DEFAULT_ALIGNMENT_COSTS.token),
    comment: costInt(raw.comment, DEFAULT_ALIGNMENT_COSTS.comment),
    gap: costInt(raw.gap, DEFAULT_ALIGNMENT_COSTS.gap),
    substitute: costInt(raw.substitute, DEFAULT_ALIGNMENT_COSTS.substitute),
  };
}

const TOKEN_RE = /[A-Za-z_$][\w$]*|\d+(?:\.\d+)?|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|\s+|[^\sA-Za-z0-9_$]/gu;
const tokenCache = new Map<string, string>();

function tokenKey(line: string): string {
  const hit = tokenCache.get(line);
  if (hit !== undefined) {
    tokenCache.delete(line);
    tokenCache.set(line, hit);
    return hit;
  }
  const out = (line.match(TOKEN_RE) || []).filter((t) => !/^\s+$/.test(t)).join('\u0000');
  if (tokenCache.size >= 4096) {
    const oldest = tokenCache.keys().next().value;
    if (oldest !== undefined) tokenCache.delete(oldest);
  }
  tokenCache.set(line, out);
  return out;
}

function stripComment(line: string): string {
  // A conservative, language-neutral comment strip: only a whole-line or
  // trailing // or # comment is removed, and never inside quotes.
  let quote = '';
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i]!;
    if (quote) {
      if (ch === '\\') { i += 1; continue; }
      if (ch === quote) quote = '';
      continue;
    }
    if (ch === '"' || ch === "'" || ch === '`') { quote = ch; continue; }
    if (ch === '/' && line[i + 1] === '/') return line.slice(0, i).trimEnd();
    if (ch === '#' && (i === 0 || /\s/.test(line[i - 1]!))) return line.slice(0, i).trimEnd();
  }
  return line;
}

/** Cost of emitting `diffLine` from `fileLine`. */
export function lineEmissionCost(diffLine: string, fileLine: string, costs: AlignmentCosts = DEFAULT_ALIGNMENT_COSTS): bigint {
  const d = String(diffLine ?? '');
  const f = String(fileLine ?? '');
  if (d === f) return 0n;
  if (d.trim() === f.trim()) return costs.indent;
  if (d.replace(/\s+/g, ' ').trim() === f.replace(/\s+/g, ' ').trim()) return costs.whitespace;
  if (tokenKey(d) === tokenKey(f)) return costs.token;
  if (stripComment(d).replace(/\s+/g, ' ').trim() === stripComment(f).replace(/\s+/g, ' ').trim()) return costs.comment;
  // Partial similarity: a shared long prefix/suffix reduces the substitution
  // cost a little, but never below the token tier. This keeps identifier
  // substitutions expensive without treating every unrelated edit equally.
  const dTrim = d.trim();
  const fTrim = f.trim();
  const minLen = Math.min(dTrim.length, fTrim.length);
  if (minLen >= 4) {
    let common = 0;
    const limit = Math.min(dTrim.length, fTrim.length);
    while (common < limit && dTrim[common] === fTrim[common]) common += 1;
    if (common / minLen >= 0.6) return costs.substitute;
  }
  return costs.substitute + costs.gap;
}

/**
 * Backward semi-global DP for one candidate offset, preserving the bounded
 * window contract exactly: width = min(fileLines.length - start, n + 4), the
 * first file line may not be skipped, and the alignment may end at any
 * consumed file offset >= 1 (trailing window lines are free).
 *
 * State R(i, j) is the minimum remaining cost from "i old lines consumed, j
 * window file lines consumed" to any valid terminal. Row i = n is terminal for
 * j >= 1 and pays one insertion at j = 0 so stopping without consuming a file
 * line is impossible. Row i = 0 is evaluated only from the start state and
 * therefore forbids a leading insertion, matching the forward contract without
 * INF sentinels in every cell. The loop is a hybrid of the backward suffix
 * recurrence for i >= 1 and a direct start-state evaluation for i = 0.
 */
function boundedWindowCost(
  oldLines: readonly string[],
  fileLines: readonly string[],
  start: number,
  costs: AlignmentCosts,
  pairCosts?: Map<number, bigint>,
): bigint {
  const n = oldLines.length;
  if (!n || start < 0 || start >= fileLines.length) return costs.substitute * BigInt(Math.max(1, n)) + costs.gap;
  const maxJ = Math.min(fileLines.length, start + n + 4);
  const width = Math.max(1, maxJ - start);
  const gap = costs.gap;
  const totalLines = fileLines.length;
  const pairCost = (i: number, absLine: number): bigint => {
    if (!pairCosts) return lineEmissionCost(oldLines[i]!, fileLines[absLine]!, costs);
    const key = i * totalLines + absLine;
    const hit = pairCosts.get(key);
    if (hit !== undefined) return hit;
    const value = lineEmissionCost(oldLines[i]!, fileLines[absLine]!, costs);
    if (pairCosts.size < 500_000) pairCosts.set(key, value);
    return value;
  };
  // For ordinary costs the DP values fit exactly in IEEE-754 integers; use a
  // numeric fast path and convert back to bigint. Huge custom costs retain the
  // exact bigint recurrence.
  const numericSafe = n <= 10_000
    && costs.indent <= 1_000_000_000n && costs.whitespace <= 1_000_000_000n
    && costs.token <= 1_000_000_000n && costs.comment <= 1_000_000_000n
    && costs.gap <= 1_000_000_000n && costs.substitute <= 1_000_000_000n;
  if (numericSafe) {
    const gapNum = Number(gap);
    let next = new Float64Array(width + 1);
    let cur = new Float64Array(width + 1);
    next[0] = gapNum;
    for (let j = 1; j <= width; j += 1) next[j] = 0;
    for (let i = n - 1; i >= 1; i -= 1) {
      cur[width] = gapNum + next[width]!;
      for (let j = width - 1; j >= 0; j -= 1) {
        const absLine = start + j;
        const sub = next[j + 1]! + Number(pairCost(i, absLine));
        const del = next[j]! + gapNum;
        const ins = cur[j + 1]! + gapNum;
        cur[j] = sub <= del ? (sub <= ins ? sub : ins) : (del <= ins ? del : ins);
      }
      [next, cur] = [cur, next];
    }
    const subStart = next[1]! + Number(pairCost(0, start));
    const delStart = next[0]! + gapNum;
    return BigInt(Math.round(subStart <= delStart ? subStart : delStart));
  }
  // next = R(i + 1, *), initialized to terminal row R(n, *).
  let next = new Array<bigint>(width + 1);
  let cur = new Array<bigint>(width + 1);
  next[0] = gap;
  for (let j = 1; j <= width; j += 1) next[j] = 0n;
  // Compute rows i = n-1 down to 1 with insertion transitions allowed.
  for (let i = n - 1; i >= 1; i -= 1) {
    cur[width] = gap + next[width]!;
    for (let j = width - 1; j >= 0; j -= 1) {
      const absLine = start + j;
      const sub = next[j + 1]! + pairCost(i, absLine);
      const del = next[j]! + gap;
      const ins = cur[j + 1]! + gap;
      cur[j] = sub <= del ? (sub <= ins ? sub : ins) : (del <= ins ? del : ins);
    }
    [next, cur] = [cur, next];
  }
  // Start state R(0, 0): no leading file insertion; either align old[0] with
  // file[start] or delete old[0] and continue from R(1, 0).
  const subStart = next[1]! + pairCost(0, start);
  const delStart = next[0]! + gap;
  return subStart <= delStart ? subStart : delStart;
}

export interface AlignmentCandidate {
  start: number;
  cost: bigint;
  weight: Rational;
  p: Rational;
  probability: number;
}

export interface AlignmentRankerInfo {
  source: 'ranker';
  modelSha?: string;
  scores: Array<{ start: number; score: number; scoreExact: string }>;
  truncated: boolean;
  status: 'complete' | 'unknown';
  reason?: string;
  evidence?: EvidenceRef;
}

export interface AlignmentResult {
  candidates: AlignmentCandidate[];
  best?: AlignmentCandidate;
  /** Top candidate posterior mass. */
  pBest: Rational;
  probability: number;
  /** True only when the top candidate is concentrated above the threshold. */
  unique: boolean;
  concentrated: boolean;
  entropyBits: number;
  topK: AlignmentCandidate[];
  source: 'noisy-channel-alignment';
  costs: AlignmentCosts;
  /** Number of candidate starts actually scored. */
  starts: number;
  /** Truthful statement of the support the posterior was normalised over. */
  support: { starts: number; totalLines: number; seeded: boolean; truncated: boolean; maxStarts: number };
  /** Advisory ranker scores; never used for `unique` or proof. */
  ranker?: AlignmentRankerInfo;
}

export interface AlignmentOptions {
  costs?: Partial<AlignmentCosts> | AlignmentCosts;
  maxStarts?: number;
  /** Required posterior mass for a unique anchor; default 4/5. */
  concentration?: Rational;
  /** Include at most this many candidates in topK; default 5. */
  topK?: number;
  /** Optional content-addressed ranker artifact + pin (advisory only). */
  rankerArtifact?: unknown;
  rankerModelSha?: string;
  /** Optional @@ prior for the ranker's near_prior feature. */
  startOld?: number | null;
  driftWindow?: number;
  /** Optional already-built index for the file text (avoids re-splitting). */
  index?: FileIndex;
}

/** Exact rational posterior over candidate file line offsets. */
export function alignmentPosterior(
  fileText: unknown,
  oldString: unknown,
  opts: AlignmentOptions = {},
): AlignmentResult {
  const old = String(oldString ?? '');
  const text = String(fileText ?? '');
  const oldLines = old ? old.split('\n') : [];
  const fileLines = text.split('\n');
  const costs = alignmentCostsFrom({ ...DEFAULT_ALIGNMENT_COSTS, ...(opts.costs || {}) });
  const concentration = opts.concentration ?? rat(4n, 5n);
  const maxStarts = Math.max(1, Math.min(2048, Math.floor(Number(opts.maxStarts) || 512)));
  const topKCount = Math.max(1, Math.min(32, Math.floor(Number(opts.topK) || 5)));
  if (!oldLines.length || !fileLines.length) {
    return {
      candidates: [], pBest: rat(0n, 1n), probability: 0, unique: false,
      concentrated: false, entropyBits: 0, topK: [], source: 'noisy-channel-alignment', costs,
      starts: 0,
      support: { starts: 0, totalLines: fileLines.length, seeded: false, truncated: false, maxStarts },
    };
  }
  // Seed candidates from actual location results (plus a small neighbourhood)
  // instead of blindly scanning the first 512 lines. This makes the posterior
  // support truthful for large files and sharpens the DP cost dramatically.
  const seeds = new Set<number>();
  try {
    const index = opts.index ?? indexOf(text);
    for (const policy of [
      { unify: false, fuzzy: false },
      { unify: true, fuzzy: false },
    ]) {
      const loc = locateIn(index, old, policy);
      for (const off of loc.indices ?? []) {
        const line = Number(off);
        if (!Number.isFinite(line)) continue;
        for (let d = -2; d <= 2; d += 1) {
          const at = line + d;
          if (at >= 0 && at < fileLines.length) seeds.add(at);
        }
      }
    }
  } catch { /* location helper unavailable: fall through to bounded scan */ }
  let candidateStarts: number[];
  let seeded = false;
  let truncated = false;
  if (seeds.size) {
    seeded = true;
    const sorted = [...seeds].sort((a, b) => a - b);
    candidateStarts = sorted.slice(0, maxStarts);
    truncated = sorted.length > maxStarts;
  } else {
    const maxStart = Math.min(fileLines.length - 1, maxStarts - 1);
    candidateStarts = Array.from({ length: maxStart + 1 }, (_, i) => i);
    truncated = fileLines.length > maxStarts;
  }
  const raw: Array<{ start: number; cost: bigint }> = [];
  const pairCosts = new Map<number, bigint>();
  for (const start of candidateStarts) {
    raw.push({ start, cost: boundedWindowCost(oldLines, fileLines, start, costs, pairCosts) });
  }
  let rankerInfo: AlignmentRankerInfo | undefined;
  const pin = resolveRankerPin({ rankerArtifact: opts.rankerArtifact, rankerModelSha: opts.rankerModelSha });
  if (pin.enabled && raw.length) {
    if (!pin.ok) {
      rankerInfo = {
        source: 'ranker', ...(pin.modelSha ? { modelSha: pin.modelSha } : {}),
        scores: [], truncated, status: 'unknown', reason: pin.reason || 'ranker pin is invalid',
      };
    } else {
      const priorLine = Number.isFinite(opts.startOld) ? Number(opts.startOld) - 1 : null;
      const driftWindow = Number.isFinite(opts.driftWindow) ? Number(opts.driftWindow) : 200;
      const firstOld = oldLines[0] ?? '';
      const lastOld = oldLines[oldLines.length - 1] ?? '';
      const ranked = rankCandidates(raw, (r) => {
        const at = r.start;
        const end = at + oldLines.length - 1;
        const exactFirst = at < fileLines.length && fileLines[at] === firstOld ? 1 : 0;
        const exactLast = end >= 0 && end < fileLines.length && fileLines[end] === lastOld ? 1 : 0;
        const trimFirst = at < fileLines.length && fileLines[at]!.trim() === firstOld.trim() ? 1 : 0;
        const trimLast = end >= 0 && end < fileLines.length && fileLines[end]!.trim() === lastOld.trim() ? 1 : 0;
        const nearPrior = priorLine !== null && Math.abs(at - priorLine) <= driftWindow ? 1 : 0;
        return {
          cost: -Number(r.cost > 1_000_000n ? 1_000_000n : r.cost),
          exact_first: exactFirst,
          exact_last: exactLast,
          trim_first: trimFirst,
          trim_last: trimLast,
          near_prior: nearPrior,
          line: at,
        };
      }, { rankerArtifact: opts.rankerArtifact, rankerModelSha: opts.rankerModelSha });
      if (ranked.ok && ranked.enabled) {
        rankerInfo = {
          source: 'ranker',
          ...(ranked.modelSha ? { modelSha: ranked.modelSha } : {}),
          scores: ranked.ranked.map((r) => ({
            start: (r.item as { start: number }).start,
            score: r.score,
            scoreExact: r.scoreExact,
          })),
          truncated,
          status: truncated ? 'unknown' : 'complete',
          ...(truncated ? { reason: 'unknown:truncated' } : {}),
          ...(ranked.evidence ? { evidence: ranked.evidence } : {}),
        };
      } else {
        rankerInfo = {
          source: 'ranker', ...(ranked.modelSha ? { modelSha: ranked.modelSha } : {}),
          scores: [], truncated, status: 'unknown', reason: ranked.reason || 'ranker unavailable',
        };
      }
    }
  }
  const minCost = raw.reduce((m, r) => (r.cost < m ? r.cost : m), raw[0]!.cost);
  // Prune candidates with no plausible chance (more than min + 24 cost units):
  // deterministic, bounded, and prevents a huge file from producing thousands
  // of vanishing weights.
  const keep = raw.filter((r) => r.cost <= minCost + 24n);
  const weights = keep.map((r) => {
    // The posterior is invariant to a common factor 2^-minCost; capping the
    // absolute cost at 60 collapsed every large drifted hunk to uniform.
    const exp = r.cost - minCost;
    return rat(1n, 1n << exp);
  });
  const probs = normalizeDistribution(weights);
  const candidates: AlignmentCandidate[] = keep.map((r, i) => {
    const p = probs[i] ?? rat(0n, 1n);
    return {
      start: r.start,
      cost: r.cost,
      weight: weights[i]!,
      p,
      probability: Number(formatRational(p, 6)),
    };
  }).sort((a, b) => (a.cost < b.cost ? -1 : a.cost > b.cost ? 1 : a.start - b.start));
  const best = candidates[0];
  const pBest = best?.p ?? rat(0n, 1n);
  const probability = best?.probability ?? 0;
  const concentrated = compareRationals(pBest, concentration) >= 0;
  const unique = !!best && concentrated && !truncated;
  const topK = candidates.slice(0, topKCount);
  return {
    candidates,
    ...(best ? { best } : {}),
    pBest,
    probability,
    unique,
    concentrated,
    entropyBits: entropyBits(candidates.map((c) => c.p)),
    topK,
    source: 'noisy-channel-alignment',
    costs,
    starts: candidateStarts.length,
    support: {
      starts: candidateStarts.length,
      totalLines: fileLines.length,
      seeded,
      truncated,
      maxStarts,
    },
    ...(rankerInfo ? { ranker: rankerInfo } : {}),
  };
}

/** Compact exact posterior string for receipts: `start=12;p=4/5;n=3`. */
export function alignmentHeader(result: AlignmentResult): string {
  if (!result.best) return 'alignment;status=unknown';
  return `start=${result.best.start};p=${result.pBest.num}/${result.pBest.den};n=${result.candidates.length};cost=${result.best.cost};s=${result.support.starts}${result.support.truncated ? ';truncated' : ''}`;
}

export { sumRationals };
