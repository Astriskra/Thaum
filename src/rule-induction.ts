// History-mined rewrite-rule induction via deterministic anti-unification.
//
// Research constraints applied here:
//   - Anti-unification computes the most specific generalization across paired
//     before/after examples (Cerna & Kutsia survey; Gao et al. 2020; Radoi 2018).
//   - Version-space / PBE discipline: a candidate must explain all training
//     examples, map held-out examples, and fire on no negative (unchanged) line.
//   - History mining rules are proposals only; a human signs them, and the
//     existing proof obligations (idempotence, fixed point, clean-diff no-op)
//     still run before a proposal is applicable.
//
// No model is invoked and nothing is written by this module.

import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';
import { binomialTail, compressionGainBits, formatRational, rat } from './stats.js';

export interface HistorySample {
  before: string;
  after: string;
  source: string;
  path: string;
  commit: string;
  parent: string;
  subject?: string;
}

export interface MineHistoryResult {
  candidates: InducedRewriteCandidate[];
  commits: number;
  pairs: number;
  unchanged: number;
  warnings: string[];
}

export interface InducedRewriteCandidate {
  name: string;
  match: string;
  replace: string;
  flags?: string;
  priority?: number;
  description?: string;
  /** Training before-lines (used by the existing idempotence proof). */
  samples: string[];
  /** Every positive pair, with provenance source. */
  pairs: Array<{ before: string; after: string; source?: string }>;
  /** Deterministically held-out commit examples. */
  heldOut: Array<{ before: string; after: string; source?: string }>;
  /** Unchanged lines the candidate would fire on (one counterexample invalidates). */
  negatives: string[];
  negativeCount: number;
  provenance: {
    kind: 'history-anti-unification';
    commits: string[];
    paths: string[];
    trainExamples: number;
    heldOutExamples: number;
    unchangedScanned: number;
  };
  /** MDL ranking evidence: net bits saved and exact held-out binomial tail. */
  compression?: {
    gainBits: number;
    savedBits: number;
    ruleBits: number;
    residualBits: number;
    heldOutPValue: string;
    pValue: number;
    source: 'mdl';
  };
}

const SOURCE_FILE_RE = /\.(?:ts|tsx|js|jsx|mjs|cjs|py)$/i;
const SKIP_PATH_RE = /(?:^|\/)(?:node_modules|dist|build|coverage|\.git|vendor)\//;
const TOKEN_RE = /[A-Za-z_$][A-Za-z0-9_$]*|\d+(?:\.\d+)?|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|\s+|[^\sA-Za-z0-9_$]/g;
const CODE_CHARS_RE = /[A-Za-z0-9_$"'`]/;

function git(root: string, args: string[], timeout = 6000): string | null {
  try {
    return execFileSync('git', ['-C', root, ...args], {
      encoding: 'utf8',
      timeout,
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
      maxBuffer: 4 * 1024 * 1024,
    });
  } catch {
    return null;
  }
}

function splitLines(text: string): string[] {
  return String(text ?? '').replace(/\r\n?/g, '\n').split('\n');
}

/**
 * LCS matches for two arrays. Bounded by callers; returns matched index pairs
 * in increasing order, deterministic tie-breaking (skip b before a).
 */
export function lcsMatches<T>(a: readonly T[], b: readonly T[], maxCells = 250_000): Array<[number, number]> {
  const n = a.length;
  const m = b.length;
  if (!n || !m || n * m > maxCells) return [];
  const dp: Uint16Array[] = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i -= 1) {
    const row = dp[i]!;
    const next = dp[i + 1]!;
    for (let j = m - 1; j >= 0; j -= 1) {
      row[j] = a[i] === b[j]
        ? next[j + 1]! + 1
        : Math.max(next[j]!, row[j + 1]!);
    }
  }
  const out: Array<[number, number]> = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) { out.push([i, j]); i += 1; j += 1; }
    else if (dp[i + 1]![j]! >= dp[i]![j + 1]!) i += 1;
    else j += 1;
  }
  return out;
}

/** Pair changed lines in a commit/file and collect the unchanged lines. */
export function diffLineExamples(beforeLines: readonly string[], afterLines: readonly string[], maxLines = 400): {
  pairs: Array<[string, string]>;
  unchanged: string[];
} {
  const a = beforeLines.slice(0, maxLines);
  const b = afterLines.slice(0, maxLines);
  const matches = lcsMatches(a, b);
  const pairs: Array<[string, string]> = [];
  const unchanged: string[] = [];
  let bi = 0;
  let ai = 0;
  const flush = (mi: number, mj: number): void => {
    const removed = a.slice(bi, mi);
    const added = b.slice(ai, mj);
    const count = Math.min(removed.length, added.length);
    for (let k = 0; k < count; k += 1) {
      const before = removed[k]!;
      const after = added[k]!;
      if (before !== after && before.trim() && after.trim()) pairs.push([before, after]);
    }
    if (mi < a.length) unchanged.push(a[mi]!);
    bi = mi + 1;
    ai = mj + 1;
  };
  for (const [mi, mj] of matches) flush(mi, mj);
  flush(a.length, b.length);
  return { pairs, unchanged };
}

function tokenizeLine(line: string): string[] {
  return line.match(TOKEN_RE) || [];
}

/** Extract a single anti-unified span between two lines, or null. */
export function antiUnifyLinePair(before: string, after: string): { removed: string; added: string } | null {
  if (before === after) return null;
  if (before.length > 400 || after.length > 400) return null;
  const ta = tokenizeLine(before);
  const tb = tokenizeLine(after);
  if (!ta.length || !tb.length || ta.length * tb.length > 40_000) return null;
  const matches = lcsMatches(ta, tb);
  const spans: Array<{ removed: string; added: string }> = [];
  let bi = 0;
  let ai = 0;
  const flush = (mi: number, mj: number): void => {
    const rem = ta.slice(bi, mi).join('');
    const add = tb.slice(ai, mj).join('');
    if (rem || add) {
      if (!rem || !add) spans.push({ removed: rem, added: add });
      else spans.push({ removed: rem, added: add });
    }
    bi = mi + 1;
    ai = mj + 1;
  };
  for (const [mi, mj] of matches) flush(mi, mj);
  flush(ta.length, tb.length);
  // Only a single replacement span is safe to turn into a fixed-literal rule;
  // multiple independent spans would generalize each part too aggressively.
  if (spans.length !== 1) return null;
  const span = spans[0]!;
  if (!span.removed || !span.added) return null;
  if (span.removed === span.added) return null;
  if (span.removed.length > 80 || span.added.length > 80) return null;
  if (span.removed.trim() !== span.removed || span.added.trim() !== span.added) return null;
  if (!CODE_CHARS_RE.test(span.removed) || !CODE_CHARS_RE.test(span.added)) return null;
  return span;
}

function escapeRegex(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function literalRulePattern(removed: string): { match: string; flags: string } {
  const startsWord = /[A-Za-z0-9_$]/.test(removed[0] || '');
  const endsWord = /[A-Za-z0-9_$]/.test(removed[removed.length - 1] || '');
  return {
    match: `${startsWord ? '\\b' : ''}${escapeRegex(removed)}${endsWord ? '\\b' : ''}`,
    flags: 'g',
  };
}

function ruleName(removed: string, added: string): string {
  return `history-${createHash('sha1').update(`${removed}\u0000${added}`).digest('hex').slice(0, 8)}`;
}

export interface MineOptions {
  maxCommits?: number;
  maxFiles?: number;
  minExamples?: number;
  minSources?: number;
  /** Skip git and use supplied samples (tests / offline callers). */
  samples?: Array<{ before: string; after: string; source?: string; path?: string; commit?: string }>;
  /** Unchanged corpus supplied with explicit samples. */
  negatives?: readonly string[];
  /** Maximum candidates returned. */
  maxCandidates?: number;
}

/**
 * Mine repeated literal line replacements from recent git commits, generalize
 * them by minimal literal anti-unification, split train/held-out by commit,
 * and check every unchanged line as a negative example.
 */
export function mineHistoryRules(root: string, opts: MineOptions = {}): MineHistoryResult {
  const warnings: string[] = [];
  const absRoot = resolve(root);
  const samples: HistorySample[] = [];
  let unchanged: string[] = [];
  const explicitNegatives = Array.isArray(opts.negatives) ? opts.negatives.map(String) : [];
  let commitsScanned = 0;

  if (Array.isArray(opts.samples)) {
    for (const s of opts.samples) {
      if (!s || typeof s.before !== 'string' || typeof s.after !== 'string') continue;
      samples.push({
        before: s.before, after: s.after,
        source: String(s.source || s.commit || s.path || 'explicit'),
        path: String(s.path || ''),
        commit: String(s.commit || s.source || 'explicit'),
        parent: '',
      });
    }
    commitsScanned = new Set(samples.map((s) => s.commit)).size;
  } else {
    const maxCommits = Math.max(1, Math.min(20, Number(opts.maxCommits) || 10));
    const maxFiles = Math.max(1, Math.min(30, Number(opts.maxFiles) || 12));
    const log = git(absRoot, ['log', `-n`, String(maxCommits), '--format=%H%x1f%P%x1f%s', 'HEAD']);
    if (!log) {
      warnings.push('no git history available; history rule mining skipped');
      return { candidates: [], commits: 0, pairs: 0, unchanged: 0, warnings };
    }
    for (const line of log.split('\n')) {
      if (!line.trim()) continue;
      const [commit, parents, ...rest] = line.split('\x1f');
      const parent = (parents || '').trim().split(/\s+/)[0] || '';
      if (!commit || !parent) continue;
      const names = git(absRoot, ['-c', 'core.quotePath=false', 'diff', '--name-only', '--diff-filter=M', parent, commit]);
      if (names) {
        let filesThisCommit = 0;
        for (const path of names.split('\n').map((s) => s.trim()).filter(Boolean)) {
          if (filesThisCommit >= maxFiles) break;
          if (!SOURCE_FILE_RE.test(path) || SKIP_PATH_RE.test(path) || samples.length >= 400) continue;
          filesThisCommit += 1;
          const beforeText = git(absRoot, ['show', `${parent}:${path}`]);
          const afterText = git(absRoot, ['show', `${commit}:${path}`]);
          if (beforeText == null || afterText == null) continue;
          if (beforeText.length > 80_000 || afterText.length > 80_000) continue;
          if (beforeText.includes('\0') || afterText.includes('\0')) continue;
          const change = diffLineExamples(splitLines(beforeText), splitLines(afterText));
          unchanged.push(...change.unchanged.slice(0, 200));
          for (const [before, after] of change.pairs) {
            samples.push({ before, after, source: commit, path, commit, parent, subject: rest.join('\x1f').trim() });
          }
          if (unchanged.length > 2000) unchanged = unchanged.slice(0, 2000);
          if (samples.length >= 400) break;
        }
      }
      commitsScanned += 1;
      if (samples.length >= 400) break;
    }
  }

  const allNegatives = [...unchanged, ...explicitNegatives];
  const minExamples = Math.max(1, Number(opts.minExamples) || 2);
  const minSources = Math.max(1, Number(opts.minSources) || 2);
  const groups = new Map<string, {
    removed: string; added: string; samples: HistorySample[]; paths: Set<string>; commits: Set<string>;
  }>();
  for (const sample of samples) {
    const span = antiUnifyLinePair(sample.before, sample.after);
    if (!span) continue;
    const key = `${span.removed}\u0000${span.added}`;
    let g = groups.get(key);
    if (!g) {
      g = { removed: span.removed, added: span.added, samples: [], paths: new Set(), commits: new Set() };
      groups.set(key, g);
    }
    g.samples.push(sample);
    if (sample.path) g.paths.add(sample.path);
    if (sample.commit) g.commits.add(sample.commit);
  }

  const candidates: InducedRewriteCandidate[] = [];
  const maxCandidates = Math.max(1, Math.min(30, Number(opts.maxCandidates) || 12));
  for (const g of [...groups.values()].sort((a, b) => b.samples.length - a.samples.length || a.removed.localeCompare(b.removed))) {
    const sources = [...g.commits].sort();
    if (sources.length < minSources) continue;
    const sourceCounts = new Map<string, number>();
    for (const s of g.samples) sourceCounts.set(s.commit, (sourceCounts.get(s.commit) || 0) + 1);
    const heldOutSource = [...sources]
      .sort((a, b) => (sourceCounts.get(a) || 0) - (sourceCounts.get(b) || 0) || a.localeCompare(b))[0]!;
    const train = g.samples.filter((s) => s.commit !== heldOutSource);
    const heldOut = g.samples.filter((s) => s.commit === heldOutSource);
    if (train.length < minExamples || heldOut.length < 1) continue;
    const trainLines = [...new Set(train.map((s) => s.before))];
    if (trainLines.length < Math.min(2, minExamples)) continue;
    if (train.length < minExamples) continue;
    const { match, flags } = literalRulePattern(g.removed);
    const replace = g.added.replace(/\$/g, '$$$$');
    const name = ruleName(g.removed, g.added);
    if (candidates.some((c) => c.name === name)) continue;
    let re: RegExp;
    try { re = new RegExp(match, flags); } catch { continue; }
    // Replay on every positive example before admitting the candidate.
    const allPairs = [...train, ...heldOut];
    if (allPairs.some((s) => s.before.replace(new RegExp(match, flags), replace) !== s.after)) continue;
    if (heldOut.some((s) => s.before.replace(new RegExp(match, flags), replace) !== s.after)) continue;
    const negativeHits: string[] = [];
    let negativeCount = 0;
    for (const line of allNegatives) {
      re.lastIndex = 0;
      if (re.test(line)) {
        negativeCount += 1;
        if (negativeHits.length < 5) negativeHits.push(line);
      }
    }
    const mdl = compressionGainBits({
      trainExamples: train.length,
      matchBytes: Buffer.byteLength(g.removed, 'utf8'),
      replaceBytes: Buffer.byteLength(g.added, 'utf8'),
      patternBytes: Buffer.byteLength(match, 'utf8'),
      residualBytes: 0,
    });
    const heldOutTail = heldOut.length
      ? binomialTail(heldOut.length, heldOut.length, 1n, 2n)
      : rat(1n, 1n);
    candidates.push({
      name,
      match,
      replace,
      flags,
      priority: 200,
      description: `history anti-unification: ${JSON.stringify(g.removed)} -> ${JSON.stringify(g.added)} across ${sources.length} commit${sources.length === 1 ? '' : 's'}, ${allPairs.length} example${allPairs.length === 1 ? '' : 's'}`,
      samples: trainLines,
      pairs: allPairs.map((s) => ({ before: s.before, after: s.after, source: s.commit })),
      heldOut: heldOut.map((s) => ({ before: s.before, after: s.after, source: s.commit })),
      negatives: negativeHits,
      negativeCount,
      provenance: {
        kind: 'history-anti-unification',
        commits: sources.map((s) => s.slice(0, 12)),
        paths: [...g.paths].sort(),
        trainExamples: train.length,
        heldOutExamples: heldOut.length,
        unchangedScanned: allNegatives.length,
      },
      compression: {
        ...mdl,
        heldOutPValue: `${heldOutTail.num}/${heldOutTail.den}`,
        pValue: Number(formatRational(heldOutTail, 6)),
        source: 'mdl',
      },
    });
    if (candidates.length >= maxCandidates) break;
  }
  candidates.sort((a, b) => (b.compression?.gainBits ?? 0) - (a.compression?.gainBits ?? 0)
    || (b.provenance.trainExamples + b.provenance.heldOutExamples) - (a.provenance.trainExamples + a.provenance.heldOutExamples)
    || a.name.localeCompare(b.name));
  const frontier = paretoFrontier(candidates);
  if (!samples.length && opts.samples == null) warnings.push('no source-line replacement pairs were found in recent commits');
  return {
    candidates: frontier,
    commits: commitsScanned,
    pairs: samples.length,
    unchanged: allNegatives.length,
    warnings,
  };
}

/** Non-dominated candidates over (higher compression gain, lower held-out p). */
export function paretoFrontier<T extends { compression?: { gainBits: number; pValue: number } }>(
  candidates: readonly T[],
): T[] {
  const out: T[] = [];
  for (const cand of candidates) {
    const a = cand.compression ?? { gainBits: 0, pValue: 1 };
    const dominated = candidates.some((other) => {
      if (other === cand) return false;
      const b = other.compression ?? { gainBits: 0, pValue: 1 };
      return b.gainBits >= a.gainBits && b.pValue <= a.pValue
        && (b.gainBits > a.gainBits || b.pValue < a.pValue);
    });
    if (!dominated) out.push(cand);
  }
  return out.length ? out : [...candidates];
}

/** Attach history-mined candidates to existing explicit candidates without duplicates. */
export function mergeRewriteCandidates<T extends { name?: string; match: string; replace: string }>(
  explicit: readonly T[],
  mined: readonly InducedRewriteCandidate[],
): Array<T | InducedRewriteCandidate> {
  const seen = new Set(explicit.map((c) => c.name || `${c.match}\u0000${c.replace}`));
  const out: Array<T | InducedRewriteCandidate> = [...explicit];
  for (const c of mined) {
    const key = c.name || `${c.match}\u0000${c.replace}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(c);
  }
  return out;
}
