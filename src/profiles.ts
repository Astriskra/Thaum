// Repo-scoped path profiles as data.
//
// A profile records observable facts (EOL, BOM, mode, anchor policy, read-first
// precondition) pinned to a file digest. It is stored by salted path hash so
// raw paths stay out of the metrics ledger, and it is only consulted while the
// current file still matches the digest it was derived from. When bytes move,
// the profile is reported as stale and ignored.

import { createHash } from 'node:crypto';
import { readFileSync, statSync } from 'node:fs';
import { isAbsolute, relative, resolve } from 'node:path';
import { hashTag } from './metrics.js';
import {
  activeLearning, appendLearning, readLearning, foldLearning,
  type LearningEntry,
} from './learn-store.js';
import type { Opts } from './types.js';

export interface PathProfileValue {
  pathHash: string;
  eol?: '\n' | '\r\n';
  bom?: boolean;
  mode?: string;
  maxContext?: number;
  fuzzy?: boolean;
  readFirst?: boolean;
  /** Digest of the file bytes when this profile was derived; absent for a
   * path-hash-only precondition (readFirst) that does not depend on bytes. */
  digest?: string;
  evidence: string[];
  reason: string;
}

export type ProfileStatus = 'active' | 'stale' | 'missing' | 'unreadable' | 'unchecked';

export interface ResolvedPathProfile {
  status: ProfileStatus;
  hash: string;
  profile?: PathProfileValue;
  expectedDigest?: string;
  actualDigest?: string;
  entry?: LearningEntry;
}

export interface PathPolicyResult {
  maxContext?: number;
  fuzzy?: boolean;
  readFirstPaths: string[];
  used: Array<{ path: string; hash: string; profile: PathProfileValue }>;
  stale: Array<{ path: string; hash: string; expected: string; actual: string }>;
  error?: string;
}

/** Normalize a repo-relative path, refusing paths that escape the root. */
export function normalizeRepoPath(root: string, path: unknown): string | null {
  const raw = String(path ?? '').replace(/\\/g, '/').trim();
  if (!raw || raw.includes('\0')) return null;
  const base = resolve(root);
  const abs = isAbsolute(raw) ? resolve(raw) : resolve(base, raw);
  const rel = relative(base, abs);
  if (!rel || rel === '..' || rel.startsWith('../') || rel.startsWith('..\\') || isAbsolute(rel)) return null;
  return rel.replace(/\\/g, '/').normalize('NFC');
}

/** Salted path hash used by both metrics tags and profiles. */
export function pathHashFor(root: string, relPath: string): string {
  return hashTag(root, relPath.replace(/\\/g, '/').normalize('NFC'));
}

/** sha256 of a repo-relative file's bytes, or `absent` when missing. */
export function fileDigest(root: string, relPath: string): string {
  try {
    const buf = readFileSync(resolve(root, relPath));
    return createHash('sha256').update(buf).digest('hex');
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code;
    if (code === 'ENOENT' || code === 'ENOTDIR') return 'absent';
    return `unreadable:${code || 'error'}`;
  }
}

/** Observe the file's current EOL/BOM/mode/digest for a learned profile. */
export function snapshotPathFacts(root: string, relPath: string): {
  digest: string;
  eol?: '\n' | '\r\n';
  bom?: boolean;
  mode?: string;
} {
  const abs = resolve(root, relPath);
  const raw = readFileSync(abs);
  const digest = createHash('sha256').update(raw).digest('hex');
  const text = raw.toString('utf8');
  const bom = text.startsWith('\uFEFF');
  const eol: '\n' | '\r\n' = /\r\n/.test(text) ? '\r\n' : '\n';
  let mode: string | undefined;
  try { mode = (statSync(abs).mode & 0o777).toString(8).padStart(4, '0'); } catch { /* mode unavailable */ }
  return { digest, eol, ...(bom ? { bom: true } : {}), ...(mode ? { mode } : {}) };
}

/** Append (or supersede) a path profile. All values are derived locally. */
export function recordPathProfile(
  root: string,
  input: {
    path: string;
    eol?: '\n' | '\r\n';
    bom?: boolean;
    mode?: string;
    maxContext?: number;
    fuzzy?: boolean;
    readFirst?: boolean;
    digest?: string;
    evidence?: readonly string[];
    reason?: string;
  },
  opts: Opts = {},
): LearningEntry {
  const rel = normalizeRepoPath(root, input.path);
  if (!rel) throw new Error(`path profile target is outside the repository root: ${input.path}`);
  const hash = pathHashFor(root, rel);
  const existing = profileForHash(root, hash, opts);
  const base = existing.status === 'active' && existing.profile ? existing.profile : null;
  const digest = input.digest ?? fileDigest(root, rel);
  const pick = <T>(next: T | undefined, previous: T | undefined): T | undefined => (next !== undefined ? next : previous);
  const eol = pick(input.eol, base?.eol);
  const bom = pick(input.bom, base?.bom);
  const mode = pick(input.mode, base?.mode);
  const maxContext = pick(input.maxContext, base?.maxContext);
  const fuzzy = pick(input.fuzzy, base?.fuzzy);
  const readFirst = pick(input.readFirst, base?.readFirst);
  const value: PathProfileValue = {
    pathHash: hash,
    ...(eol !== undefined ? { eol } : {}),
    ...(bom !== undefined ? { bom } : {}),
    ...(mode !== undefined ? { mode } : {}),
    ...(maxContext !== undefined ? { maxContext } : {}),
    ...(fuzzy !== undefined ? { fuzzy } : {}),
    ...(readFirst !== undefined ? { readFirst } : {}),
    digest,
    evidence: [...new Set([...(base?.evidence || []), ...(input.evidence || [])].map(String))],
    reason: input.reason || 'learned path profile',
  };
  const row = appendLearning(root, {
    collection: 'path-profile',
    id: hash,
    value,
    evidence: value.evidence,
    digest,
    reason: value.reason,
  }, opts);
  return { ...row, status: 'active' };
}

export function profileForHash(root: string, hash: string, opts: Opts, now = Date.now()): ResolvedPathProfile {
  let entries: LearningEntry[];
  try {
    entries = foldLearning(readLearning(root, opts), now)
      .filter((e) => e.collection === 'path-profile' && e.id === hash);
  } catch (err) {
    return { status: 'unreadable', hash, actualDigest: `error:${(err as Error).message}` };
  }
  if (!entries.length) return { status: 'missing', hash };
  const latest = entries[entries.length - 1]!;
  if (latest.status !== 'active') return { status: 'missing', hash };
  const profile = latest.value as PathProfileValue;
  if (!profile || typeof profile !== 'object' || profile.pathHash !== hash) {
    return { status: 'missing', hash };
  }
  // Digest is checked by the caller when it knows the path and the profile has
  // one; a path-hash-only readFirst precondition is byte-independent.
  return {
    status: 'active',
    hash,
    profile,
    ...(profile.digest ? { expectedDigest: profile.digest } : {}),
    entry: latest,
  };
}

/** Resolve the active profile for one path and verify its digest. */
export function profileForPath(
  root: string,
  path: unknown,
  opts: Opts = {},
  now = Date.now(),
): ResolvedPathProfile {
  const rel = normalizeRepoPath(root, path);
  if (!rel) return { status: 'missing', hash: '' };
  const hash = pathHashFor(root, rel);
  const resolved = profileForHash(root, hash, opts, now);
  if (!resolved.profile) return resolved;
  if (!resolved.expectedDigest) return resolved;
  const actual = fileDigest(root, rel);
  if (actual !== resolved.expectedDigest) {
    return { ...resolved, status: 'stale', actualDigest: actual };
  }
  return { ...resolved, actualDigest: actual };
}

/** Profile entries by salted hash; byte status is `unchecked` without a path. */
export function pathProfiles(root: string, opts: Opts = {}, now = Date.now()): Array<{
  hash: string;
  profile: PathProfileValue;
  status: 'unchecked';
  expectedDigest?: string;
  currentDigest?: string;
  entry: LearningEntry;
}> {
  const active = activeLearning(root, 'path-profile', opts, now);
  return active.map((entry) => {
    const profile = entry.value as PathProfileValue;
    const hash = String(entry.id);
    // Profiles are keyed by salted hash, so drift cannot be checked here.
    // Callers that know the path use profileForPath for byte-verified status.
    return {
      hash, profile, status: 'unchecked' as const,
      ...(profile.digest ? { expectedDigest: profile.digest } : {}),
      entry,
    };
  });
}

/**
 * Effective learned anchor/precondition policy for a set of repo paths.
 * A stale or unreadable profile contributes nothing; stale ones are reported.
 */
export function learnedPathPolicy(root: string | null | undefined, paths: readonly unknown[], opts: Opts = {}): PathPolicyResult {
  const out: PathPolicyResult = { readFirstPaths: [], used: [], stale: [] };
  if (!root) return out;
  for (const raw of [...new Set(paths.map((p) => String(p ?? '')).filter(Boolean))]) {
    const rel = normalizeRepoPath(root, raw);
    if (!rel) continue;
    const resolved = profileForPath(root, rel, opts);
    if (resolved.status === 'unreadable') {
      out.error = resolved.actualDigest?.replace(/^error:/, '') || 'unreadable learning store';
      continue;
    }
    if (resolved.status === 'stale' && resolved.profile) {
      out.stale.push({
        path: rel,
        hash: resolved.hash,
        expected: String(resolved.expectedDigest || ''),
        actual: String(resolved.actualDigest || 'unknown'),
      });
      continue;
    }
    if (resolved.status !== 'active' || !resolved.profile) continue;
    const p = resolved.profile;
    if (p.readFirst) out.readFirstPaths.push(rel);
    if (typeof p.maxContext === 'number' && Number.isFinite(p.maxContext)) {
      out.maxContext = Math.max(out.maxContext ?? 0, p.maxContext);
    }
    if (p.fuzzy === true) out.fuzzy = true;
    out.used.push({ path: rel, hash: resolved.hash, profile: p });
  }
  return out;
}
