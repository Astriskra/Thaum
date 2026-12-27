// Scoped adaptation data: conditional rules, harness profiles and signed lesson
// bundles. Everything is fixed-vocabulary data read at turn start; nothing here
// changes behaviour without a signed learning entry.

import { createHash, createPrivateKey, createPublicKey, generateKeyPairSync, sign, verify } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { activeLearning, appendLearning, foldLearning, previewAppendLearningMany, readLearning, type LearningEntry } from './learn-store.js';
import { applyOpsToDisk } from './apply.js';
import { readJournal } from './journal.js';
import { relative, resolve } from 'node:path';
import { classifyToolName, findParam, indexTools } from './tool-adapter.js';
import type { Opts } from './types.js';

export interface LearningRuleValue {
  id: string;
  when: Record<string, string>;
  then: Record<string, unknown>;
  priority?: number;
  evidence: string[];
  reason: string;
}

const RULE_WHEN_KEYS = new Set(['lang', 'tier', 'rule', 'shape', 'size', 'candidates', 'kind', 'reason', 'format', 'intent', 'harness']);

export function learningRules(root: string, opts: Opts = {}, now = Date.now()): Array<{ entry: LearningEntry; value: LearningRuleValue }> {
  return activeLearning(root, 'rule', opts, now)
    .map((entry) => ({ entry, value: entry.value as LearningRuleValue }))
    .filter((r) => r.value && typeof r.value.when === 'object' && typeof r.value.then === 'object')
    .sort((a, b) => Number(a.value.priority ?? 100) - Number(b.value.priority ?? 100) || String(a.entry.id).localeCompare(String(b.entry.id)));
}

/** Evaluate matching conditional rules in priority order; later rules override earlier keys. */
export function evaluateLearningRules(root: string | null | undefined, context: Record<string, unknown>, opts: Opts = {}, now = Date.now()): {
  patch: Record<string, unknown>;
  matched: string[];
  error?: string;
} {
  if (!root) return { patch: {}, matched: [] };
  let rules: Array<{ entry: LearningEntry; value: LearningRuleValue }>;
  try { rules = learningRules(root, opts, now); } catch (err) {
    return { patch: {}, matched: [], error: (err as Error).message };
  }
  const patch: Record<string, unknown> = {};
  const matched: string[] = [];
  for (const { entry, value } of rules) {
    const conditions = Object.entries(value.when || {});
    if (!conditions.length || conditions.some(([k]) => !RULE_WHEN_KEYS.has(k))) continue;
    const ok = conditions.every(([k, want]) => {
      const got = String(context[k] ?? '').toLowerCase();
      return want === '*' || got === String(want).toLowerCase();
    });
    if (!ok) continue;
    matched.push(String(entry.id));
    for (const [k, v] of Object.entries(value.then || {})) {
      // Only a small safe vocabulary may change runtime options.
      if (['preflightRead', 'verify', 'fuzzy', 'maxContext', 'keepTrailingWs'].includes(k)) patch[k] = v;
    }
  }
  return { patch, matched };
}

export function recordLearningRule(
  root: string,
  input: { when: Record<string, string>; then: Record<string, unknown>; priority?: number; ttlMs?: number; evidence?: readonly string[]; reason?: string },
  opts: Opts = {},
): LearningEntry {
  const when: Record<string, string> = {};
  for (const [k, v] of Object.entries(input.when || {})) {
    if (!RULE_WHEN_KEYS.has(k)) throw new Error(`unsupported rule context key: ${k}`);
    const token = String(v ?? '').toLowerCase().replace(/[^a-z0-9_:.-]+/g, '_').slice(0, 40);
    if (token) when[k] = token;
  }
  const then: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(input.then || {})) {
    if (!['preflightRead', 'verify', 'fuzzy', 'maxContext', 'keepTrailingWs'].includes(k)) throw new Error(`unsupported rule action: ${k}`);
    then[k] = v;
  }
  const id = input.when && Object.keys(when).length
    ? `rule_${createHash('sha1').update(JSON.stringify({ when, then })).digest('hex').slice(0, 12)}`
    : `rule_${createHash('sha1').update(JSON.stringify(then)).digest('hex').slice(0, 12)}`;
  const value: LearningRuleValue = {
    id,
    when,
    then,
    priority: Number.isFinite(Number(input.priority)) ? Number(input.priority) : 100,
    evidence: [...new Set((input.evidence || []).map(String))],
    reason: input.reason || 'learned conditional rule',
  };
  const row = appendLearning(root, {
    collection: 'rule', id, value, evidence: value.evidence,
    ...(input.ttlMs !== undefined ? { ttlMs: input.ttlMs } : {}),
    reason: value.reason,
  }, opts);
  return { ...row, status: 'active' };
}

/* --------------------------- harness profile facts ------------------------ */

export interface HarnessProfileValue {
  fingerprint: string;
  dialect: string;
  toolKinds: Record<string, string[]>;
  params: Record<string, string | null>;
  signature: string;
}

/** Deterministic profile derived from the request's tool schemas only. */
export function deriveHarnessProfile(tools: unknown[], dialect = 'unknown'): HarnessProfileValue {
  const index = indexTools(tools);
  const toolKinds: Record<string, string[]> = {};
  for (const t of index) {
    const kind = classifyToolName(t.name);
    (toolKinds[kind] ||= []).push(t.name.toLowerCase());
  }
  for (const k of Object.keys(toolKinds)) toolKinds[k] = [...new Set(toolKinds[k])].sort();
  const params: Record<string, string | null> = {};
  for (const kind of ['edit', 'write', 'read', 'patch', 'bash', 'question']) {
    const hit = index.find((t) => classifyToolName(t.name) === kind);
    if (!hit) { params[kind] = null; continue; }
    params[kind] = ['path', 'oldString', 'newString', 'content', 'command', 'askPrompt']
      .map((logical) => `${logical}:${findParam(hit, logical) ?? '-'}`).join(',');
  }
  const body = { dialect: String(dialect || 'unknown'), toolKinds, params };
  const fingerprint = createHash('sha1').update(JSON.stringify(body)).digest('hex').slice(0, 12);
  return { fingerprint, dialect: body.dialect, toolKinds, params, signature: fingerprint };
}

export function recordHarnessProfile(root: string, profile: HarnessProfileValue, evidence: readonly string[] = [], opts: Opts = {}): LearningEntry {
  const row = appendLearning(root, {
    collection: 'harness-profile', id: profile.fingerprint, value: profile,
    evidence: [...new Set(evidence.map(String))], reason: 'measured harness tool schema profile',
  }, opts);
  return { ...row, status: 'active' };
}

export function harnessProfiles(root: string, opts: Opts = {}, now = Date.now()): LearningEntry[] {
  return activeLearning(root, 'harness-profile', opts, now);
}

/* --------------------------- signed lesson bundles ------------------------ */

export interface LearningBundle {
  format: 'thaum-learning-bundle';
  version: 1;
  exportedAt: string;
  entries: Array<{
    collection: string; id: string; value: unknown; evidence?: string[];
    digest?: string; ttlMs?: number; reason?: string; at: string;
  }>;
  chainHead: string | null;
  publicKey: string;
  fingerprint: string;
  signature: string;
}

function bundleKey(root: string, opts: Opts = {}): { privateKey: string; publicKey: string; fingerprint: string } {
  const dir = join(root, opts.journalDir || '.thaum');
  const file = join(dir, 'learning-key.json');
  if (existsSync(file)) {
    const saved = JSON.parse(readFileSync(file, 'utf8'));
    if (saved?.privateKey && saved?.publicKey) {
      const fingerprint = createHash('sha256').update(String(saved.publicKey)).digest('hex').slice(0, 16);
      return { privateKey: String(saved.privateKey), publicKey: String(saved.publicKey), fingerprint };
    }
  }
  const pair = generateKeyPairSync('ed25519');
  const privateKey = pair.privateKey.export({ type: 'pkcs8', format: 'pem' }).toString();
  const publicKey = pair.publicKey.export({ type: 'spki', format: 'pem' }).toString();
  mkdirSync(dir, { recursive: true });
  writeFileSync(file, `${JSON.stringify({ privateKey, publicKey }, null, 2)}\n`, { mode: 0o600 });
  const fingerprint = createHash('sha256').update(publicKey).digest('hex').slice(0, 16);
  return { privateKey, publicKey, fingerprint };
}

function bundlePayload(b: Omit<LearningBundle, 'publicKey' | 'fingerprint' | 'signature'>): string {
  return JSON.stringify({ format: b.format, version: b.version, exportedAt: b.exportedAt, entries: b.entries, chainHead: b.chainHead });
}

/** Export active, non-expired lessons as a signed, inspectable bundle. */
export function exportLearningBundle(root: string, opts: Opts = {}, now = Date.now()): LearningBundle {
  const rows = readLearning(root, opts);
  const entries = foldLearning(rows, now)
    .filter((e) => e.status === 'active')
    .map((e) => ({
      collection: e.collection, id: e.id, value: e.value,
      ...(e.evidence ? { evidence: e.evidence } : {}),
      ...(e.digest ? { digest: e.digest } : {}),
      ...(e.ttlMs !== undefined ? { ttlMs: e.ttlMs } : {}),
      ...(e.reason ? { reason: e.reason } : {}),
      at: e.at,
    }));
  const base = {
    format: 'thaum-learning-bundle' as const,
    version: 1 as const,
    exportedAt: new Date(now).toISOString(),
    entries,
    chainHead: rows.length ? rows[rows.length - 1]!.hash : null,
  };
  const key = bundleKey(root, opts);
  const signature = sign(null, Buffer.from(bundlePayload(base)), createPrivateKey(key.privateKey)).toString('base64');
  return { ...base, publicKey: key.publicKey, fingerprint: key.fingerprint, signature };
}

function looksSecret(value: unknown): boolean {
  try {
    return /(?:api[_-]?key|private[_-]?key|password|passphrase|secret)["']?\s*[:=]\s*["']?[A-Za-z0-9+/=_-]{12,}/i
      .test(JSON.stringify(value));
  } catch { return false; }
}

/** Verify and import a signed bundle as a journaled learning transaction. */
export function importLearningBundle(root: string, bundle: unknown, opts: Opts = {}): {
  ok: boolean;
  accepted: number;
  skipped: number;
  verified: boolean;
  fingerprint?: string;
  txn?: string;
  errors: string[];
} {  const out: {
    ok: boolean; accepted: number; skipped: number; verified: boolean;
    fingerprint?: string; txn?: string; errors: string[];
  } = { ok: false, accepted: 0, skipped: 0, verified: false, errors: [] as string[] };
  const b = bundle as LearningBundle;
  if (!b || b.format !== 'thaum-learning-bundle' || b.version !== 1 || !Array.isArray(b.entries) || typeof b.signature !== 'string') {
    out.errors.push('not a valid thaum-learning-bundle v1');
    return out;
  }
  try {
    const publicKey = createPublicKey(b.publicKey);
    const okSig = verify(null, Buffer.from(bundlePayload(b)), publicKey, Buffer.from(b.signature, 'base64'));
    if (!okSig) { out.errors.push('bundle signature does not verify'); return out; }
    out.verified = true;
    out.fingerprint = createHash('sha256').update(String(b.publicKey)).digest('hex').slice(0, 16);
  } catch (err) {
    out.errors.push(`bundle signature check failed: ${(err as Error).message}`);
    return out;
  }
  if (b.entries.some((e) => !e || typeof e.collection !== 'string' || typeof e.id !== 'string' || looksSecret(e.value))) {
    out.errors.push('bundle entry is malformed or looks like captured secret material');
    return out;
  }
  // Compute all imported rows in one hash-chain preview and land them as a
  // normal journaled file transaction (actor learn-import, parents bundle head).
  const active = foldLearning(readLearning(root, opts));
  const inputs: Array<Parameters<typeof previewAppendLearningMany>[1][number]> = [];
  for (const e of b.entries) {
    const already = active.some((x) => x.status === 'active'
      && x.collection === e.collection && x.id === e.id && JSON.stringify(x.value) === JSON.stringify(e.value));
    if (already) { out.skipped += 1; continue; }
    inputs.push({
      collection: e.collection, id: e.id, value: e.value,
      evidence: [...(e.evidence || []), `bundle:${b.chainHead || 'unknown'}`],
      ...(e.digest ? { digest: e.digest } : {}),
      ...(e.ttlMs !== undefined ? { ttlMs: e.ttlMs } : {}),
      reason: `imported lesson (${e.reason || 'bundle'})`,
    });
  }
  if (!inputs.length) { out.ok = true; return out; }
  const preview = previewAppendLearningMany(root, inputs, opts);
  const rel = relative(resolve(root), resolve(preview.file)).replace(/\\/g, '/');
  const result = applyOpsToDisk([{ kind: 'write', path: rel, content: preview.nextContent }], {
    ...opts, root: resolve(root), actor: 'learn-import',
    request: `import learning bundle ${b.fingerprint || ''}`.trim(),
    parents: b.chainHead ? [b.chainHead] : [],
    force: true, allowPaths: [rel],
  });
  if (result.errors.length) {
    out.errors.push(...result.errors);
    return out;
  }
  out.accepted = inputs.length;
  try {
    const entries = readJournal(root).entries;
    for (let i = entries.length - 1; i >= 0; i -= 1) {
      if (entries[i]?.actor === 'learn-import') { out.txn = String(entries[i]?.txn || ''); break; }
    }
  } catch { /* txn is advisory */ }
  out.ok = true;
  return out;
}

/** Compact one-line summary of active rules + harness profiles for state/CLI. */
export function adaptationSummary(root: string, opts: Opts = {}): string {
  try {
    const rules = learningRules(root, opts);
    const profiles = harnessProfiles(root, opts);
    return `rules: ${rules.length} active · harness profiles: ${profiles.length}`;
  } catch (err) {
    return `rules: unavailable (${(err as Error).message})`;
  }
}
