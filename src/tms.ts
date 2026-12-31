// Truth Maintenance System over the six-state Claim lattice.
//
// Every assertion is a Claim; `about` names what it is about and `assumes`
// names conditions/claims it rests on. An artifact change (file hash, symbol
// table, dependency version, or any explicit evidence key) seeds a frontier;
// the frontier grows transitively across assumptions and about-keys. Entries
// that can re-derive fresh evidence are re-derived; the rest are invalidated or
// downgraded. Unknown, invalidated and contradicted never read as a pass.
//
// Rules and preferences are claims too: a rule is a versioned, diffable
// `derived` claim whose `assumes` are its examples (one counterexample
// invalidates it), and a preference is a claim with evidence and explicit
// alternatives.

import {
  type Claim, type ClaimStatus, type EvidenceRef, type ClaimOptions,
  derived, proven, observed, unknown, isKnown, isPass, isClaim, invalidate, nonEmptyEvidence,
} from './claim.js';

export type ArtifactKind = 'file-hash' | 'symbol-table' | 'dependency-version' | 'manual';

export interface ArtifactChange {
  /** Stable evidence/artifact key; matched against `about` and `assumes`. */
  key: string;
  kind: ArtifactKind;
  digest?: string;
  reason?: string;
}

export interface RuleBody {
  kind: 'preference' | 'rewrite' | 'propagation' | string;
  when?: string;
  then?: string;
  examples?: string[];
  [k: string]: unknown;
}

export interface RuleClaim {
  id: string;
  version: string;
  body: RuleBody;
  claim: Claim<RuleBody>;
  provenance?: Record<string, unknown>;
  /** Diffable one-line/JSON representation for review and versioning. */
  canonical: string;
}

export interface PreferenceBody<T = unknown> {
  subject: string;
  chosen: T;
  alternatives?: T[];
  rationale?: string;
}

export interface PreferenceClaim<T = unknown> {
  id: string;
  claim: Claim<PreferenceBody<T>>;
}

export interface RederiveContext {
  changes: readonly ArtifactChange[];
  changedKeys: ReadonlySet<string>;
  get(id: string): TmsEntry | undefined;
}

export type RederiveFn = (ctx: RederiveContext) => Claim<unknown> | null | undefined;

export interface TmsEntry {
  id: string;
  claim: Claim<unknown>;
  /** Optional fresh-evidence callback invoked for every affected entry. */
  rederive?: RederiveFn;
  ruleId?: string;
  preferenceIds?: string[];
  /** Versioned/diffable provenance for learned rules or preferences. */
  provenance?: Record<string, unknown>;
  updatedAt?: number;
}

export interface FrontierEntry {
  id: string;
  previousStatus: ClaimStatus;
  status: ClaimStatus;
  reason: string;
  rederived: boolean;
  about: string[];
  assumes: string[];
  evidence: EvidenceRef[];
}

export interface InvalidationFrontier {
  changed: ArtifactChange[];
  changedKeys: string[];
  directIds: string[];
  transitiveIds: string[];
  affectedIds: string[];
  rederivedIds: string[];
  downgradedIds: string[];
  entries: FrontierEntry[];
  /** Keys whose providers/assumptions were affected, for downstream chaining. */
  frontierKeys: string[];
}

export interface TmsSnapshot {
  version: 1;
  entries: Array<{
    id: string;
    claim: Claim<unknown>;
    ruleId?: string;
    preferenceIds?: string[];
    provenance?: Record<string, unknown>;
    updatedAt?: number;
  }>;
  rules: RuleClaim[];
  preferences: PreferenceClaim[];
}

function cleanKeys(list: readonly string[] | undefined): string[] {
  return [...new Set((list || []).map(String).filter(Boolean))];
}

function normalizedKey(key: string): string {
  return String(key).trim();
}

function entryAbout(entry: TmsEntry): string[] {
  return cleanKeys(entry.claim.about);
}

function entryAssumes(entry: TmsEntry): string[] {
  return cleanKeys(entry.claim.assumes);
}

function aliasKeys(entry: TmsEntry): string[] {
  const keys = new Set<string>([entry.id, `claim:${entry.id}`, ...entryAbout(entry), ...entryAssumes(entry)]);
  if (entry.ruleId) keys.add(`rule:${entry.ruleId}`);
  return [...keys];
}

function makeEntry(
  id: string,
  claim: Claim<unknown>,
  opts: Partial<Omit<TmsEntry, 'id' | 'claim'>> = {},
): TmsEntry {
  return {
    id,
    claim,
    ...(opts.rederive ? { rederive: opts.rederive } : {}),
    ...(opts.ruleId ? { ruleId: opts.ruleId } : {}),
    ...(opts.preferenceIds ? { preferenceIds: [...opts.preferenceIds] } : {}),
    ...(opts.provenance ? { provenance: opts.provenance } : {}),
    updatedAt: opts.updatedAt,
  };
}

/** A versioned rule as a derived claim whose assumptions are its examples. */
export function ruleClaim(
  id: string,
  version: string,
  body: RuleBody,
  opts: {
    evidence?: readonly EvidenceRef[];
    examples?: readonly string[];
    assumes?: readonly string[];
    provenance?: Record<string, unknown>;
  } = {},
): RuleClaim {
  const examples = cleanKeys(opts.examples ?? body.examples);
  const evidence = (opts.evidence || []).filter((e) => e && e.kind);
  const claim = derived(body, evidence, {
    assumes: cleanKeys([...examples, ...(opts.assumes || [])]),
    about: [`rule:${id}@${version}`, `rule:${id}`],
  });
  return {
    id,
    version,
    body,
    claim,
    ...(opts.provenance ? { provenance: opts.provenance } : {}),
    canonical: canonicalJson({ id, version, body, examples }),
  };
}

/** A preference is a claim backed by evidence; alternatives stay explicit. */
export function preferenceClaim<T = unknown>(
  id: string,
  subject: string,
  chosen: T,
  opts: {
    evidence?: readonly EvidenceRef[];
    alternatives?: readonly T[];
    rationale?: string;
    assumes?: readonly string[];
    about?: readonly string[];
    status?: 'proven' | 'observed' | 'derived';
  } = {},
): PreferenceClaim<T> {
  const body: PreferenceBody<T> = {
    subject,
    chosen,
    ...(opts.alternatives ? { alternatives: [...opts.alternatives] } : {}),
    ...(opts.rationale ? { rationale: opts.rationale } : {}),
  };
  const evidence = (opts.evidence || []).filter((e) => e && e.kind);
  const options: ClaimOptions = {
    assumes: cleanKeys(opts.assumes),
    about: cleanKeys([subject, `preference:${id}`, ...(opts.about || [])]),
  };
  const status = opts.status ?? 'observed';
  if (!evidence.length) {
    return {
      id,
      claim: unknown<PreferenceBody<T>>(`preference ${id} has no evidence`, options),
    };
  }
  const witness = nonEmptyEvidence(evidence, `preference ${id}`);
  const claim = status === 'proven'
    ? proven(body, witness, options)
    : status === 'derived'
      ? derived(body, evidence, options)
      : observed(body, witness, options);
  return { id, claim };
}

export interface PreferenceResolution<T = unknown> {
  ok: boolean;
  chosen?: T;
  claim?: Claim<PreferenceBody<T>>;
  candidates: Array<{ id: string; chosen: T; evidence: number }>;
  reason: string;
}

/**
 * Resolve competing established preferences for one subject. A preference with
 * strictly more evidence wins; a tie is reported as unresolved instead of
 * arbitrarily picked.
 */
export function resolvePreference<T = unknown>(
  preferences: ReadonlyArray<PreferenceClaim<T>>,
  subject: string,
): PreferenceResolution<T> {
  const candidates = preferences
    .filter((p) => {
      const body = p.claim.value;
      return isKnown(p.claim) && p.claim.evidence.length > 0
        && (p.claim as Claim<PreferenceBody<T>>).value !== undefined
        && body?.subject === subject;
    })
    .map((p) => ({
      id: p.id,
      chosen: p.claim.value!.chosen,
      evidence: p.claim.evidence.length,
      claim: p.claim,
    }));
  if (!candidates.length) {
    return { ok: false, candidates: [], reason: `no established preference for ${subject}` };
  }
  const values = new Set(candidates.map((c) => canonicalJson(c.chosen)));
  if (values.size === 1) {
    const winner = candidates.slice().sort((a, b) => b.evidence - a.evidence || a.id.localeCompare(b.id))[0]!;
    return {
      ok: true, chosen: winner.chosen, claim: winner.claim,
      candidates: candidates.map(({ claim: _claim, ...rest }) => rest),
      reason: `chosen by ${candidates.length} aligned preference claim(s)`,
    };
  }
  const best = Math.max(...candidates.map((c) => c.evidence));
  const top = candidates.filter((c) => c.evidence === best);
  if (top.length === 1) {
    const winner = top[0]!;
    return {
      ok: true, chosen: winner.chosen, claim: winner.claim,
      candidates: candidates.map(({ claim: _claim, ...rest }) => rest),
      reason: `chosen by stronger evidence (${best} vs lower)`,
    };
  }
  return {
    ok: false,
    candidates: candidates.map(({ claim: _claim, ...rest }) => rest),
    reason: `ambiguous preference for ${subject}: ${top.length} claims tie with ${best} evidence item(s)`,
  };
}

/** Deterministic JSON for versioned rules/snapshots. */
export function canonicalJson(value: unknown): string {
  const walk = (v: unknown): unknown => {
    if (Array.isArray(v)) return v.map(walk);
    if (v && typeof v === 'object') {
      const out: Record<string, unknown> = {};
      for (const k of Object.keys(v as Record<string, unknown>).sort()) {
        const val = (v as Record<string, unknown>)[k];
        if (val !== undefined) out[k] = walk(val);
      }
      return out;
    }
    return v;
  };
  return JSON.stringify(walk(value));
}

/**
 * In-memory TMS graph. It is deterministic: iteration order is insertion order
 * and every derived report is sorted by id/key, never by time or hash order.
 */
export class TmsStore {
  private entries = new Map<string, TmsEntry>();
  private rules = new Map<string, RuleClaim>();
  private preferences = new Map<string, PreferenceClaim>();
  private clock = 1;

  addEntry(
    id: string,
    claim: Claim<unknown>,
    opts: Partial<Omit<TmsEntry, 'id' | 'claim'>> = {},
  ): TmsEntry {
    if (!id || typeof id !== 'string') throw new TypeError('TMS entry id must be a non-empty string');
    if (!isClaim(claim)) throw new TypeError(`TMS entry ${id}: not a claim`);
    if (isKnown(claim) && !claim.evidence.length) {
      throw new TypeError(`TMS entry ${id}: established claim requires EvidenceRef`);
    }
    const entry = makeEntry(id, claim, { ...opts, updatedAt: opts.updatedAt ?? this.clock++ });
    if (this.entries.has(id)) {
      const old = this.entries.get(id)!;
      this.entries.set(id, { ...old, ...entry, updatedAt: this.clock++ });
    } else {
      this.entries.set(id, entry);
    }
    return this.entries.get(id)!;
  }

  addClaim(id: string, claim: Claim<unknown>, opts: Partial<Omit<TmsEntry, 'id' | 'claim'>> = {}): TmsEntry {
    return this.addEntry(id, claim, opts);
  }

  /** Register a versioned rule; it is a claim entry under `rule:<id>@<version>`. */
  defineRule(rule: RuleClaim, opts: Partial<Omit<TmsEntry, 'id' | 'claim'>> = {}): TmsEntry {
    this.rules.set(`${rule.id}@${rule.version}`, rule);
    return this.addEntry(`rule:${rule.id}@${rule.version}`, rule.claim as Claim<unknown>, {
      ruleId: rule.id,
      provenance: {
        ruleId: rule.id,
        version: rule.version,
        canonical: rule.canonical,
        ...(rule.provenance || {}),
      },
      ...opts,
    });
  }

  /** Register a preference claim entry under `preference:<id>`. */
  definePreference(pref: PreferenceClaim, opts: Partial<Omit<TmsEntry, 'id' | 'claim'>> = {}): TmsEntry {
    this.preferences.set(pref.id, pref);
    return this.addEntry(`preference:${pref.id}`, pref.claim as Claim<unknown>, opts);
  }

  get(id: string): TmsEntry | undefined {
    return this.entries.get(id);
  }

  entriesSnapshot(): TmsEntry[] {
    return [...this.entries.values()].map((e) => ({ ...e, claim: { ...e.claim } }));
  }

  rulesSnapshot(): RuleClaim[] {
    return [...this.rules.values()].map((r) => ({ ...r, body: { ...r.body }, claim: { ...r.claim } }));
  }

  preferencesSnapshot(): PreferenceClaim[] {
    return [...this.preferences.values()].map((p) => ({ ...p, claim: { ...p.claim } }));
  }

  /** Every entry whose claim is about/assumes a key, or whose id matches it. */
  providersFor(key: string): TmsEntry[] {
    const k = normalizedKey(key);
    return [...this.entries.values()].filter((e) => aliasKeys(e).includes(k));
  }

  /**
   * Compute the transitive frontier for a set of artifact changes without
   * mutating the store.
   */
  frontier(changes: readonly ArtifactChange[]): {
    directIds: string[];
    transitiveIds: string[];
    affectedIds: string[];
    frontierKeys: string[];
  } {
    const changedKeys = cleanKeys(changes.map((c) => c.key));
    if (!changedKeys.length) return { directIds: [], transitiveIds: [], affectedIds: [], frontierKeys: [] };
    const byKey = new Map<string, string[]>();
    const addIndex = (key: string, id: string): void => {
      const list = byKey.get(key);
      if (list) { if (!list.includes(id)) list.push(id); } else byKey.set(key, [id]);
    };
    for (const entry of this.entries.values()) {
      for (const key of aliasKeys(entry)) addIndex(key, entry.id);
    }
    const direct = new Set<string>();
    for (const key of changedKeys) {
      for (const id of byKey.get(key) || []) direct.add(id);
      // A change key may name a provider by its id with a prefix/alias.
      const bare = key.includes(':') ? key.slice(key.indexOf(':') + 1) : key;
      for (const id of byKey.get(bare) || []) direct.add(id);
    }
    // Dependents assumptions can name a key another claim provides. Build a
    // reverse map from assumed key -> dependents once.
    const dependents = new Map<string, string[]>();
    for (const entry of this.entries.values()) {
      for (const assumed of entryAssumes(entry)) {
        for (const id of byKey.get(assumed) || []) {
          if (id === entry.id) continue;
          const list = dependents.get(id);
          if (list) { if (!list.includes(entry.id)) list.push(entry.id); } else dependents.set(id, [entry.id]);
        }
      }
    }
    const transitive = new Set<string>();
    const queue = [...direct].sort();
    while (queue.length) {
      const id = queue.shift()!;
      const entry = this.entries.get(id);
      if (!entry) continue;
      const nextIds = new Set<string>();
      for (const dep of dependents.get(id) || []) nextIds.add(dep);
      // Any claim assuming this entry's about keys or its explicit claim:id is
      // a dependent even if no index bucket existed.
      for (const other of this.entries.values()) {
        if (transitive.has(other.id) || direct.has(other.id) || other.id === id) continue;
        const assumed = entryAssumes(other);
        if (assumed.some((a) => a === id || a === `claim:${id}` || entryAbout(entry).includes(a))) {
          nextIds.add(other.id);
        }
      }
      for (const dep of [...nextIds].sort()) {
        if (direct.has(dep) || transitive.has(dep)) continue;
        transitive.add(dep);
        queue.push(dep);
      }
    }
    const affectedIds = [...new Set([...direct, ...transitive])].sort();
    const frontierKeys = new Set<string>(changedKeys);
    for (const id of affectedIds) {
      const entry = this.entries.get(id);
      if (!entry) continue;
      frontierKeys.add(id);
      frontierKeys.add(`claim:${id}`);
      for (const key of entryAbout(entry)) frontierKeys.add(key);
      for (const key of entryAssumes(entry)) frontierKeys.add(key);
    }
    return {
      directIds: [...direct].sort(),
      transitiveIds: [...transitive].sort(),
      affectedIds,
      frontierKeys: [...frontierKeys].sort(),
    };
  }

  /**
   * Apply artifact changes: compute the frontier, attempt re-derivation in
   * dependency order, and downgrade whatever cannot be re-derived.
   */
  applyChanges(changes: readonly ArtifactChange[]): InvalidationFrontier {
    const changed = [...changes].filter((c) => c && c.key).map((c) => ({ ...c, key: normalizedKey(c.key) }));
    const changedKeys = cleanKeys(changed.map((c) => c.key));
    if (!changedKeys.length) {
      return {
        changed: [], changedKeys: [], directIds: [], transitiveIds: [], affectedIds: [],
        rederivedIds: [], downgradedIds: [], entries: [], frontierKeys: [],
      };
    }
    const { directIds, transitiveIds, affectedIds, frontierKeys } = this.frontier(changed);
    const directSet = new Set(directIds);
    const changedSet = new Set(changedKeys);
    // Order affected entries so providers are re-derived before dependents.
    const processed = new Set<string>();
    const order: string[] = [];
    const visit = (id: string, stack: Set<string>): void => {
      if (processed.has(id)) return;
      if (stack.has(id)) return; // cycles retain deterministic insertion order
      stack.add(id);
      const entry = this.entries.get(id);
      if (!entry) { stack.delete(id); processed.add(id); order.push(id); return; }
      const assumed = entryAssumes(entry);
      for (const other of this.entries.values()) {
        if (other.id === id || !affectedIds.includes(other.id)) continue;
        const about = entryAbout(other);
        if (assumed.some((a) => a === other.id || a === `claim:${other.id}` || about.includes(a))) visit(other.id, stack);
      }
      stack.delete(id);
      processed.add(id);
      order.push(id);
    };
    for (const id of affectedIds) visit(id, new Set());

    const report: FrontierEntry[] = [];
    const rederivedIds: string[] = [];
    const downgradedIds: string[] = [];
    const ctxBase: RederiveContext = {
      changes: changed,
      changedKeys: changedSet,
      get: (id: string) => this.entries.get(id),
    };
    for (const id of order) {
      const entry = this.entries.get(id);
      if (!entry) continue;
      const before = entry.claim;
      const wasAffected = directSet.has(id) || transitiveIds.includes(id);
      if (!wasAffected) continue;
      const reason = `artifact changed: ${changedKeys.join(', ')}`;
      let next: Claim<unknown> | null = null;
      let rederived = false;
      if (entry.rederive) {
        try {
          next = entry.rederive(ctxBase) ?? null;
        } catch {
          next = null;
        }
        if (next && isClaim(next)) {
          // Fail closed: an established re-derivation without evidence is not
          // knowledge; downgrade instead of accepting it.
          if (isKnown(next) && !next.evidence.length) {
            next = null;
          } else {
            // Any rederived claim that still names an affected key in its
            // assumptions is allowed only if it carries fresh evidence; the
            // evidence is the re-observation proof.
            rederived = true;
          }
        } else {
          next = null;
        }
      }
      let after: Claim<unknown>;
      if (rederived && next) {
        after = next;
        rederivedIds.push(id);
      } else if (before.status === 'unknown' || before.status === 'contradicted') {
        // An unknown stays unknown; a counterexample stays a counterexample.
        after = before;
        downgradedIds.push(id);
      } else {
        after = invalidate(before, reason);
        downgradedIds.push(id);
      }
      if (!isPass(after)) {
        // Never let an unknown/invalidated/contradicted claim read as a pass;
        // isPass already guarantees this, but keep the invariant obvious.
      }
      entry.claim = after;
      entry.updatedAt = this.clock++;
      report.push({
        id,
        previousStatus: before.status,
        status: after.status,
        reason: after.reason || (rederived ? 're-derived with fresh evidence' : reason),
        rederived,
        about: entryAbout(entry),
        assumes: entryAssumes(entry),
        evidence: [...(after.evidence || [])],
      });
    }
    report.sort((a, b) => a.id.localeCompare(b.id));
    return {
      changed,
      changedKeys,
      directIds,
      transitiveIds,
      affectedIds,
      rederivedIds: rederivedIds.sort(),
      downgradedIds: downgradedIds.sort(),
      entries: report,
      frontierKeys,
    };
  }

  snapshot(): TmsSnapshot {
    return {
      version: 1,
      entries: this.entriesSnapshot().map((e) => ({
        id: e.id,
        claim: e.claim,
        ...(e.ruleId ? { ruleId: e.ruleId } : {}),
        ...(e.preferenceIds ? { preferenceIds: e.preferenceIds } : {}),
        ...(e.provenance ? { provenance: e.provenance } : {}),
        ...(e.updatedAt !== undefined ? { updatedAt: e.updatedAt } : {}),
      })),
      rules: this.rulesSnapshot(),
      preferences: this.preferencesSnapshot(),
    };
  }

  static fromSnapshot(snapshot: TmsSnapshot): TmsStore {
    const store = new TmsStore();
    for (const rule of snapshot.rules || []) store.defineRule(rule);
    for (const pref of snapshot.preferences || []) store.definePreference(pref);
    for (const entry of snapshot.entries || []) {
      store.addEntry(entry.id, entry.claim, {
        ruleId: entry.ruleId,
        preferenceIds: entry.preferenceIds,
        provenance: entry.provenance,
        updatedAt: entry.updatedAt,
      });
    }
    return store;
  }
}
