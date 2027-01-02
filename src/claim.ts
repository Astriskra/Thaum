// The evidence/claim core: a seven-state lattice shared by plan pre/postconditions,
// refactoring preconditions, conflict results and execution receipts.
//
// The engine may only treat a claim as usable when it is established
// (`proven`, `observed` or `derived`). `estimated`, `unknown`, `invalidated`
// and `contradicted` must never be reported as a pass, and a derived claim carries
// the assumptions it rests on so an artifact change can invalidate it instead
// of silently keeping a stale conclusion.
//
// Every transition here is pure: it returns a new claim and never mutates its
// input, so a claim can be serialized, compared and re-checked independently.

export type ClaimStatus =
  | 'proven'
  | 'observed'
  | 'derived'
  | 'estimated'
  | 'unknown'
  | 'invalidated'
  | 'contradicted';

/** A pointer to the evidence a claim rests on. */
export interface EvidenceRef {
  /** What kind of evidence: content-hash, anchor, check, certificate, … */
  kind: string;
  /** Identifier within that kind (path, check name, certificate digest, …). */
  id?: string;
  /** sha256 or other digest of the evidence bytes, when available. */
  digest?: string;
  /** Short human-readable note; never trusted for decisions. */
  note?: string;
  /**
   * False when this evidence source depends on a model/ranker. Such evidence
   * may order or annotate, but must never appear in a proven witness chain.
   */
  modelFree?: boolean;
  /** Content address of the model artifact; only valid with modelFree:false. */
  modelSha?: string;
}

const MODEL_EVIDENCE_KINDS: ReadonlySet<string> = new Set(['ranker', 'model', 'neural']);

/** True only for evidence that does not depend on a model or learned ranker. */
export function isModelFreeEvidence(evidence: EvidenceRef | null | undefined): boolean {
  if (!evidence || typeof evidence !== 'object') return false;
  if (evidence.modelFree === false) return false;
  if (evidence.modelSha !== undefined) return false;
  if (MODEL_EVIDENCE_KINDS.has(String(evidence.kind || '').toLowerCase())) return false;
  return true;
}

/** True when a non-empty evidence list is model-free end to end. */
export function isModelFreeWitness(evidence: readonly EvidenceRef[] | null | undefined): boolean {
  return Array.isArray(evidence) && evidence.length > 0 && evidence.every(isModelFreeEvidence);
}

/** Human-readable list of evidence entries that make a witness model-dependent. */
export function modelDependentEvidence(evidence: readonly EvidenceRef[] | null | undefined): EvidenceRef[] {
  return (evidence || []).filter((e) => !isModelFreeEvidence(e));
}

export interface ClaimOptions {
  /** Conditions this claim rests on (paths, artifact ids, digests). */
  assumes?: string[];
  /** Subjects the claim is about; invalidation is scoped by these keys. */
  about?: string[];
}

export interface Claim<T = unknown> {
  status: ClaimStatus;
  value?: T;
  evidence: EvidenceRef[];
  assumes: string[];
  about: string[];
  reason?: string;
}

const STATUSES: ReadonlySet<string> = new Set([
  'proven', 'observed', 'derived', 'estimated', 'unknown', 'invalidated', 'contradicted',
]);

const uniq = (list: readonly string[] | undefined): string[] => {
  // A Set keeps this linear: `about`/`assumes` grow with plan size, and the
  // previous `out.includes` made every plan quadratic in its own claim count.
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of list || []) {
    const s = String(item);
    if (!s || seen.has(s)) continue;
    seen.add(s);
    out.push(s);
  }
  return out;
};

function validEvidence(evidence: readonly EvidenceRef[] | null | undefined): EvidenceRef[] {
  return (evidence || [])
    .filter((e): e is EvidenceRef => !!e && typeof e === 'object' && typeof e.kind === 'string' && e.kind.length > 0)
    .map((e) => ({
      kind: e.kind,
      ...(e.id !== undefined ? { id: String(e.id) } : {}),
      ...(e.digest !== undefined ? { digest: String(e.digest) } : {}),
      ...(e.note !== undefined ? { note: String(e.note) } : {}),
      ...(e.modelFree !== undefined ? { modelFree: e.modelFree } : {}),
      ...(e.modelSha !== undefined ? { modelSha: String(e.modelSha) } : {}),
    }));
}

function base<T>(status: ClaimStatus, opts: ClaimOptions = {}): Claim<T> {
  return {
    status,
    evidence: [],
    assumes: uniq(opts.assumes),
    about: uniq(opts.about),
  };
}

function requireEvidence(evidence: readonly EvidenceRef[] | null | undefined): EvidenceRef[] {
  const clean = validEvidence(evidence);
  if (!clean.length) {
    throw new TypeError('a proven/observed/derived claim requires at least one EvidenceRef');
  }
  return clean;
}

function modelFreeFailure<T>(evidence: readonly EvidenceRef[], opts: ClaimOptions): Claim<T> | null {
  const bad = modelDependentEvidence(evidence);
  if (!bad.length) return null;
  const names = bad.map((e) => `${e.kind}${e.modelSha ? `@${e.modelSha}` : ''}`).join(', ');
  return unknown<T>(`promotion refused: model-dependent evidence cannot prove or establish a claim (${names})`, opts);
}

function requireModelShaPin<T>(evidence: readonly EvidenceRef[], opts: ClaimOptions): Claim<T> | null {
  const bad = evidence.filter((e) =>
    (e.modelFree === false || MODEL_EVIDENCE_KINDS.has(String(e.kind || '').toLowerCase()) || e.modelSha !== undefined)
    && !(typeof e.modelSha === 'string' && e.modelSha.trim().length > 0));
  if (!bad.length) return null;
  return unknown<T>('model-dependent evidence requires a valid modelSha artifact pin', opts);
}

/** Evidence list guaranteed to contain at least one witness. */
export type NonEmptyEvidence = readonly [EvidenceRef, ...EvidenceRef[]];

/** Narrow a computed evidence array after an explicit non-empty check. */
export function nonEmptyEvidence(evidence: readonly EvidenceRef[], context = 'claim'): NonEmptyEvidence {
  if (!Array.isArray(evidence) || evidence.length === 0) {
    throw new TypeError(`${context} requires at least one EvidenceRef`);
  }
  return evidence as unknown as NonEmptyEvidence;
}

/** A property established by an independent check (hash match, parser, verifier). */
export function proven<T>(value: T, evidence: NonEmptyEvidence, opts: ClaimOptions = {}): Claim<T> {
  const clean = requireEvidence(evidence);
  const refused = modelFreeFailure<T>(clean, opts);
  if (refused) return refused;
  return { ...base<T>('proven', opts), value, evidence: clean };
}

/** A direct observation (file bytes, tool result, git status). */
export function observed<T>(value: T, evidence: NonEmptyEvidence, opts: ClaimOptions = {}): Claim<T> {
  const clean = requireEvidence(evidence);
  const refused = modelFreeFailure<T>(clean, opts);
  if (refused) return refused;
  return { ...base<T>('observed', opts), value, evidence: clean };
}

/**
 * A conclusion derived from other facts. With no evidence to derive from it is
 * unknown by construction — a derived claim without premises would be a guess.
 */
export function derived<T>(value: T, evidence: readonly EvidenceRef[], opts: ClaimOptions = {}): Claim<T> {
  const clean = validEvidence(evidence);
  if (!clean.length) return unknown<T>('no evidence to derive from', opts) as Claim<T> & { value?: T };
  const refused = modelFreeFailure<T>(clean, opts);
  if (refused) return refused as Claim<T> & { value?: T };
  return { ...base<T>('derived', opts), value, evidence: clean };
}

/**
 * An estimate derived from recorded counts/probability evidence. It carries
 * provenance like any claim, but it is deliberately NOT established: `isKnown`
 * and `isPass` return false so an estimate can never satisfy a proof gate.
 */
export function estimated<T>(value: T, evidence: readonly EvidenceRef[], opts: ClaimOptions = {}): Claim<T> {
  const clean = validEvidence(evidence);
  if (!clean.length) return unknown<T>('an estimate requires evidence/provenance', opts) as Claim<T> & { value?: T };
  const missingPin = requireModelShaPin<T>(clean, opts);
  if (missingPin) return missingPin as Claim<T> & { value?: T };
  return { ...base<T>('estimated', opts), value, evidence: clean };
}

/** Evidence is insufficient. Never a pass. */
export function unknown<T = unknown>(reason: string, opts: ClaimOptions = {}): Claim<T> {
  return { ...base<T>('unknown', opts), reason: String(reason || 'no evidence') };
}

/** A counterexample exists. Never a pass. */
export function contradicted<T = unknown>(
  value: T | undefined,
  reason: string,
  counterexample?: EvidenceRef,
  opts: ClaimOptions = {},
): Claim<T> {
  const evidence = counterexample ? validEvidence([counterexample]) : [];
  return {
    ...base<T>('contradicted', opts),
    ...(value !== undefined ? { value } : {}),
    evidence,
    reason: String(reason || 'contradicted'),
  };
}

/** A claim whose evidence no longer applies. Never a pass. */
export function invalidated<T = unknown>(
  previous: Claim<T>,
  reason = 'evidence is no longer valid',
  opts: ClaimOptions = {},
): Claim<T> {
  return {
    ...base<T>('invalidated', {
      assumes: [...(previous.assumes || []), ...(opts.assumes || [])],
      about: [...(previous.about || []), ...(opts.about || [])],
    }),
    ...(previous.value !== undefined ? { value: previous.value } : {}),
    evidence: validEvidence(previous.evidence),
    reason: String(reason || 'evidence is no longer valid'),
  };
}

/**
 * Apply an independent check result to a claim.
 *
 * The check is the only thing that can promote a claim to `proven`: a passing
 * check proves the property, a failing check contradicts it. What was known or
 * unknown before is not used to override the check.
 */
export function verify<T>(
  claim: Claim<T>,
  outcome: { ok: boolean; value?: T; evidence?: readonly EvidenceRef[]; reason?: string },
): Claim<T> {
  const extra = validEvidence(outcome.evidence);
  const evidence = [...validEvidence(claim.evidence), ...extra];
  const value = outcome.value !== undefined ? outcome.value : claim.value;
  // A contradicted claim is terminal: even a later passing check cannot
  // launder it into proven or silently replace the counterexample.
  if (outcome.ok && claim.status === 'contradicted') {
    return {
      ...claim,
      evidence: [...validEvidence(claim.evidence), ...extra],
      reason: `promotion refused: a contradicted claim is terminal without an explicit supersede (${claim.reason || 'counterexample exists'})`,
    };
  }
  // The same rule the constructors enforce has to hold for the one transition
  // that mints `proven`: a check that passed without naming any evidence is not
  // evidence. Fail closed rather than manufacture the state `proven()` forbids.
  if (outcome.ok && !evidence.length) {
    return unknown<T>('check passed but named no evidence', {
      assumes: claim.assumes,
      about: claim.about,
    }) as Claim<T>;
  }
  if (outcome.ok) {
    const bad = modelDependentEvidence(evidence);
    if (bad.length) {
      return unknown<T>(`promotion refused: model-dependent evidence cannot appear in a proven witness chain (${bad.map((e) => `${e.kind}${e.modelSha ? `@${e.modelSha}` : ''}`).join(', ')})`, {
        assumes: claim.assumes,
        about: claim.about,
      }) as Claim<T>;
    }
    return {
      ...base<T>('proven', { assumes: claim.assumes, about: claim.about }),
      ...(value !== undefined ? { value } : {}),
      evidence,
    };
  }
  return {
    ...base<T>('contradicted', { assumes: claim.assumes, about: claim.about }),
    ...(value !== undefined ? { value } : {}),
    evidence,
    reason: String(outcome.reason || 'check failed'),
  };
}

/**
 * Invalidate a claim, optionally scoped to one changed key.
 *
 * When `key` is supplied the transition only fires if the claim is about that
 * key or assumes it; an unrelated claim is returned unchanged. Unknown stays
 * unknown, contradicted stays contradicted (a counterexample is not erased by a
 * later artifact change), and invalidated keeps its reason updated.
 */
export function invalidate<T>(claim: Claim<T>, reason: string, key?: string): Claim<T> {
  if (key !== undefined) {
    const k = String(key);
    if (!claim.about.includes(k) && !claim.assumes.includes(k)) return claim;
  }
  if (claim.status === 'unknown' || claim.status === 'contradicted') return claim;
  if (claim.status === 'invalidated') {
    return { ...claim, reason: String(reason || 'evidence is no longer valid') };
  }
  return invalidated(claim, reason);
}

/** Record a counterexample for a claim, whatever its previous state. */
export function contradict<T>(
  claim: Claim<T>,
  reason: string,
  counterexample?: EvidenceRef,
): Claim<T> {
  return contradicted(claim.value, reason, counterexample, { assumes: claim.assumes, about: claim.about });
}

/** True only for states that count as usable proof/knowledge. Estimates do not. */
export function isKnown(claim: Claim<unknown> | null | undefined): boolean {
  return !!claim && (claim.status === 'proven' || claim.status === 'observed' || claim.status === 'derived');
}

/** True for an explicitly estimated claim; never a proof or pass. */
export function isEstimated(claim: Claim<unknown> | null | undefined): boolean {
  return !!claim && claim.status === 'estimated';
}

/** True only when an independent check established the claim. */
export function isProven(claim: Claim<unknown> | null | undefined): boolean {
  return !!claim && claim.status === 'proven';
}

/**
 * Established: the status is one of proven/observed/derived.
 *
 * This is the question "do we know anything here", which is what `isPass` used
 * to answer. It is not a pass: a claim can be established *and false* — a
 * verified property that the check refuted (`allOf` of a false conjunct, a
 * `verify` that proved the negation) — so callers that gate on a boolean must
 * use `isPass` instead.
 */
export function isEstablished(claim: Claim<unknown> | null | undefined): boolean {
  return isKnown(claim);
}

/**
 * The pass rule: unknown, invalidated and contradicted can never pass, and
 * neither can an established claim whose value is `false`.
 *
 * `value !== false` rather than `value === true` on purpose: claims carry
 * non-boolean payloads (`Claim<string[]>`, a digest, a snapshot) and "pass"
 * for those means "established and not refuted". A proven `false` is refuted
 * whatever the payload type, and must never read as a pass.
 */
export function isPass(claim: Claim<unknown> | null | undefined): boolean {
  if (!isKnown(claim)) return false;
  return (claim as Claim<boolean>).value !== false;
}

/** True whenever a claim must be reported as not established. */
export function mustNotPass(claim: Claim<unknown> | null | undefined): boolean {
  return !isPass(claim);
}

/** Is this object a structurally valid claim? */
export function isClaim(value: unknown): value is Claim<unknown> {
  if (!value || typeof value !== 'object') return false;
  const c = value as Record<string, unknown>;
  return typeof c.status === 'string' && STATUSES.has(c.status)
    && Array.isArray(c.evidence) && Array.isArray(c.assumes) && Array.isArray(c.about);
}

function mergeEvidence(lists: ReadonlyArray<readonly EvidenceRef[]>): EvidenceRef[] {
  const out: EvidenceRef[] = [];
  const seen = new Set<string>();
  for (const list of lists) {
    for (const e of validEvidence(list)) {
      const key = `${e.kind}\u0000${e.id ?? ''}\u0000${e.digest ?? ''}\u0000${e.note ?? ''}\u0000${String(e.modelFree)}\u0000${e.modelSha ?? ''}`;
      if (seen.has(key)) continue;
      seen.add(key);
      out.push(e);
    }
  }
  return out;
}

/**
 * Conjunction: every input must be established for the result to be established.
 * Precedence of failures: contradicted > invalidated > unknown > derived/observed/proven.
 */
export function conjoin<T = unknown>(claims: readonly Claim<T>[] | null | undefined): Claim<T[]> {
  const list = [...(claims || [])];
  const opts: ClaimOptions = {
    assumes: uniq(list.flatMap((c) => c.assumes || [])),
    about: uniq(list.flatMap((c) => c.about || [])),
  };
  const evidence = mergeEvidence(list.map((c) => c.evidence || []));
  if (!list.length) return unknown<T[]>('no claims to conjoin', opts);
  const bad = list.find((c) => c.status === 'contradicted')
    || list.find((c) => c.status === 'invalidated')
    || list.find((c) => c.status === 'unknown');
  if (bad) {
    const status: ClaimStatus = bad.status === 'contradicted'
      ? 'contradicted'
      : bad.status === 'invalidated' ? 'invalidated' : 'unknown';
    return {
      status,
      evidence,
      assumes: opts.assumes || [],
      about: opts.about || [],
      reason: bad.reason || (status === 'unknown' ? 'at least one claim is unknown' : 'a claim is not established'),
    };
  }
  const values = list.map((c) => c.value as T);
  if (list.some((c) => c.status === 'estimated')) {
    return {
      ...base<T[]>('estimated', opts),
      value: values,
      evidence,
      reason: 'at least one conjunct is estimated; an estimate is not a proof',
    };
  }
  const status: ClaimStatus = list.some((c) => c.status === 'derived')
    ? 'derived'
    : list.some((c) => c.status === 'observed') ? 'observed' : 'proven';
  if (modelDependentEvidence(evidence).length) {
    return unknown<T[]>('promotion refused: model-dependent evidence cannot establish a conjunction', opts) as Claim<T[]>;
  }
  return {
    ...base<T[]>(status, opts),
    value: values,
    evidence,
  };
}

/**
 * Disjunction: one established claim is enough. If none is established, the
 * strongest failure available is reported (contradicted only when every branch
 * is contradicted; otherwise unknown/invalidated), never a pass.
 */
export function disjoin<T = unknown>(claims: readonly Claim<T>[] | null | undefined): Claim<T> {
  const list = [...(claims || [])];
  const opts: ClaimOptions = {
    assumes: uniq(list.flatMap((c) => c.assumes || [])),
    about: uniq(list.flatMap((c) => c.about || [])),
  };
  const evidence = mergeEvidence(list.map((c) => c.evidence || []));
  // An established branch whose value is `true` (or is not a boolean at all)
  // outranks an established branch that was refuted: taking the first known
  // branch blindly reported `proven(false)` for `disjoin([proven(false),
  // proven(true)])`, which is the wrong way round for a pass/fail gate.
  const good = list.find((c) => isKnown(c) && (c as Claim<boolean>).value !== false)
    || list.find((c) => isKnown(c));
  if (good) {
    if (modelDependentEvidence(evidence).length) {
      return unknown<T>('promotion refused: model-dependent evidence cannot establish a disjunction', opts);
    }
    return {
      status: good.status,
      ...(good.value !== undefined ? { value: good.value } : {}),
      evidence: mergeEvidence([evidence, good.evidence || []]),
      assumes: opts.assumes || [],
      about: opts.about || [],
    };
  }
  if (!list.length) return unknown<T>('no claims to disjoin', opts);
  if (list.every((c) => c.status === 'contradicted')) {
    return {
      status: 'contradicted',
      evidence,
      assumes: opts.assumes || [],
      about: opts.about || [],
      reason: list.map((c) => c.reason).filter(Boolean).join('; ') || 'all alternatives were contradicted',
    };
  }
  if (list.length && list.every((c) => c.status === 'invalidated')) {
    return {
      status: 'invalidated',
      evidence,
      assumes: opts.assumes || [],
      about: opts.about || [],
      reason: 'all alternatives were invalidated',
    };
  }
  if (list.length && list.every((c) => c.status === 'estimated')) {
    return {
      ...base<T>('estimated', opts),
      evidence,
      ...(list[0]?.value !== undefined ? { value: list[0].value } : {}),
      reason: 'all alternatives are estimates; an estimate is not established proof',
    };
  }
  return {
    status: 'unknown',
    evidence,
    assumes: opts.assumes || [],
    about: opts.about || [],
    reason: 'no alternative is established',
  };
}

export const CLAIM_TRANSITIONS: Readonly<Record<ClaimStatus, readonly ClaimStatus[]>> = {
  proven: ['contradicted', 'invalidated'],
  observed: ['contradicted', 'invalidated'],
  derived: ['contradicted', 'invalidated'],
  estimated: ['invalidated'],
  unknown: ['proven', 'observed', 'derived', 'estimated', 'contradicted'],
  invalidated: ['proven', 'observed', 'derived', 'estimated', 'contradicted'],
  contradicted: [],
};

/** Single place that answers whether a status transition is legal in the lattice. */
export function canTransitionClaim(from: ClaimStatus, to: ClaimStatus): boolean {
  return from === to || CLAIM_TRANSITIONS[from].includes(to);
}

/** Fail closed if a caller attempts a transition the declared lattice forbids. */
export function assertLegalClaimTransition(from: ClaimStatus, to: ClaimStatus): void {
  if (!canTransitionClaim(from, to)) {
    throw new Error(`illegal claim transition ${from} -> ${to}`);
  }
}

/** Fail closed when a transitioned claim violates the evidence lattice invariants. */
export function assertClaimInvariants<T>(claim: Claim<T>): Claim<T> {
  if (!isClaim(claim)) throw new TypeError('claim invariants: not a claim object');
  if (isKnown(claim) && !claim.evidence.length) {
    throw new Error(`claim invariants: ${claim.status} claim has no evidence`);
  }
  if (claim.status === 'proven' && !isModelFreeWitness(claim.evidence)) {
    throw new Error('claim invariants: proven claim requires a model-free witness chain');
  }
  if (claim.status === 'estimated' && !claim.evidence.length) {
    throw new Error('claim invariants: estimated claim requires provenance');
  }
  return claim;
}

/** Defensive check that an untrusted value is a claim and not a raw boolean. */
export function assertKnown(claim: unknown, context = 'claim'): Claim<unknown> {
  if (!isClaim(claim)) throw new TypeError(`${context}: not a claim object`);
  if (!isKnown(claim)) {
    throw new Error(`${context}: claim is ${claim.status}${claim.reason ? ` (${claim.reason})` : ''}`);
  }
  return claim;
}

/**
 * Conjunction over boolean claims; value is true only when every branch is true.
 *
 * The status says whether the conjunction is *established*; the value says
 * whether it *holds*. A conjunction of a proven-true and a proven-false branch
 * is therefore `proven` with `value: false`, and `isPass` — not `isKnown` — is
 * the gate that reads it correctly.
 */
export function allOf(claims: readonly Claim<boolean>[] | null | undefined): Claim<boolean> {
  const list = [...(claims || [])];
  const combined = conjoin<boolean>(list);
  const opts: ClaimOptions = { assumes: combined.assumes, about: combined.about };
  if (!isKnown(combined)) {
    return {
      status: combined.status,
      evidence: combined.evidence,
      assumes: opts.assumes || [],
      about: opts.about || [],
      ...(combined.reason ? { reason: combined.reason } : {}),
    };
  }
  return {
    status: combined.status,
    value: list.every((c) => c.value === true),
    evidence: combined.evidence,
    assumes: opts.assumes || [],
    about: opts.about || [],
  };
}

/** Disjunction over boolean claims; value is true when any established branch is true. */
export function anyOf(claims: readonly Claim<boolean>[] | null | undefined): Claim<boolean> {
  const list = [...(claims || [])];
  const combined = disjoin<boolean>(list);
  const opts: ClaimOptions = { assumes: combined.assumes, about: combined.about };
  if (!isKnown(combined)) {
    return {
      status: combined.status,
      evidence: combined.evidence,
      assumes: opts.assumes || [],
      about: opts.about || [],
      ...(combined.reason ? { reason: combined.reason } : {}),
    };
  }
  const good = list.find((c) => isKnown(c) && c.value === true);
  return {
    status: combined.status,
    value: !!good,
    evidence: combined.evidence,
    assumes: opts.assumes || [],
    about: opts.about || [],
  };
}
