// Proof-carrying patch certificates.
//
// Drawing on proof-carrying code and the proof-carrying neuro-symbolic code
// line of work (Komendantskaya, 2025), an edit plan should not ask a harness to
// take its word for what it is about to write. Every emitted operation can carry
// a small certificate that says exactly what it claims: which file, what kind of
// edit rule (delete / insert / replace / mixed, following the edit-rule
// taxonomy of EditLord and PATCH), the sha256 of the removed and added text, and
// the anchor proof the engine actually holds — the tier, whether it was proved
// unique against the bytes read, how much context it had to grow, and how far it
// drifted from the @@ prior.
//
// A certificate is not a proof that the edit is *desirable*; it is a proof that
// the plan is the plan: change one byte of the old/new text, one path, one
// anchor claim, and the sha256 no longer matches. A harness, a CI job or a
// reviewer can re-derive the hash without trusting the engine's prose.
//
// Like every other mechanism here, this module is deterministic and invents
// nothing: a hunk without an anchor receipt gets `anchor: null`, not a guess.

import { createHash } from 'node:crypto';
import { hunkOld, hunkNew } from './diff-parser.js';
import { isModelFreeEvidence, type EvidenceRef } from './claim.js';
import type { Change, Hunk, Op } from './types.js';

/** What one hunk does, in the edit-rule taxonomy. */
export type EditRule = 'insert' | 'delete' | 'replace' | 'mixed' | 'noop';

/** Explicit anchor decision state; `unique` is derived compatibility data. */
export type AnchorState =
  | {
    kind: 'found';
    tier: string;
    unique: true;
    pad: number;
    drift: number | null;
    anchorSha?: string;
    offset?: number;
    length?: number;
  }
  | { kind: 'no-match'; tier: string; reason: string }
  | { kind: 'ambiguous'; tier: string; candidates: number; reason: string }
  | { kind: 'unknown'; tier: string; reason: string };

/** What the engine can prove about where a hunk anchors. */
export interface AnchorProof {
  /** Canonical discriminated state; use this instead of boolean flags. */
  state: AnchorState;
  tier: string;
  /** Compatibility projection: true only in the `found` state. */
  unique: boolean;
  /** Context lines grown on each side to reach uniqueness. */
  pad: number;
  /** Distance from the @@ header line, when the header supplied a prior. */
  drift: number | null;
  /** Exact alignment posterior probability (`num/den`), when measured. */
  probability?: string;
  /** Resolved byte offset and length for an exact unique anchor. */
  offset?: number;
  length?: number;
}

/** The certificate for one hunk of an update operation. */
export interface HunkCertificate {
  index: number;
  rule: EditRule;
  oldLines: number;
  newLines: number;
  /** sha256 of the oldString the harness will receive (empty string when none). */
  oldSha: string;
  /** sha256 of the newString the harness will receive. */
  newSha: string;
  anchor: AnchorProof | null;
  /** Provenance of proof evidence attached to this hunk (must be model-free). */
  evidence?: EvidenceRef[];
  /** True when the hunk is marked replaceAll; pinned so a plan cannot be
   * replayed as a single-occurrence edit. */
  replaceAll?: boolean;
  /** True when the hunk is an end-of-file append. */
  atEof?: boolean;
  /** Token-level drift explanation, when anchored against a stale/repaired region. */
  drift?: { ratio: number; summary: string };
  /** Scored pathless probe evidence, when auto-bound by a proven margin. */
  probe?: { score: number; tier: string; margin: number };
  /** Symbol scope evidence, when occurrence resolution was scoped by a provider. */
  scope?: { symbol: string; kind: string; startLine: number; endLine: number };
}

/** The certificate for one planned operation. */
export interface PatchCertificate {
  /** Position of the operation in the emitted plan. */
  index: number;
  /** Target path; for a move this is `from -> to`. */
  path: string | null;
  kind: string;
  rules: EditRule[];
  /** sha256 of the file content for an add/write, otherwise null. */
  contentSha: string | null;
  hunks: HunkCertificate[];
  /** Provenance of proof evidence attached to this operation (must be model-free). */
  evidence?: EvidenceRef[];
  /** sha256 of the canonical body below; recomputed by verifyCertificate. */
  sha256: string;
}

/** The result of checking one serialized certificate. */
export interface CertificateCheck {
  ok: boolean;
  index?: number;
  reason?: string;
}

/** The result of checking a whole certificate list. */
export interface CertificateReport {
  ok: boolean;
  count: number;
  faults: CertificateCheck[];
  /** sha256 over all certificate hashes, or null when any certificate is broken. */
  digest: string | null;
}

const sha256 = (text: unknown): string => createHash('sha256').update(String(text ?? '')).digest('hex');
const lineCount = (text: string): number => {
  if (!text) return 0;
  let n = 1;
  for (let i = 0; i < text.length; i += 1) if (text.charCodeAt(i) === 10) n += 1;
  return n;
};

/**
 * Which edit rule does this hunk express?
 *
 *   insert  — adds lines, removes none
 *   delete  — removes lines, adds none
 *   replace — one contiguous edit block that both removes and adds
 *   mixed   — more than one edit block (e.g. a delete separated from an insert
 *             by context lines)
 *   noop    — neither adds nor removes anything
 */
export function classifyEditRule(changes: readonly Change[] | null | undefined): EditRule {
  let hasAdd = false;
  let hasDel = false;
  let blocks = 0;
  let inBlock = false;
  for (const c of changes || []) {
    if (c.type === 'ctx') { inBlock = false; continue; }
    if (c.type === 'add') hasAdd = true;
    else if (c.type === 'del') hasDel = true;
    else continue;
    if (!inBlock) { blocks += 1; inBlock = true; }
  }
  if (!hasAdd && !hasDel) return 'noop';
  if (hasAdd && !hasDel) return 'insert';
  if (hasDel && !hasAdd) return 'delete';
  return blocks > 1 ? 'mixed' : 'replace';
}

function hunkCertificate(hunk: Hunk, index: number): HunkCertificate {
  const old = hunkOld(hunk);
  const nw = hunkNew(hunk);
  const receipt = hunk.receipt;
  return {
    index,
    rule: classifyEditRule(hunk.changes),
    oldLines: lineCount(old),
    newLines: lineCount(nw),
    oldSha: sha256(old),
    newSha: sha256(nw),
    anchor: receipt
      ? (() => {
        const tier = String(receipt.tier ?? 'unknown');
        const unique = receipt.unique === true;
        const pad = Number(receipt.pad) || 0;
        const drift = receipt.drift == null ? null : Number(receipt.drift);
        const offset = Number.isFinite(receipt.offset) ? Number(receipt.offset) : undefined;
        const length = Number.isFinite(receipt.length) ? Number(receipt.length) : undefined;
        const anchorState: AnchorState = unique
          ? {
            kind: 'found', tier, unique: true, pad, drift,
            ...(typeof receipt.anchorSha === 'string' && receipt.anchorSha ? { anchorSha: receipt.anchorSha } : {}),
            ...(offset !== undefined ? { offset } : {}),
            ...(length !== undefined ? { length } : {}),
          }
          : tier === 'stale'
            ? { kind: 'no-match', tier, reason: 'anchor not found' }
            : tier === 'truncated'
              ? { kind: 'unknown', tier, reason: 'read result truncated' }
              : receipt.candidates !== undefined && Number.isFinite(Number(receipt.candidates))
                ? {
                  kind: 'ambiguous', tier,
                  candidates: Math.max(1, Number(receipt.candidates)),
                  reason: 'anchor matched multiple regions',
                }
                : { kind: 'unknown', tier, reason: 'anchor resolution state was not recorded' };
        return {
          state: anchorState,
          tier,
          unique,
          pad,
          drift,
          ...(typeof receipt.probability === 'string' && receipt.probability ? { probability: receipt.probability } : {}),
          ...(offset !== undefined ? { offset } : {}),
          ...(length !== undefined ? { length } : {}),
        };
      })()
      : null,
    ...(Array.isArray(receipt?.evidence)
      ? { evidence: receipt!.evidence.filter((e) => isModelFreeEvidence(e)).map((e) => ({
        kind: e.kind,
        ...(e.id !== undefined ? { id: String(e.id) } : {}),
        ...(e.digest !== undefined ? { digest: String(e.digest) } : {}),
        ...(e.note !== undefined ? { note: String(e.note) } : {}),
        ...(e.modelFree !== undefined ? { modelFree: e.modelFree } : {}),
      })) }
      : {}),
    ...(hunk.replaceAll === true ? { replaceAll: true } : {}),
    ...(hunk.atEof === true ? { atEof: true } : {}),
    ...(receipt?.driftReport ? { drift: { ratio: receipt.driftReport.ratio, summary: receipt.driftReport.summary } } : {}),
    ...(receipt?.probeScore ? { probe: { ...receipt.probeScore } } : {}),
    ...(receipt?.symbolScope ? { scope: { ...receipt.symbolScope } } : {}),
  };
}

/**
 * The canonical serialization the hash is taken over.
 *
 * Built field by field rather than with JSON.stringify(cert) so a certificate
 * that was serialized out and parsed back verifies identically regardless of
 * object key order, and so the anchor tuple is fixed and compact.
 */
function canonicalBody(cert: Omit<PatchCertificate, 'sha256'> | PatchCertificate): string {
  return JSON.stringify({
    index: cert.index,
    path: cert.path,
    kind: cert.kind,
    rules: cert.rules,
    contentSha: cert.contentSha,
    ...(Array.isArray(cert.evidence) ? {
      evidence: cert.evidence.map((e) => [
        e.kind, e.id ?? null, e.digest ?? null, e.note ?? null,
        e.modelFree === undefined ? null : e.modelFree, e.modelSha ?? null,
      ]),
    } : {}),
    hunks: (cert.hunks || []).map((h) => ({
      index: h.index,
      rule: h.rule,
      oldLines: h.oldLines,
      newLines: h.newLines,
      oldSha: h.oldSha,
      newSha: h.newSha,
      anchor: h.anchor ? (() => {
        const a = h.anchor;
        const s = a.state;
        const tuple: Array<unknown> = [s.kind, s.tier];
        if (s.kind === 'found') {
          tuple.push(true, s.pad, s.drift, s.anchorSha ?? null, s.offset ?? null, s.length ?? null);
        } else if (s.kind === 'ambiguous') {
          tuple.push(null, null, null, null, null, null, s.candidates, s.reason);
        } else {
          tuple.push(null, null, null, null, null, null, s.reason);
        }
        // Projections are compatibility data but still part of the certified
        // body: changing tier/unique/pad/drift/offset/length must break the hash.
        tuple.push(
          a.tier,
          a.unique === true,
          a.pad,
          a.drift,
          a.offset ?? null,
          a.length ?? null,
          a.probability ?? null,
        );
        return tuple;
      })() : null,
      ...(Array.isArray(h.evidence) ? {
        evidence: h.evidence.map((e) => [
          e.kind, e.id ?? null, e.digest ?? null, e.note ?? null,
          e.modelFree === undefined ? null : e.modelFree, e.modelSha ?? null,
        ]),
      } : {}),
      ...(h.replaceAll === true ? { ra: true } : {}),
      ...(h.atEof === true ? { eof: true } : {}),
      ...(h.drift ? { drift: [h.drift.ratio, h.drift.summary] } : {}),
      ...(h.probe ? { probe: [h.probe.score, h.probe.tier, h.probe.margin] } : {}),
      ...(h.scope ? { scope: [h.scope.symbol, h.scope.kind, h.scope.startLine, h.scope.endLine] } : {}),
    })),
  });
}

/** sha256 over a certificate's canonical body. */
export function certificateHash(cert: Omit<PatchCertificate, 'sha256'> | PatchCertificate): string {
  return sha256(canonicalBody(cert));
}

/** Build the certificates for the operations about to be emitted. */
export function buildCertificates(ops: readonly Op[] | null | undefined): PatchCertificate[] {
  return (ops || []).map((op, index) => {
    const path = op.kind === 'move' ? `${op.from} -> ${op.to}` : (op.path ?? null);
    const hunks: HunkCertificate[] = op.kind === 'update'
      ? (op.hunks || []).map((h, hi) => hunkCertificate(h, hi))
      : [];
    const rules: EditRule[] = op.kind === 'update'
      ? [...new Set(hunks.map((h) => h.rule))]
      : op.kind === 'add' || op.kind === 'write'
        ? ['insert']
        : op.kind === 'delete' ? ['delete'] : [];
    const contentSha = op.kind === 'add' || op.kind === 'write'
      ? sha256(op.content ?? '')
      : null;
    const body = { index, path, kind: op.kind, rules, contentSha, hunks };
    return { ...body, sha256: certificateHash(body) };
  });
}

/** Check one certificate: its hash must match its own body. */
/** The operation kinds a certificate may describe. */
const KNOWN_KINDS = new Set(['update', 'add', 'write', 'delete', 'move']);

export function verifyCertificate(cert: unknown): CertificateCheck {
  if (!cert || typeof cert !== 'object') return { ok: false, reason: 'not a certificate object' };
  const c = cert as PatchCertificate;
  const index = typeof c.index === 'number' ? c.index : undefined;
  if (typeof c.sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(c.sha256)) {
    return { ok: false, index, reason: 'missing or malformed sha256' };
  }
  if (index == null || typeof c.path !== 'string' && c.path !== null
    || typeof c.kind !== 'string' || !Array.isArray(c.rules) || !Array.isArray(c.hunks)) {
    return { ok: false, index, reason: 'malformed certificate body' };
  }
  // A certificate pins a plan. An unknown kind (a typo, or an operation this
  // build cannot emit) has no rules and would otherwise verify against an empty
  // list, i.e. "prove" an operation nobody understands.
  if (!KNOWN_KINDS.has(c.kind)) {
    return { ok: false, index, reason: `unknown operation kind "${c.kind}"` };
  }
  let expected: string;
  try {
    expected = certificateHash(c);
  } catch {
    return { ok: false, index, reason: 'malformed certificate body' };
  }
  if (expected !== c.sha256) {
    return { ok: false, index, reason: 'sha256 does not match the certificate body' };
  }
  if (c.evidence !== undefined) {
    if (!Array.isArray(c.evidence)) {
      return { ok: false, index, reason: 'certificate evidence must be an array' };
    }
    const bad = c.evidence.find((e) => !e || typeof e !== 'object' || typeof e.kind !== 'string' || !isModelFreeEvidence(e));
    if (bad) {
      return { ok: false, index, reason: `certificate contains model-dependent evidence (${String((bad as any)?.kind || 'unknown')}); a proof chain must be model-free` };
    }
  }
  for (const h of c.hunks) {
    if (h && typeof h === 'object' && h.anchor) {
      const a = h.anchor as AnchorProof;
      if (!a.state || typeof a.state !== 'object') {
        return { ok: false, index, reason: 'anchor proof is missing its canonical state' };
      }
      const kind = (a.state as AnchorState).kind;
      if (kind !== 'found' && kind !== 'no-match' && kind !== 'ambiguous' && kind !== 'unknown') {
        return { ok: false, index, reason: 'anchor proof has an unknown state kind' };
      }
      if (a.state.kind === 'found' && a.unique !== true) {
        return { ok: false, index, reason: 'found anchor state must agree with unique=true' };
      }
      if (a.state.kind !== 'found' && a.unique === true) {
        return { ok: false, index, reason: 'non-found anchor state cannot claim unique=true' };
      }
      if (a.state.tier !== a.tier) {
        return { ok: false, index, reason: 'anchor state tier disagrees with legacy tier' };
      }
      if (a.state.kind === 'found') {
        if (a.pad !== a.state.pad || a.drift !== a.state.drift
          || (a.offset ?? undefined) !== (a.state.offset ?? undefined)
          || (a.length ?? undefined) !== (a.state.length ?? undefined)) {
          return { ok: false, index, reason: 'anchor projections disagree with the canonical found state' };
        }
      } else if (a.state.kind === 'ambiguous' && !(a.state.candidates >= 1)) {
        return { ok: false, index, reason: 'ambiguous anchor state must report at least one candidate' };
      }
    }
  }
  for (const h of c.hunks) {
    if (!h || typeof h.oldSha !== 'string' || typeof h.newSha !== 'string') {
      return { ok: false, index, reason: 'hunk certificate is missing its text hashes' };
    }
    if (h.evidence !== undefined) {
      if (!Array.isArray(h.evidence)) {
        return { ok: false, index, reason: 'hunk certificate evidence must be an array' };
      }
      const bad = h.evidence.find((e) => !e || typeof e !== 'object' || typeof e.kind !== 'string' || !isModelFreeEvidence(e));
      if (bad) {
        return { ok: false, index, reason: `certificate contains model-dependent evidence (${String((bad as any)?.kind || 'unknown')}); a proof chain must be model-free` };
      }
    }
  }
  // Semantic invariants: do not trust the builder's own body shape even when
  // the hash covers it. A certificate whose rules contradict its hunks is not
  // a certificate for any operation this engine knows how to emit.
  if (c.kind === 'update') {
    const derived = [...new Set(c.hunks.map((h) => h.rule))].sort();
    const declared = [...new Set(c.rules)].sort();
    if (JSON.stringify(derived) !== JSON.stringify(declared)) {
      return { ok: false, index, reason: 'rules do not match hunk rules' };
    }
    if (c.rules.length === 0 && c.hunks.length === 0) {
      return { ok: false, index, reason: 'update certificate has no hunks' };
    }
  } else if (c.kind === 'add' || c.kind === 'write') {
    if (c.rules.length !== 1 || c.rules[0] !== 'insert' || c.contentSha == null) {
      return { ok: false, index, reason: `${c.kind} certificate must carry one insert rule and content hash` };
    }
  } else if (c.kind === 'delete') {
    if (c.rules.length !== 1 || c.rules[0] !== 'delete' || c.hunks.length) {
      return { ok: false, index, reason: 'delete certificate must carry one delete rule and no hunks' };
    }
  } else if (c.kind === 'move') {
    if (c.rules.length || c.hunks.length) {
      return { ok: false, index, reason: 'move certificate must carry no rules or hunks' };
    }
  }
  return { ok: true, index };
}

/** sha256 over the ordered certificate hashes: one value that pins a whole plan. */
export function certificateDigest(certs: readonly PatchCertificate[] | null | undefined): string {
  return sha256((certs || []).map((c) => String(c?.sha256 ?? '')).join('\n'));
}

/** Check a certificate list; any broken certificate fails the whole report. */
export function verifyCertificates(certs: unknown): CertificateReport {
  if (!Array.isArray(certs)) {
    return { ok: false, count: 0, faults: [{ ok: false, reason: 'certificates must be an array' }], digest: null };
  }
  const faults = certs.map((c) => verifyCertificate(c)).filter((r) => !r.ok);
  return {
    ok: faults.length === 0,
    count: certs.length,
    faults,
    digest: faults.length ? null : certificateDigest(certs as PatchCertificate[]),
  };
}
