// The small Patch Calculus Thaum's plans are checked against.
//
// It defines, over the existing `Op` model:
//   * applicability   — when is an operation applicable to a known file state;
//   * invertibility   — when does an inverse exist, and when is that unprovable;
//   * commutativity   — when can two operations be exchanged (P1 ∘ P2 = P2 ∘ P1);
//   * composition     — when is a sequence well-defined, and can two adjacent
//                       operations be reduced while preserving semantics.
//
// Every answer is a six-state `Claim`. `unknown` is the default whenever the
// calculus cannot prove a property: an unresolved path, a missing file
// snapshot, an insert-only hunk without a line prior, or a composition whose
// side condition is not established. Nothing here guesses.

import { createHash } from 'node:crypto';
import { hunkOld, hunkNew } from './diff-parser.js';
import { locateIn, indexOf } from './file-index.js';
import { simulateUpdate } from './update-oracle.js';
import { reverseHunks } from './reverse.js';
import {
  type Claim, type EvidenceRef,
  proven, observed, unknown, contradicted, allOf, nonEmptyEvidence,
} from './claim.js';
import type { Change, Hunk, Op, UpdateOp } from './types.js';

const sha256 = (text: unknown): string => createHash('sha256').update(String(text ?? '')).digest('hex');

function exactOccurrences(text: string, needle: string): number {
  if (!needle) return 0;
  let count = 0;
  let pos = 0;
  while (pos <= text.length && count <= 1) {
    const at = text.indexOf(needle, pos);
    if (at < 0) break;
    count += 1;
    pos = at + 1;
  }
  return count;
}

function uniqueOccurrenceCount(text: string, index: ReturnType<typeof indexOf>, needle: string): number {
  const exact = exactOccurrences(text, needle);
  if (exact > 1) return exact;
  return Math.max(
    exact,
    locateIn(index, needle, { unify: false, fuzzy: false }).count,
  );
}

/** Known file contents/hashes available to the calculus. */
export type FileSnapshot =
  | Record<string, string | null | undefined>
  | Map<string, string | null | undefined>
  | null
  | undefined;

export interface CalculusState {
  /** String = content, null = known absent, missing/undefined = unknown. */
  files?: FileSnapshot;
  /** sha256 string = expected hash, 'absent' = known absent. */
  hashes?: Record<string, string | undefined> | Map<string, string | undefined> | null;
}

export interface Snapshot {
  known: boolean;
  exists: boolean;
  text?: string;
  digest?: string;
}

/** Read what the calculus state knows about one path. */
function lookup<K, V>(source: Record<string, V> | Map<string, V> | null | undefined, key: string): { hit: boolean; value?: V } {
  if (!source) return { hit: false };
  if (source instanceof Map) return source.has(key) ? { hit: true, value: source.get(key) } : { hit: false };
  return Object.prototype.hasOwnProperty.call(source, key)
    ? { hit: true, value: source[key as keyof typeof source] as V }
    : { hit: false };
}

const digestMemo = new WeakMap<object, Map<string, { text: string; digest: string }>>();

export function snapshotOf(state: CalculusState | undefined, path: string): Snapshot {
  const filesSource = state?.files;
  const files = lookup(filesSource, path);
  if (files.hit) {
    const value = files.value;
    if (value === null) return { known: true, exists: false };
    if (typeof value === 'string') {
      if (filesSource && typeof filesSource === 'object') {
        let memo = digestMemo.get(filesSource);
        if (!memo) { memo = new Map(); digestMemo.set(filesSource, memo); }
        const hit = memo.get(path);
        if (hit && hit.text === value) {
          return { known: true, exists: true, text: value, digest: hit.digest };
        }
      }
      const digest = sha256(value);
      if (filesSource && typeof filesSource === 'object') {
        let memo = digestMemo.get(filesSource);
        if (!memo) { memo = new Map(); digestMemo.set(filesSource, memo); }
        memo.set(path, { text: value, digest });
      }
      return { known: true, exists: true, text: value, digest };
    }
    return { known: false, exists: false };
  }
  const hashes = lookup(state?.hashes, path);
  if (hashes.hit && typeof hashes.value === 'string') {
    if (hashes.value === 'absent') return { known: true, exists: false };
    return { known: true, exists: true, digest: hashes.value };
  }
  return { known: false, exists: false };
}

const pathEvidence = (kind: string, path: string, digest?: string): EvidenceRef => ({
  kind,
  id: path,
  ...(digest ? { digest } : {}),
});

function pathOf(op: Op): string | null {
  if (op.kind === 'move') return op.from || null;
  return op.path || null;
}

/** Concrete touched paths, or an incomplete set when a target is unresolved/scope-based. */
export function touchedPaths(op: Op): { paths: string[]; complete: boolean } {
  if (op.kind === 'update') {
    if (op.unresolved || !op.path) return { paths: [], complete: false };
    const paths = [op.path];
    const to = (op as UpdateOp & { moveTo?: string }).moveTo;
    if (to) paths.push(to);
    return { paths: [...new Set(paths)], complete: true };
  }
  if (op.kind === 'move') {
    const paths = [op.from, op.to].filter((p): p is string => typeof p === 'string' && p.length > 0);
    return { paths: [...new Set(paths)], complete: paths.length === 2 };
  }
  if (op.unresolved) return { paths: [], complete: false };
  const p = typeof op.path === 'string' ? op.path : '';
  return { paths: p ? [p] : [], complete: p.length > 0 };
}

export function validateOpShape(op: Op): string | null {
  if (!op || typeof op !== 'object') return 'not an operation';
  if (op.unresolved) return 'the operation is not resolved to a concrete target';
  if (op.kind === 'update') {
    if (!op.path) return 'the update has no concrete path';
    if (!Array.isArray(op.hunks) || !op.hunks.length) return 'the update has no hunks';
    return null;
  }
  if (op.kind === 'add' || op.kind === 'write') {
    if (typeof op.path !== 'string' || !op.path) return 'the operation has no concrete path';
    if (typeof op.content !== 'string') return 'the operation has no content';
    return null;
  }
  if (op.kind === 'delete') {
    return typeof op.path === 'string' && op.path ? null : 'the delete has no concrete path';
  }
  if (op.kind === 'move') {
    return typeof op.from === 'string' && typeof op.to === 'string' && op.from && op.to
      ? null
      : 'the move has no concrete from/to path';
  }
  return 'unknown operation kind';
}

/**
 * Is this operation applicable to the given state?
 *
 * With a complete file snapshot this proves (or contradicts) the precondition.
 * Without one it returns `unknown` — never a silent pass.
 */
export function applicable(op: Op, state?: CalculusState): Claim<boolean> {
  const problem = validateOpShape(op);
  if (problem) return contradicted(false, problem);
  const path = pathOf(op) as string;

  if (op.kind === 'write') {
    // A whole-file write has no precondition on the previous content.
    return proven(true, [{ kind: 'structural', id: 'write', note: 'write has no content precondition' }], { about: [path] });
  }

  if (op.kind === 'add') {
    const snap = snapshotOf(state, path);
    if (!snap.known) return unknown(`no file state for ${path}`, { about: [path] });
    if (snap.exists) {
      return contradicted(false, `add requires ${path} to be absent, but it exists`, pathEvidence('snapshot', path, snap.digest), { about: [path] });
    }
    return proven(true, [pathEvidence('snapshot-absent', path)], { about: [path] });
  }

  if (op.kind === 'delete') {
    const snap = snapshotOf(state, path);
    if (!snap.known) return unknown(`no file state for ${path}`, { about: [path] });
    if (!snap.exists) {
      return contradicted(false, `delete requires ${path} to exist, but it is absent`, pathEvidence('snapshot', path), { about: [path] });
    }
    return proven(true, [pathEvidence('snapshot', path, snap.digest)], { about: [path] });
  }

  if (op.kind === 'move') {
    const from = snapshotOf(state, op.from);
    const to = snapshotOf(state, op.to);
    if (!from.known || !to.known) return unknown(`no file state for ${op.from} -> ${op.to}`, { about: [op.from, op.to] });
    if (!from.exists) {
      return contradicted(false, `move source ${op.from} does not exist`, pathEvidence('snapshot', op.from), { about: [op.from, op.to] });
    }
    if (to.exists) {
      return contradicted(false, `move destination ${op.to} already exists`, pathEvidence('snapshot', op.to), { about: [op.from, op.to] });
    }
    return proven(true, [pathEvidence('snapshot', op.from, from.digest), pathEvidence('snapshot-absent', op.to)], { about: [op.from, op.to] });
  }

  // update
  const update = op as UpdateOp;
  const target = String(update.path);
  const snap = snapshotOf(state, target);
  if (!snap.known) return unknown(`no file state for ${target}`, { about: [target] });
  if (!snap.exists) {
    return contradicted(false, `update target ${target} does not exist`, pathEvidence('snapshot', target), { about: [target] });
  }
  if (snap.text === undefined) {
    // Only the hash is known, not the bytes: anchors cannot be checked.
    return unknown(`only the hash of ${target} is known, not its content`, { about: [target] });
  }
  // Applicability is a *projection* of the same decision the executor makes, so
  // the plan can no longer print a precondition the engine itself violates: a
  // hunk that re-anchors by growing context is applicable, and one that matches
  // several regions and cannot be grown is not.
  const sim = simulateUpdate(snap.text, update, {});
  const evidence: EvidenceRef[] = [];
  for (const step of sim.steps) {
    if (!step.outcome.ok) break;
    const res = step.resolution;
    const h = step.hunk;
    const old = hunkOld(h);
    switch (res.kind) {
      case 'noop':
        continue;
      case 'context-free':
        return unknown(`an insert-only hunk in ${target} has no anchor text to prove its position`, { about: [target] });
      case 'eof-append':
        evidence.push({ kind: 'append', id: target, digest: sha256(res.append.addLines.join('\n')) });
        continue;
      case 'exact':
      case 'reanchored':
        evidence.push(pathEvidence('anchor', target, sha256(old)));
        continue;
      case 'repaired':
        evidence.push(pathEvidence('anchor-repaired', target, sha256(old)));
        continue;
      case 'already-applied':
        evidence.push({ kind: 'already-applied', id: target, note: `the new text is already present (${res.evidence})` });
        continue;
      case 'ambiguous':
        return contradicted(false, `hunk old text matches ${res.count} regions in ${target}`, pathEvidence('anchor-ambiguous', target), { about: [target] });
      case 'stale':
        return contradicted(false, `hunk old text is not present in ${target}`, pathEvidence('anchor-miss', target), { about: [target] });
      case 'truncated':
      case 'unresolved':
        return unknown(`the hunk in ${target} cannot be resolved (${res.kind})`, { about: [target] });
      default: {
        const never: never = res;
        return unknown(`unhandled resolution ${JSON.stringify(never)}`, { about: [target] });
      }
    }
  }
  if (sim.failure) {
    const kind = sim.failure.resolutionKind;
    if (kind === 'ambiguous') {
      return contradicted(false, `hunk old text matches ${sim.failure.count ?? 0} regions in ${target}`, pathEvidence('anchor-ambiguous', target), { about: [target] });
    }
    if (kind === 'stale') {
      return contradicted(false, `hunk old text is not present in ${target}`, pathEvidence('anchor-miss', target), { about: [target] });
    }
    if (kind === 'truncated' || kind === 'unresolved') {
      return unknown(`the hunk in ${target} cannot be resolved (${kind})`, { about: [target] });
    }
    return contradicted(false, sim.failure.reason || `hunk in ${target} cannot be applied`, pathEvidence('anchor-miss', target), { about: [target] });
  }
  if (!evidence.length) {
    // Every hunk is a no-op; the operation changes nothing.
    return proven(true, [{ kind: 'noop', id: target, note: 'every hunk leaves the text unchanged' }], { about: [target] });
  }
  return proven(true, nonEmptyEvidence(evidence, 'applicable'), { about: [target] });
}

/* ------------------------------- inversion ------------------------------- */

export interface OpInversion {
  index: number;
  claim: Claim<boolean>;
  inverse: Op | null;
  reason?: string;
}

export interface InvertResult {
  /** Established only when every operation has a structurally provable inverse. */
  invertible: Claim<boolean>;
  /** The inverse sequence (reverse application order), or [] when not complete. */
  inverse: Op[];
  steps: OpInversion[];
  warnings: string[];
}

/** The inverse of one operation, with an explicit claim about its existence. */
export function invertOp(op: Op, state?: CalculusState): OpInversion {
  const index = 0;
  if (!op || typeof op !== 'object') {
    const claim = contradicted(false, 'not an operation');
    return { index, claim, inverse: null, reason: claim.reason };
  }
  if (op.kind === 'update') {
    if (!op.path || !Array.isArray(op.hunks) || !op.hunks.length) {
      const claim = contradicted(false, 'the update has no path or hunks to reverse');
      return { index, claim, inverse: null, reason: claim.reason };
    }
    const snap = snapshotOf(state, op.path);
    if (!snap.known || !snap.exists || snap.text === undefined) {
      const claim = unknown<boolean>(`cannot prove an inverse for the update to ${op.path} without its current content`, { about: [op.path] });
      return { index, claim, inverse: null, reason: claim.reason };
    }
    const idx = indexOf(snap.text);
    for (const h of op.hunks) {
      const old = hunkOld(h);
      const next = hunkNew(h);
      if (!old || old === next || h.atEof === true) {
        const claim = unknown<boolean>(`cannot invert an insert-only or no-op hunk in ${op.path}`, { about: [op.path] });
        return { index, claim, inverse: null, reason: claim.reason };
      }
      if (op.replaceAll === true || h.replaceAll === true) {
        const nextCount = uniqueOccurrenceCount(snap.text, idx, next);
        if (nextCount !== 1) {
          const claim = unknown<boolean>(`cannot invert a replace-all in ${op.path}: the new text occurs ${nextCount} times`, { about: [op.path] });
          return { index, claim, inverse: null, reason: claim.reason };
        }
      }
      const oldCount = uniqueOccurrenceCount(snap.text, idx, old);
      if (oldCount !== 1) {
        const claim = unknown<boolean>(`cannot invert the update to ${op.path}: the old text occurs ${oldCount} times`, { about: [op.path] });
        return { index, claim, inverse: null, reason: claim.reason };
      }
    }
    const inverse: Op = { ...op, hunks: reverseHunks(op.hunks) };
    const sim = simulateUpdate(snap.text, op, {});
    if (sim.failure) {
      const claim = unknown<boolean>(`cannot invert update to ${op.path}: the update does not apply (${sim.failure.reason})`, { about: [op.path] });
      return { index, claim, inverse: null, reason: claim.reason };
    }
    const postIdx = indexOf(sim.text);
    for (const h of op.hunks) {
      if (h.replaceAll === true || op.replaceAll === true) continue;
      const next = hunkNew(h);
      const n = uniqueOccurrenceCount(sim.text, postIdx, next);
      if (n !== 1) {
        const claim = unknown<boolean>(`inverse ambiguous: "${next.slice(0, 40)}" occurs ${n} times in the post-image of ${op.path}`, { about: [op.path] });
        return { index, claim, inverse: null, reason: claim.reason };
      }
    }
    const claim = proven(true, [{
      kind: 'structural',
      id: 'reverse-hunks',
      digest: sha256(`${op.path}\u0000${snap.digest ?? ''}`),
      note: `update on ${op.path} has a unique anchored pre-image and unique post-image inverse anchors`,
    }], { about: [op.path] });
    return { index, claim, inverse };
  }
  if (op.kind === 'add') {
    if (!op.path) {
      const claim = contradicted(false, 'the add has no path to delete');
      return { index, claim, inverse: null, reason: claim.reason };
    }
    const claim = proven(true, [{ kind: 'structural', id: 'add-delete', note: `delete of ${op.path}` }], { about: [op.path] });
    return { index, claim, inverse: { kind: 'delete', path: op.path }, };
  }
  if (op.kind === 'delete') {
    if (op.content == null) {
      const claim = unknown<boolean>(`cannot invert the delete of ${op.path}: the removed bytes are not in the operation`, { about: [op.path] });
      return { index, claim, inverse: null, reason: claim.reason };
    }
    const claim = proven(true, [{ kind: 'structural', id: 'delete-add', note: `restore ${op.path}` }], { about: [op.path] });
    return { index, claim, inverse: { kind: 'add', path: op.path, content: op.content } };
  }
  if (op.kind === 'write') {
    if (op.previous == null) {
      const claim = unknown<boolean>(`cannot invert the write to ${op.path}: the previous content is unknown`, { about: [op.path] });
      return { index, claim, inverse: null, reason: claim.reason };
    }
    const claim = proven(true, [{ kind: 'structural', id: 'write-restore', note: `restore previous content of ${op.path}` }], { about: [op.path] });
    return { index, claim, inverse: { kind: 'write', path: op.path, content: op.previous } };
  }
  if (op.kind === 'move') {
    if (!op.from || !op.to) {
      const claim = contradicted(false, 'the move has no concrete from/to to reverse');
      return { index, claim, inverse: null, reason: claim.reason };
    }
    const claim = proven(true, [{ kind: 'structural', id: 'move-swap', note: `${op.from} <-> ${op.to}` }], { about: [op.from, op.to] });
    return { index, claim, inverse: { kind: 'move', from: op.to, to: op.from } };
  }
  const claim = unknown<boolean>('unknown operation kind');
  return { index, claim, inverse: null, reason: claim.reason };
}

/** Invert a sequence; the inverse runs in the reverse application order. */
export function invertOps(ops: readonly Op[] | null | undefined, state?: CalculusState): InvertResult {
  const list = [...(ops || [])];
  if (!list.length) {
    return {
      invertible: proven(true, [{ kind: 'structural', id: 'empty', note: 'nothing to invert' }]),
      inverse: [],
      steps: [],
      warnings: [],
    };
  }
  const steps: OpInversion[] = list.map((op, i) => ({ ...invertOp(op, state), index: i }));
  const invertible = allOf(steps.map((s) => s.claim));
  const complete = steps.every((s) => s.inverse !== null) && invertible.status === 'proven';
  const inverse = complete ? steps.map((s) => s.inverse as Op).reverse() : [];
  const warnings = steps
    .filter((s) => s.claim.status !== 'proven')
    .map((s) => s.reason || s.claim.reason || `operation ${s.index} is not provably invertible`);
  return { invertible, inverse, steps, warnings };
}

/* ------------------------------ commutativity ----------------------------- */

function isPureUpdate(op: Op): boolean {
  return op.kind === 'update' && !!op.path && !op.unresolved && op.scope === undefined;
}

interface HunkText {
  hunk: Hunk;
  old: string;
  next: string;
}

function updateHunks(op: UpdateOp): HunkText[] {
  return (op.hunks || []).map((h) => ({ hunk: h, old: hunkOld(h), next: hunkNew(h) }));
}

function dedupe(xs: readonly string[]): string[] {
  return [...new Set(xs)];
}

/**
 * Do two operations commute (P1 ∘ P2 = P2 ∘ P1)?
 *
 * Conservative rules, in order:
 *   1. Unresolved/scope-based operations: unknown (the touched set is not fixed).
 *   2. Disjoint touched paths: proven (they cannot interact).
 *   3. Same path, both pure updates whose hunks all have a non-overlapping `@@`
 *      prior (`startOld`) and no replaceAll: proven when the line spans are
 *      disjoint. Overlapping or unknown spans: unknown, never "probably fine".
 *   4. Same path touching read/write/add/delete/move: unknown unless both are
 *      pure no-op? No — unknown; semantic interaction is not proven absent.
 */
export function commutes(a: Op, b: Op, state?: CalculusState): Claim<boolean> {
  const pa = touchedPaths(a);
  const pb = touchedPaths(b);
  if (!pa.complete || !pb.complete) {
    return unknown('at least one operation has no fixed concrete path set, so independence is unproven');
  }
  const about = dedupe([...pa.paths, ...pb.paths]);
  const overlap = pa.paths.filter((p) => pb.paths.includes(p));
  if (!overlap.length) {
    return proven(true, [{
      kind: 'disjoint-paths',
      id: about.join(','),
      note: 'the operations touch no path in common',
    }], { about });
  }
  if (overlap.length === 1 && isPureUpdate(a) && isPureUpdate(b) && pa.paths.length === 1 && pb.paths.length === 1) {
    const ua = a as UpdateOp;
    const ub = b as UpdateOp;
    if (ua.replaceAll === true || ub.replaceAll === true) {
      return unknown(`one of the updates on ${overlap[0]} is replace-all, whose affected region is not fixed`, { about });
    }
    const ha = updateHunks(ua);
    const hb = updateHunks(ub);
    const spansOf = (hs: HunkText[]): Array<[number, number] | null> =>
      hs.map((h) => {
        if (h.old === h.next) return null; // no-op hunk touches nothing
        const start = h.hunk.startOld;
        if (start == null || !Number.isFinite(start)) return null;
        const oldLines = h.old ? h.old.split('\n').length : 0;
        // A hunk with startOld and N removed/context lines touches [start, start+N-1].
        // An insert-only hunk at line L touches the boundary at L.
        return oldLines > 0 ? [start, start + oldLines - 1] : [start, start];
      });
    const spansA = spansOf(ha);
    const spansB = spansOf(hb);
    const noopA = ha.every((h) => h.old === h.next);
    const noopB = hb.every((h) => h.old === h.next);
    if (noopA || noopB) {
      return proven(true, [{
        kind: 'noop',
        id: overlap[0],
        note: 'a no-op update touches nothing',
      }], { about });
    }
    // Line spans are the cheapest evidence, but a hunk without an @@ prior is
    // not a dead end: the content proof below (unique location + disjoint
    // offsets) is the real evidence, and the line spans only short-circuit it.
    const activeA = spansA.filter((s): s is [number, number] => s !== null);
    const activeB = spansB.filter((s): s is [number, number] => s !== null);
    if (activeA.length && activeB.length) {
      const disjoint = activeA.every(([a0, a1]) => activeB.every(([b0, b1]) => a1 < b0 || b1 < a0));
      if (!disjoint) {
        return unknown(`the updates touch overlapping line spans on ${overlap[0]}`, { about });
      }
    }
    const path = overlap[0];
    const exactReceipt = (h: HunkText): boolean => {
      const r = h.hunk.receipt;
      if (!r || r.tier !== 'exact' || r.unique !== true) return false;
      if (typeof r.anchorSha === 'string' && r.anchorSha
        && r.anchorSha !== sha256(h.old).slice(0, 16)) return false;
      return true;
    };
    // Exact unique receipts carry resolved byte ranges only when they were
    // resolved against the same snapshot digest; comparing coordinates from
    // different file versions proves nothing, so fall through to content proof.
    const receiptRanges = (hs: HunkText[]): { snapshotSha: string; ranges: Array<[number, number]> } | null => {
      const out: Array<[number, number]> = [];
      let snapshotSha: string | null = null;
      for (const h of hs) {
        if (!h.old || h.old === h.next) continue;
        if (!exactReceipt(h)) return null;
        const r = h.hunk.receipt!;
        if (typeof r.snapshotSha !== 'string' || !r.snapshotSha) return null;
        if (snapshotSha === null) snapshotSha = r.snapshotSha;
        else if (snapshotSha !== r.snapshotSha) return null;
        if (!Number.isFinite(r.offset) || !Number.isFinite(r.length)) return null;
        const start = Number(r.offset);
        const length = Number(r.length);
        if (start < 0 || length < 0) return null;
        out.push([start, start + length]);
      }
      return snapshotSha && out.length ? { snapshotSha, ranges: out } : null;
    };
    const receiptA = receiptRanges(ha);
    const receiptB = receiptRanges(hb);
    if (receiptA && receiptB && receiptA.snapshotSha === receiptB.snapshotSha) {
      const intervalsOverlap = (a0: number, a1: number, b0: number, b1: number): boolean => a0 < b1 && b0 < a1;
      const overlaps = receiptA.ranges.some(([a0, a1]) => receiptB.ranges.some(([b0, b1]) => intervalsOverlap(a0, a1, b0, b1)));
      if (!overlaps) {
        return proven(true, [{
          kind: 'disjoint-ranges-receipt',
          id: path,
          digest: receiptA.snapshotSha,
          note: 'both old texts carry exact unique anchor byte ranges against the same snapshot and those ranges do not overlap',
        }], { about });
      }
      return unknown(`the exact anchor byte ranges overlap on ${path}`, { about });
    }
    // Line spans are only meaningful against the same snapshot, and an update
    // that changes line count could shift a later line-addressed hunk. Prove
    // independence against the actual content: each old text must be located
    // in the snapshot and the two old texts must not overlap.
    const snap = snapshotOf(state, path);
    if (!snap.known || !snap.exists || snap.text === undefined) {
      return unknown(`cannot prove the disjoint updates on ${path} commute without the current file content`, { about });
    }
    // Every *active* hunk has to locate, not just the last one: overwriting a
    // single offset per side made this check meaningless for multi-hunk updates.
    const snapText = snap.text as string;
    const snapIndex = indexOf(snapText);
    interface LocatedRange { line: number; start: number; end: number; }
    const rangesOf = (hs: HunkText[]): LocatedRange[] | null => {
      const out: LocatedRange[] = [];
      for (const h of hs) {
        if (!h.old || h.old === h.next) continue;
        const loc = locateIn(snapIndex, h.old, { unify: false, fuzzy: false });
        if (loc.count !== 1 || loc.indices.length !== 1) return null;
        const line = loc.indices[0]!;
        const lineStart = snapIndex.offsetOf(line);
        const at = snapText.indexOf(h.old, lineStart);
        if (at < 0 || snapText.slice(at, at + h.old.length) !== h.old) return null;
        out.push({ line, start: at, end: at + h.old.length });
      }
      return out;
    };
    const rangesA = rangesOf(ha);
    const rangesB = rangesOf(hb);
    if (!rangesA || !rangesB) {
      return unknown(`an update on ${path} does not locate uniquely in the current content`, { about });
    }
    const lineSpanOf = (text: string): number => text ? text.split('\n').length : 0;
    const locatedA = ha.filter((h) => h.old && h.old !== h.next);
    const locatedB = hb.filter((h) => h.old && h.old !== h.next);
    // Keep the conservative line-overlap refusal first: distinct substrings on
    // one line can still shift each other when replacement lengths differ.
    const lineOverlap = rangesA.some((ra, i) => rangesB.some((rb, j) => {
      const a1 = ra.line + lineSpanOf(locatedA[i]!.old);
      const b1 = rb.line + lineSpanOf(locatedB[j]!.old);
      return ra.line < b1 && rb.line < a1;
    }));
    if (lineOverlap) return unknown(`the updates on ${path} could touch the same region`, { about });
    const intersects = rangesA.some((ra) => rangesB.some((rb) => ra.start < rb.end && rb.start < ra.end));
    if (rangesA.length > 0 && rangesB.length > 0 && !intersects) {
      return proven(true, [{
        kind: 'disjoint-ranges',
        id: path,
        digest: snap.digest,
        note: 'both old texts locate uniquely in the snapshot, their verified character intervals do not overlap, and their line ranges are disjoint',
      }], { about });
    }
    return unknown(`the updates on ${path} could touch the same region`, { about });
  }
  return unknown(`the operations touch the same path (${overlap.join(', ')}) and their interaction is not proven absent`, { about });
}

/* ------------------------------- composition ------------------------------ */

export type ComposeStatus = 'reduced' | 'sequential' | 'unknown' | 'undefined';

export interface ComposeResult {
  status: ComposeStatus;
  /** The resulting operations (reduced or sequential); [] when not defined. */
  ops: Op[];
  claim: Claim<boolean>;
  reason?: string;
}

function lineDiffChanges(oldText: string, newText: string): Change[] {
  const oldLines = oldText.split('\n');
  const newLines = newText.split('\n');
  let prefix = 0;
  while (prefix < oldLines.length && prefix < newLines.length && oldLines[prefix] === newLines[prefix]) prefix += 1;
  let suffix = 0;
  while (suffix < oldLines.length - prefix && suffix < newLines.length - prefix
    && oldLines[oldLines.length - 1 - suffix] === newLines[newLines.length - 1 - suffix]) suffix += 1;
  const changes: Change[] = [];
  for (let i = 0; i < prefix; i += 1) changes.push({ type: 'ctx', text: oldLines[i]! });
  for (let i = prefix; i < oldLines.length - suffix; i += 1) changes.push({ type: 'del', text: oldLines[i]! });
  for (let i = prefix; i < newLines.length - suffix; i += 1) changes.push({ type: 'add', text: newLines[i]! });
  for (let i = oldLines.length - suffix; i < oldLines.length; i += 1) changes.push({ type: 'ctx', text: oldLines[i]! });
  return changes;
}

/**
 * Compose two operations sequentially.
 *
 * A reduction is only produced when it is provably semantics-preserving:
 *   * write(path, c1) then write(path, c2)  ⇒ write(path, c2), provided both
 *     write the same path and the intervening op is the adjacent one;
 *   * add(path) then delete(path)           ⇒ empty (identity), same path;
 *   * update(path, A→B) then update(path, B→C) ⇒ update(path, A→C), when both
 *     are single-hunk updates on the same single path, neither is replaceAll,
 *     the first hunk's new text is exactly the second hunk's old text, and the
 *     state proves the first old text has a single occurrence that precedes any
 *     other occurrence of B (or the state is unavailable, in which case the
 *     reduction is NOT claimed and the sequential pair is kept). Context lines
 *     are preserved by a line diff of A against C.
 *
 * Otherwise the composition stays sequential when the two are independent
 * (disjoint paths), is `unknown` when interaction is unproven, and `undefined`
 * when an operation is structurally invalid.
 */
export function compose(a: Op, b: Op, state?: CalculusState): ComposeResult {
  const problemA = validateOpShape(a);
  const problemB = validateOpShape(b);
  if (problemA || problemB) {
    const reason = problemA || problemB || 'not composable';
    return { status: 'undefined', ops: [], claim: contradicted(false, reason), reason };
  }
  const pa = touchedPaths(a);
  const pb = touchedPaths(b);

  // Identity: add then delete of the same path.
  if (a.kind === 'add' && b.kind === 'delete' && a.path === b.path) {
    return {
      status: 'reduced',
      ops: [],
      claim: proven(true, [{ kind: 'composition', id: 'add-delete-identity', note: `${a.path}: add then delete is the identity` }], { about: [a.path] }),
    };
  }

  // Whole-file last-write-wins on the same path.
  if (a.kind === 'write' && b.kind === 'write' && a.path === b.path) {
    return {
      status: 'reduced',
      ops: [{ ...b, ...(b.mode == null && a.mode != null ? { mode: a.mode } : {}) }],
      claim: proven(true, [{ kind: 'composition', id: 'write-overwrite', note: `${a.path}: the second whole-file write replaces the first` }], { about: [a.path] }),
    };
  }

  // Replace-replace reduction with a strict side condition.
  if (isPureUpdate(a) && isPureUpdate(b) && pa.complete && pb.complete
    && pa.paths.length === 1 && pb.paths.length === 1 && pa.paths[0] === pb.paths[0]) {
    const ua = a as UpdateOp;
    const ub = b as UpdateOp;
    if (ua.replaceAll !== true && ub.replaceAll !== true
      && ua.hunks?.length && ua.hunks.length === ub.hunks?.length) {
      const pairs = ua.hunks!.map((hunkA, i) => {
        const hunkB = ub.hunks![i]!;
        return {
          hunkA, hunkB,
          ra: { old: hunkOld(hunkA), next: hunkNew(hunkA) },
          rb: { old: hunkOld(hunkB), next: hunkNew(hunkB) },
        };
      });
      // Every pair needs two *anchored* replacements. An insert-only hunk has
      // `old === ''`, and `''` occurs at offset 0 of everything, so the old side
      // condition was vacuously true and the reduction was claimed proven for a
      // pair that cannot even be applied. An append has no line anchor either.
      const anchored = (h: Hunk, r: { old: string; next: string }): boolean =>
        Boolean(r.old) && r.old !== r.next && h.atEof !== true && h.replaceAll !== true;
      if (pairs.every((p) => anchored(p.hunkA, p.ra) && anchored(p.hunkB, p.rb)
        && p.ra.next === p.rb.old)) {
        // The side condition for every pair: B = ra.next must not occur before
        // the replaced A, and A itself must occur exactly once.
        const path = pa.paths[0];
        const snap = snapshotOf(state, path);
        if (snap.known && snap.exists && snap.text !== undefined) {
          const before = snap.text;
          const beforeIndex = indexOf(before);
          for (const p of pairs) {
            const aCount = uniqueOccurrenceCount(before, beforeIndex, p.ra.old);
            if (aCount !== 1) {
              return {
                status: 'unknown',
                ops: [a, b],
                claim: unknown(`cannot reduce the replace chain on ${path}: the first old text occurs ${aCount} times`, { about: [path] }),
                reason: 'the first old text is not unique, so the second replace could target a different occurrence',
              };
            }
            const bCount = uniqueOccurrenceCount(before, beforeIndex, p.rb.old);
            if (bCount !== 0) {
              return {
                status: 'unknown',
                ops: [a, b],
                claim: unknown(`cannot reduce the replace chain on ${path}: the intermediate text already occurs ${bCount} time${bCount === 1 ? '' : 's'}`, { about: [path] }),
                reason: 'the intermediate text is not unique in the pre-image, so the second replace is ambiguous',
              };
            }
          }
          const reducedHunks: Hunk[] = pairs.map((p) => ({
            ...p.hunkA,
            changes: lineDiffChanges(p.ra.old, p.rb.next),
          }));
          const reduced: Op = { ...ua, hunks: reducedHunks };
          return {
            status: 'reduced',
            ops: [reduced],
            claim: proven(true, [{
              kind: 'composition',
              id: 'replace-chain',
              digest: sha256(pairs.map((p) => `${p.ra.old}\u0000${p.rb.next}`).join('\u0001')),
              note: `${path}: A→B→C reduces to A→C with a unique A and no intermediate B in the pre-image for ${pairs.length} hunk${pairs.length === 1 ? '' : 's'}`,
            }], { about: [path] }),
          };
        }
        return {
          status: 'unknown',
          ops: [a, b],
          claim: unknown(`cannot reduce the replace chain on ${path} without the current file content`, { about: [path] }),
          reason: 'the side condition needs the file content to rule out an earlier intermediate occurrence',
        };
      }
    }
  }

  const commutesClaim = commutes(a, b, state);
  if (commutesClaim.status === 'proven') {
    return {
      status: 'sequential',
      ops: [a, b],
      claim: proven(true, nonEmptyEvidence(commutesClaim.evidence, 'commutation'), { about: commutesClaim.about }),
    };
  }
  return {
    status: 'unknown',
    ops: [a, b],
    claim: commutesClaim.status === 'unknown'
      ? commutesClaim
      : unknown(`the two operations do not commute: ${commutesClaim.reason || 'interaction unproven'}`, { about: commutesClaim.about }),
    reason: commutesClaim.reason,
  };
}

/** Compose a whole sequence left-to-right, keeping an explicit claim per step. */
export function composeSequence(ops: readonly Op[] | null | undefined, state?: CalculusState): {
  status: ComposeStatus;
  ops: Op[];
  claim: Claim<boolean>;
  steps: ComposeResult[];
  warnings: string[];
} {
  const list = [...(ops || [])];
  if (!list.length) {
    return {
      status: 'sequential',
      ops: [],
      claim: proven(true, [{ kind: 'composition', id: 'empty', note: 'empty sequence' }]),
      steps: [],
      warnings: [],
    };
  }
  let current: Op[] = [...list];
  const steps: ComposeResult[] = [];
  const warnings: string[] = [];
  let reducedAny = false;
  let index = 0;
  while (index < current.length - 1) {
    const step = compose(current[index], current[index + 1], state);
    steps.push(step);
    if (step.status === 'undefined') {
      return { status: 'undefined', ops: [], claim: step.claim, steps, warnings: [...warnings, step.reason || 'undefined composition'] };
    }
    if (step.status === 'reduced') {
      reducedAny = true;
      current = [...current.slice(0, index), ...step.ops, ...current.slice(index + 2)];
      // Stay at the same index: the reduced op (if any) must be folded against
      // its new right neighbour, and an empty replacement re-checks the pair
      // that closed the gap. The array strictly shrank, so this terminates.
      continue;
    }
    index += 1;
  }
  const combined = allOf(steps.map((s) => s.claim));
  const finalStatus: ComposeStatus = combined.status === 'proven'
    ? (reducedAny ? 'reduced' : 'sequential')
    : (combined.status === 'contradicted' ? 'undefined' : 'unknown');
  return {
    status: finalStatus,
    ops: current,
    claim: combined,
    steps,
    warnings,
  };
}

/** Expose the structural validity check for plan construction. */
export function validateOp(op: Op): Claim<boolean> {
  const problem = validateOpShape(op);
  if (problem) return contradicted(false, problem);
  const path = pathOf(op);
  const evidence: EvidenceRef[] = [{ kind: 'structural', id: String(op.kind), ...(path ? { note: path } : {}) }];
  return observed(true, nonEmptyEvidence(evidence, 'operation validation'), { about: path ? [path] : [] });
}

// Note: callers import `Claim` and the constructors directly from claim.ts.
