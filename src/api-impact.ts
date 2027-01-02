// Edit-time symbolic API-impact analysis.
//
// When a diff changes a callable's signature (parameters, defaults, return
// type), removes/renames a callable, or changes an exported type shape, this
// module compares the pre-edit and post-edit parses and looks up repository
// call sites through the symbolic index. The caller (respond.ts) can then ask
// the user through the harness's question tool before leaving call sites stale
// or applying an incompatible change. No call-site edits are invented here.

import { existsSync, readFileSync } from 'node:fs';
import { plural } from './plural.js';
import { cmpString } from './strings.js';
import { relative, resolve } from 'node:path';
import { applyOpsToText } from './anchors.js';
import { hunkOld } from './diff-parser.js';
import {
  parseSourceFile,
  type FileAnalysis,
  type ParamInfo,
  type SymbolDef,
  type SymbolKind,
} from './code-parse.js';
import {
  buildCodeIndex,
  findCallSitesForDeclaration,
  type CodeIndex,
  type CallSiteHit,
} from './code-intel.js';
import type { Hunk, Op, Opts, Question } from './types.js';
import { rat, subR, mulR, formatRational, type Rational } from './posterior.js';

export interface ApiCallSite {
  file: string;
  line: number;
  column: number;
  caller?: string | null;
  callText: string;
  argsText?: string;
  member?: string;
  isNew?: boolean;
  /** Graph-derived likelihood that this call site actually breaks. */
  impactScore?: number;
  transitiveCallers?: number;
  centrality?: number;
  rankReason?: string;
  /** Exact rational probability that this call site is affected, as `num/den`. */
  impactProbability?: string;
  impactProbabilityDecimal?: number;
  probabilityReason?: string;
}

export interface ApiChange {
  kind: 'signature-changed' | 'api-removed' | 'api-renamed' | 'type-changed';
  file: string;
  symbol: string;
  newSymbol?: string;
  line: number;
  column: number;
  oldSignatureText: string;
  newSignatureText?: string;
  details: string[];
  addedParams: Array<{ name: string; required: boolean; type?: string }>;
  removedParams: string[];
  changedParams: string[];
  returnTypeChanged?: { from: string | null; to: string | null };
  breaking: boolean;
  syncRecommended: boolean;
  callSites: ApiCallSite[];
}

export interface ApiImpactReport {
  root: string;
  changes: ApiChange[];
  callSiteCount: number;
  warnings: string[];
  indexReady: boolean;
  editedFiles: string[];
}

const API_KINDS = new Set<SymbolKind>([
  'function', 'method', 'constructor', 'class', 'interface', 'type',
]);

const CALLABLE_KINDS = new Set<SymbolKind>(['function', 'method', 'constructor']);

interface EditedFile {
  path: string;
  oldText: string;
  newText: string;
  /** Pre-edit line ranges plus their post-edit line delta. */
  oldRanges: Array<{ start: number; end: number; delta: number }>;
  wholeFile: boolean;
  /** For whole-file writes with unchanged line count: 1-based old lines actually changed. */
  changedOldLines?: Set<number>;
}

function changedOldLinesForWrite(oldText: string, newText: string): Set<number> | undefined {
  const oldLines = oldText.split('\n');
  const newLines = newText.split('\n');
  if (oldLines.length !== newLines.length) return undefined;
  const changed = new Set<number>();
  for (let i = 0; i < oldLines.length; i += 1) {
    if (oldLines[i] !== newLines[i]) changed.add(i + 1);
  }
  return changed;
}

function normalizePath(path: string): string {
  return path.replace(/\\/g, '/').replace(/^\.\//, '');
}

function containedRead(root: string, relPath: string): string {
  const abs = resolve(root, relPath);
  const rel = relative(root, abs);
  if (rel.startsWith('..') || rel.startsWith('/') || /^[A-Za-z]:/.test(rel)) return '';
  try {
    return existsSync(abs) ? readFileSync(abs, 'utf8') : '';
  } catch {
    return '';
  }
}

function lineNumberAt(text: string, offset: number): number {
  let line = 1;
  for (let i = 0; i < offset && i < text.length; i += 1) if (text[i] === '\n') line += 1;
  return line;
}

function oldLineCount(hunk: { changes: Array<{ type: string }> }): number {
  return hunk.changes.filter((c) => c.type !== 'add').length;
}

function editedFileFor(op: Op, root: string, opts: Opts, baseText?: string, warnings?: string[]): EditedFile | null {
  if (op.kind === 'move') return null;
  const relPath = normalizePath(String(op.path ?? ''));
  if (!relPath) return null;
  const overrideMap = (opts as Record<string, unknown>).preEditTexts;
  let override: unknown;
  if (overrideMap instanceof Map) override = overrideMap.get(relPath);
  else if (overrideMap && typeof overrideMap === 'object') override = (overrideMap as Record<string, unknown>)[relPath];
  // An op that follows another op on the same path continues from that op's
  // output, not from the original bytes.
  const oldText = baseText !== undefined
    ? baseText
    : typeof override === 'string' ? override : containedRead(root, relPath);
  if (op.kind === 'add') {
    // A brand-new file introduces APIs but cannot break existing call sites yet.
    return null;
  }
  if (op.kind === 'delete') {
    return { path: relPath, oldText, newText: '', oldRanges: [], wholeFile: true };
  }
  if (op.kind === 'write') {
    const newText = String(op.content ?? '');
    return {
      path: relPath, oldText, newText, oldRanges: [], wholeFile: true,
      ...(oldText !== newText ? { changedOldLines: changedOldLinesForWrite(oldText, newText) } : {}),
    };
  }
  // update
  const applied = applyOpsToText(oldText, [op], opts);
  if (!applied.ok) {
    warnings?.push(`API impact skipped ${relPath}: the hunk does not apply to the current text (${applied.reason})`);
    return null;
  }
  const ranges: Array<{ start: number; end: number; delta: number }> = [];
  for (const h of op.hunks || []) {
    const oldCount = oldLineCount(h);
    const added = (h.changes || []).filter((c) => c.type === 'add').length;
    const deleted = (h.changes || []).filter((c) => c.type === 'del').length;
    const delta = added - deleted;
    const startLine = resolveOldStartLine(oldText, h);
    if (startLine === null) continue;
    if (oldCount <= 0) {
      // A pure insertion shifts lines after its position; it changes no call text.
      ranges.push({ start: startLine + 1, end: startLine, delta });
    } else {
      ranges.push({ start: startLine, end: startLine + oldCount - 1, delta });
    }
  }
  return { path: relPath, oldText, newText: applied.text, oldRanges: ranges, wholeFile: false };
}

function resolveOldStartLine(oldText: string, h: Hunk): number | null {
  if (Number.isFinite(h.startOld) && h.startOld != null) return Number(h.startOld);
  const needle = hunkOld(h);
  if (!needle) return null;
  const at = oldText.indexOf(needle);
  if (at < 0) return null;
  return lineNumberAt(oldText, at);
}

export interface EditRange { start: number; end: number; delta: number }

/** Ordered edit chain for one file: maps current-coordinate ranges back to the original text. */
export class EditChain {
  private chain: EditRange[] = [];

  get oldRanges(): EditRange[] {
    return this.chain.map((r) => ({ ...r }));
  }

  get length(): number { return this.chain.length; }

  append(next: readonly EditRange[]): EditRange[] {
    const mapped = mapRangesToOriginal(this.chain, next);
    this.chain.push(...mapped.map((r) => ({ ...r })));
    this.chain.sort((a, b) => a.start - b.start || a.end - b.end);
    return mapped;
  }
}

function mapRangesToOriginal(
  prior: ReadonlyArray<{ start: number; end: number; delta: number }>,
  next: ReadonlyArray<{ start: number; end: number; delta: number }>,
): Array<{ start: number; end: number; delta: number }> {
  if (!prior.length || !next.length) return [...next];
  const priorSorted = [...prior].sort((a, b) => a.start - b.start || a.end - b.end);
  let shift = 0;
  const currentRanges = priorSorted.map((r) => {
    const cur: { start: number; end: number; delta: number } = {
      start: r.start + shift, end: r.end + shift, delta: r.delta,
    };
    shift += r.delta;
    return cur;
  });
  const invShift = (line: number): number => {
    // Inverse of shiftedLine for a line measured in the current post-prior text.
    let x = line;
    for (let pass = 0; pass < 3; pass += 1) {
      let delta = 0;
      for (const p of currentRanges) if (p.end < x) delta += p.delta;
      const nx = line - delta;
      if (nx === x) break;
      x = nx;
    }
    return x;
  };
  return next.map((r) => {
    if (r.end < r.start) {
      const origEnd = invShift(r.end);
      return { start: origEnd + 1, end: origEnd, delta: r.delta };
    }
    return { start: invShift(r.start), end: invShift(r.end), delta: r.delta };
  });
}

const CONTAINER_KINDS = new Set<SymbolKind>(['class', 'interface', 'namespace', 'enum', 'function', 'method', 'constructor', 'type']);

function buildContainerMap(symbols: SymbolDef[]): Map<string, SymbolDef> {
  const byId = new Map(symbols.map((s) => [s.id, s]));
  const original = new Map<string, number>();
  symbols.forEach((s, i) => original.set(s.id, i));
  const ordered = symbols.map((s) => ({ s, i: original.get(s.id)! }))
    .sort((a, b) => a.s.start - b.s.start || b.s.end - a.s.end || a.i - b.i);
  const stack: SymbolDef[] = [];
  const out = new Map<string, SymbolDef>();
  for (const { s: sym } of ordered) {
    while (stack.length && stack[stack.length - 1]!.end < sym.end) stack.pop();
    const hint = sym.ownerClassId ?? sym.ownerEnumId ?? sym.ownerNamespaceId;
    let best: SymbolDef | undefined = hint ? byId.get(hint) : undefined;
    if (!best) {
      let bestSpan = Infinity;
      let bestIndex = Infinity;
      for (let k = stack.length - 1; k >= 0; k -= 1) {
        const c = stack[k]!;
        if (c.id === sym.id || !CONTAINER_KINDS.has(c.kind)) continue;
        if (c.start > sym.start || c.end < sym.end) continue;
        if (c.start === sym.start && c.end === sym.end) continue;
        const span = c.end - c.start;
        const idx = original.get(c.id) ?? Infinity;
        if (span < bestSpan || (span === bestSpan && idx < bestIndex)) {
          bestSpan = span;
          bestIndex = idx;
          best = c;
        }
      }
    }
    if (best) out.set(sym.id, best);
    if (CONTAINER_KINDS.has(sym.kind)) stack.push(sym);
  }
  return out;
}

function qualifiedSymbolKey(
  symbols: SymbolDef[],
  sym: SymbolDef,
  memo: Map<string, SymbolDef | undefined> = new Map(),
  parentMap?: Map<string, SymbolDef>,
): { key: string; parent?: string } {
  const containers = parentMap ?? buildContainerMap(symbols);
  const chain: string[] = [sym.name];
  const visited = new Set<string>([sym.id]);
  let cur: SymbolDef | undefined = sym;
  while (cur) {
    let parent: SymbolDef | undefined;
    if (memo.has(cur.id)) parent = memo.get(cur.id);
    else {
      parent = containers.get(cur.id);
      memo.set(cur.id, parent);
    }
    if (!parent || visited.has(parent.id)) break;
    visited.add(parent.id);
    chain.unshift(parent.name);
    cur = parent;
  }
  return {
    key: chain.join('.'),
    ...(chain.length > 1 ? { parent: chain.slice(0, -1).join('.') } : {}),
  };
}

interface ApiGroup {
  key: string;
  parent?: string;
  name: string;
  kind: SymbolKind;
  symbols: SymbolDef[];
  primary: SymbolDef;
}

function pickPrimary(symbols: SymbolDef[]): SymbolDef {
  const impl = symbols.find((s) => s.hasBody !== false);
  return impl ?? symbols[0]!;
}

function apiGroups(analysis: FileAnalysis): Map<string, ApiGroup> {
  const out = new Map<string, ApiGroup>();
  const containerMemo = new Map<string, SymbolDef | undefined>();
  const parentMap = buildContainerMap(analysis.symbols);
  for (const sym of analysis.symbols) {
    if (!API_KINDS.has(sym.kind)) continue;
    if (sym.kind === 'class' && sym.ownerClassId) {
      // nested classes are still API-shaped; keep them.
    }
    const { key, parent } = qualifiedSymbolKey(analysis.symbols, sym, containerMemo, parentMap);
    const existing = out.get(key);
    if (existing) {
      existing.symbols.push(sym);
      existing.primary = pickPrimary(existing.symbols);
    } else {
      out.set(key, {
        key, ...(parent ? { parent } : {}), name: sym.name, kind: sym.kind,
        symbols: [sym], primary: sym,
      });
    }
  }
  return out;
}

function paramText(p: ParamInfo): string {
  const rest = p.rest ? '...' : '';
  const opt = p.optional && !p.hasDefault ? '?' : '';
  const type = p.type ? `: ${p.type}` : '';
  const def = p.hasDefault && p.defaultText !== undefined ? ` = ${p.defaultText}` : '';
  return `${rest}${p.name}${opt}${type}${def}`;
}

function signatureText(sym: SymbolDef): string {
  if (!sym.signature) {
    if (sym.declaredType) return `${sym.name}: ${sym.declaredType}`;
    return sym.name;
  }
  const sig = sym.signature;
  const tp = sig.typeParams ? `[${sig.typeParams.replace(/^\[|\]$/g, '')}]` : '';
  const params = sig.params.map(paramText).join(', ');
  const ret = sig.returnType ? `: ${sig.returnType}` : '';
  const prefix = sig.async ? 'async ' : '';
  return `${prefix}${sym.kind === 'constructor' ? 'constructor' : sym.name}${tp}(${params})${ret}`;
}

interface SignatureDelta {
  details: string[];
  addedParams: Array<{ name: string; required: boolean; type?: string }>;
  removedParams: string[];
  changedParams: string[];
  returnTypeChanged?: { from: string | null; to: string | null };
  breaking: boolean;
}

function compareSignatures(oldSym: SymbolDef, newSym: SymbolDef): SignatureDelta {
  const details: string[] = [];
  const addedParams: Array<{ name: string; required: boolean; type?: string }> = [];
  const removedParams: string[] = [];
  const changedParams: string[] = [];
  let breaking = false;
  const oldSig = oldSym.signature;
  const newSig = newSym.signature;
  if (!oldSig && !newSig) {
    if ((oldSym.declaredType ?? '') !== (newSym.declaredType ?? '')) {
      details.push(`type changed: \`${oldSym.declaredType ?? '(none)'}\` → \`${newSym.declaredType ?? '(none)'}\``);
      breaking = true;
    }
    return { details, addedParams, removedParams, changedParams, breaking };
  }
  const oldParams = oldSig?.params ?? [];
  const newParams = newSig?.params ?? [];
  const max = Math.max(oldParams.length, newParams.length);
  for (let i = 0; i < max; i += 1) {
    const a = oldParams[i];
    const b = newParams[i];
    if (!a && b) {
      const required = !(b.optional || b.hasDefault || b.rest);
      addedParams.push({ name: b.name, required, ...(b.type ? { type: b.type } : {}) });
      details.push(`added parameter \`${b.name}\`${b.type ? `: ${b.type}` : ''}${required ? ' (required)' : ' (optional/with default)'}`);
      if (required) breaking = true;
      continue;
    }
    if (a && !b) {
      removedParams.push(a.name);
      details.push(`removed parameter \`${a.name}\`${a.type ? `: ${a.type}` : ''}`);
      breaking = true;
      continue;
    }
    if (!a || !b) continue;
    if (a.name !== b.name) {
      changedParams.push(`\`${a.name}\` → \`${b.name}\``);
      details.push(`parameter ${i + 1} renamed: \`${a.name}\` → \`${b.name}\``);
    }
    if ((a.type ?? '') !== (b.type ?? '')) {
      changedParams.push(`\`${b.name}\` type`);
      details.push(`parameter \`${b.name}\` type changed: \`${a.type ?? '(any)'}\` → \`${b.type ?? '(any)'}\``);
      breaking = true;
    }
    const oldOptional = !!(a.optional || a.hasDefault);
    const newOptional = !!(b.optional || b.hasDefault);
    if (oldOptional !== newOptional) {
      changedParams.push(`\`${b.name}\` optionality`);
      details.push(`parameter \`${b.name}\` became ${newOptional ? 'optional' : 'required'}`);
      if (!newOptional) breaking = true;
    }
    if (!!a.rest !== !!b.rest) {
      changedParams.push(`\`${b.name}\` rest`);
      details.push(`parameter \`${b.name}\` rest/variadic changed`);
      breaking = true;
    }
    if ((a.hasDefault ?? false) !== (b.hasDefault ?? false)
      || (a.hasDefault && b.hasDefault && a.defaultText !== b.defaultText)) {
      changedParams.push(`\`${b.name}\` default`);
      details.push(`parameter \`${b.name}\` default value changed: \`${a.defaultText ?? '(none)'}\` → \`${b.defaultText ?? '(none)'}\``);
    }
  }
  const oldRet = oldSig?.returnType ?? null;
  const newRet = newSig?.returnType ?? null;
  let returnTypeChanged: { from: string | null; to: string | null } | undefined;
  if (oldRet !== newRet) {
    returnTypeChanged = { from: oldRet, to: newRet };
    details.push(`return type changed: \`${oldRet ?? '(unannotated)'}\` → \`${newRet ?? '(unannotated)'}\``);
  }
  if (!!oldSig?.async !== !!newSig?.async) {
    details.push(`async modifier changed: ${oldSig?.async ? 'async' : 'sync'} → ${newSig?.async ? 'async' : 'sync'}`);
    breaking = true;
  }
  if ((oldSig?.typeParams ?? '') !== (newSig?.typeParams ?? '')) {
    details.push(`type parameters changed: \`${oldSig?.typeParams ?? '(none)'}\` → \`${newSig?.typeParams ?? '(none)'}\``);
    changedParams.push('type parameters');
  }
  return {
    details, addedParams, removedParams, changedParams, breaking,
    ...(returnTypeChanged ? { returnTypeChanged } : {}),
  };
}

function isCallSiteEdited(file: string, line: number, edited: Map<string, EditedFile>): boolean {
  const ed = edited.get(normalizePath(file));
  if (!ed) return false;
  if (ed.wholeFile) return ed.changedOldLines ? ed.changedOldLines.has(line) : true;
  // Only a text interval overlap means the call site itself was rewritten. A
  // pure insertion has end < start and only shifts later lines.
  return ed.oldRanges.some((r) => r.end >= r.start && line >= r.start && line <= r.end);
}

function shiftedLine(file: string, line: number, edited: Map<string, EditedFile>): number {
  const ed = edited.get(normalizePath(file));
  if (!ed || ed.wholeFile) return line;
  let shift = 0;
  for (const r of ed.oldRanges) {
    if (r.end < line) shift += r.delta;
  }
  return line + shift;
}

function toApiCallSite(hit: CallSiteHit): ApiCallSite {
  return {
    file: hit.file, line: hit.line, column: hit.column,
    ...(hit.callerQualifiedName || hit.callerName ? { caller: hit.callerQualifiedName ?? hit.callerName ?? null } : {}),
    callText: hit.callText,
    ...(hit.argsText !== undefined ? { argsText: hit.argsText } : {}),
    ...(hit.member ? { member: hit.member } : {}),
    ...(hit.isNew ? { isNew: true } : {}),
  };
}

/**
 * Score call sites by their position in the resolved call graph: a caller with
 * many transitive callers (and many direct callers) is more likely to turn a
 * signature change into a real breakage than an isolated leaf call.
 */
function directBreakProbability(change: ApiChange): { p: Rational; reason: string } {
  switch (change.kind) {
    case 'api-removed':
      return { p: rat(9n, 10n), reason: 'api-removed direct break P=9/10' };
    case 'api-renamed':
      return { p: rat(3n, 4n), reason: 'api-renamed direct break P=3/4' };
    case 'type-changed':
      return { p: rat(3n, 5n), reason: 'type-changed direct break P=3/5' };
    case 'signature-changed': {
      if (change.breaking) {
        const p = change.removedParams.length ? rat(4n, 5n) : rat(7n, 10n);
        return { p, reason: `breaking signature change P=${p.num}/${p.den}` };
      }
      const requiredAdded = change.addedParams.some((p) => p.required);
      const p = requiredAdded ? rat(3n, 5n) : rat(1n, 4n);
      return { p, reason: `non-breaking signature change P=${p.num}/${p.den}` };
    }
    default:
      return { p: rat(1n, 2n), reason: 'generic API change P=1/2' };
  }
}

function callSiteImpactRanking(
  index: CodeIndex,
  hits: readonly CallSiteHit[],
  direct: Rational = rat(1n, 2n),
): Map<CallSiteHit, { score: number; transitive: number; centrality: number; reason: string; probability: Rational; probabilityReason: string }> {
  const incoming = new Map<string, Set<string>>();
  const outgoing = new Map<string, Set<string>>();
  for (const ref of ((index as any).refs || []) as Array<Record<string, any>>) {
    if (!ref?.isCall || !ref.targetId) continue;
    const from = String(ref.callerId ?? `module:${ref.file}`);
    const to = String(ref.targetId);
    let inc = incoming.get(to);
    if (!inc) { inc = new Set(); incoming.set(to, inc); }
    inc.add(from);
    let out = outgoing.get(from);
    if (!out) { out = new Set(); outgoing.set(from, out); }
    out.add(to);
  }
  const result = new Map<CallSiteHit, { score: number; transitive: number; centrality: number; reason: string; probability: Rational; probabilityReason: string }>();
  const ancestorCache = new Map<string, { seen: Map<string, number>; transitive: number; centrality: number; outDegree: number; oddProduct: bigint; shift: number; ancestors: number }>();
  for (const hit of hits) {
    const key = hit.callerId || `module:${hit.file}`;
    let cachedAncestors = ancestorCache.get(key);
    if (!cachedAncestors) {
      const seen = new Map<string, number>([[key, 0]]);
      const queue: Array<{ id: string; depth: number }> = [{ id: key, depth: 0 }];
      let head = 0;
      let transitive = 0;
      while (head < queue.length && transitive < 200) {
        const cur = queue[head++]!;
        if (cur.depth >= 6) continue;
        for (const parent of incoming.get(cur.id) ?? []) {
          if (seen.has(parent)) continue;
          seen.set(parent, cur.depth + 1);
          transitive += 1;
          queue.push({ id: parent, depth: cur.depth + 1 });
        }
      }
      let oddProduct = 1n;
      let shift = 0;
      let ancestors = 0;
      for (const [id, depth] of seen) {
        if (id === key || depth <= 0) continue;
        ancestors += 1;
        const d = Math.min(depth, 16);
        oddProduct *= (1n << BigInt(d)) - 1n;
        shift += d;
      }
      cachedAncestors = {
        seen, transitive,
        centrality: incoming.get(key)?.size ?? 0,
        outDegree: outgoing.get(key)?.size ?? 0,
        oddProduct, shift, ancestors,
      };
      ancestorCache.set(key, cachedAncestors);
    }
    const { transitive, centrality, outDegree, oddProduct, shift, ancestors } = cachedAncestors;
    const score = transitive * 4 + centrality * 2 + outDegree + (hit.callerName ? 1 : 0);
    const survive = shift === 0 ? rat(1n, 1n) : rat(oddProduct, 1n << BigInt(shift));
    const transitiveProb = subR(rat(1n, 1n), survive);
    const combined = subR(rat(1n, 1n), mulR(subR(rat(1n, 1n), direct), subR(rat(1n, 1n), transitiveProb)));
    const probability = combined.num < 0n ? rat(0n, 1n) : combined.num > combined.den ? rat(1n, 1n) : combined;
    result.set(hit, {
      score,
      transitive,
      centrality,
      reason: `transitive callers=${transitive}, direct callers=${centrality}, outgoing calls=${outDegree}`,
      probability,
      probabilityReason: `direct ${formatRational(direct, 4)} noisy-or transitive ${formatRational(transitiveProb, 4)} over ${plural(ancestors, 'ancestor')}`,
    });
  }
  return result;
}

/**
 * Compare the repository's pre-edit source with the post-op source for every
 * modified file, and collect repository call sites for changed API symbols.
 */
export function analyzeApiImpact(ops: readonly Op[], opts: Opts = {}): ApiImpactReport {
  const rootRaw = opts.root ?? opts.projectRoot;
  const warnings: string[] = [];
  if (!rootRaw) {
    return { root: '', changes: [], callSiteCount: 0, warnings, indexReady: false, editedFiles: [] };
  }
  const root = resolve(String(rootRaw));
  const edits = new Map<string, EditedFile>();
  const editChains = new Map<string, EditChain>();
  const created = new Set<string>();
  // Ops on the same path compose: analyse the cumulative post-image, not each
  // op in isolation against the original bytes.
  const current = new Map<string, string>();
  const overrideText = (key: string): string | undefined => {
    const overrideMap = (opts as Record<string, unknown>).preEditTexts;
    let override: unknown;
    if (overrideMap instanceof Map) override = overrideMap.get(key);
    else if (overrideMap && typeof overrideMap === 'object') override = (overrideMap as Record<string, unknown>)[key];
    return typeof override === 'string' ? override : undefined;
  };
  for (const op of ops || []) {
    const key = op.kind === 'move' ? '' : normalizePath(String(op.path ?? ''));
    if (key && op.kind === 'add') {
      current.set(key, String(op.content ?? ''));
      created.add(key);
      continue;
    }
    if (key && created.has(key)) {
      if (op.kind === 'write') current.set(key, String(op.content ?? ''));
      else if (op.kind === 'update') {
        const applied = applyOpsToText(current.get(key) ?? '', [op], opts);
        if (applied.ok) current.set(key, applied.text);
        else warnings.push(`API impact skipped ${key}: the hunk does not apply to the composed current text (${applied.reason})`);
      }
      continue;
    }
    if (key && op.kind === 'write' && !current.has(key)
      && overrideText(key) === undefined && !existsSync(resolve(root, key))) {
      current.set(key, String(op.content ?? ''));
      created.add(key);
      continue;
    }
    const ed = editedFileFor(op, root, opts, key ? current.get(key) : undefined, warnings);
    if (!ed || ed.oldText === ed.newText) {
      if (key && op.kind === 'update' && current.has(key)) {
        const applied = applyOpsToText(current.get(key) ?? '', [op], opts);
        if (applied.ok) current.set(key, applied.text);
        else if (!warnings.some((w) => w.includes(key))) {
          warnings.push(`API impact skipped ${key}: the hunk does not apply to the composed current text (${applied.reason})`);
        }
      }
      continue;
    }
    current.set(ed.path, ed.newText);
    const prior = edits.get(ed.path);
    const chain = editChains.get(ed.path) ?? new EditChain();
    chain.append(ed.oldRanges);
    editChains.set(ed.path, chain);
    edits.set(ed.path, prior
      ? {
        ...ed,
        oldText: prior.oldText,
        oldRanges: chain.oldRanges,
        wholeFile: prior.wholeFile || ed.wholeFile,
        ...(ed.changedOldLines ? { changedOldLines: ed.changedOldLines } : prior.changedOldLines ? { changedOldLines: prior.changedOldLines } : {}),
      }
      : { ...ed, oldRanges: chain.oldRanges });
  }
  const editedFiles = [...edits.keys()].sort();
  if (!edits.size) {
    return { root, changes: [], callSiteCount: 0, warnings, indexReady: false, editedFiles };
  }
  const changes: ApiChange[] = [];
  const pendingSites: Array<{ change: ApiChange; file: string; name: string; key: string }> = [];
  for (const ed of edits.values()) {
    const oldAnalysis = parseSourceFile(ed.path, ed.oldText);
    const newAnalysis = parseSourceFile(ed.path, ed.newText);
    if (!oldAnalysis || !newAnalysis) continue;
    const oldApi = apiGroups(oldAnalysis);
    const newApi = apiGroups(newAnalysis);
    const oldOnly: Array<[string, ApiGroup]> = [];
    const newOnly: Array<[string, ApiGroup]> = [];

    const pushChange = (change: ApiChange, group?: ApiGroup): void => {
      changes.push(change);
      if (group && change.syncRecommended) {
        pendingSites.push({ change, file: ed.path, name: group.name, key: group.key });
      }
    };

    for (const [key, oldGroup] of oldApi) {
      const newGroup = newApi.get(key);
      if (!newGroup) {
        oldOnly.push([key, oldGroup]);
        continue;
      }
      if (oldGroup.kind !== newGroup.kind) {
        pushChange({
          kind: 'type-changed', file: ed.path, symbol: key, line: oldGroup.primary.line, column: oldGroup.primary.column,
          oldSignatureText: signatureText(oldGroup.primary), newSignatureText: signatureText(newGroup.primary),
          details: [`declaration kind changed: ${oldGroup.kind} → ${newGroup.kind}`],
          addedParams: [], removedParams: [], changedParams: [], breaking: true, syncRecommended: true, callSites: [],
        }, oldGroup);
        continue;
      }
      if (CALLABLE_KINDS.has(oldGroup.kind)) {
        const delta = compareSignatures(oldGroup.primary, newGroup.primary);
        if (!delta.details.length) continue;
        pushChange({
          kind: 'signature-changed',
          file: ed.path,
          symbol: key,
          line: newGroup.primary.line,
          column: newGroup.primary.column,
          oldSignatureText: signatureText(oldGroup.primary),
          newSignatureText: signatureText(newGroup.primary),
          details: delta.details,
          addedParams: delta.addedParams,
          removedParams: delta.removedParams,
          changedParams: delta.changedParams,
          ...(delta.returnTypeChanged ? { returnTypeChanged: delta.returnTypeChanged } : {}),
          breaking: delta.breaking,
          syncRecommended: true,
          callSites: [],
        }, oldGroup);
        continue;
      }
      // interface/type/class shape changes: compare exported signature text heuristically
      const before = oldGroup.primary.declaredType ?? oldGroup.primary.note ?? '';
      const after = newGroup.primary.declaredType ?? newGroup.primary.note ?? '';
      if (before !== after) {
        pushChange({
          kind: 'type-changed', file: ed.path, symbol: key, line: newGroup.primary.line, column: newGroup.primary.column,
          oldSignatureText: signatureText(oldGroup.primary), newSignatureText: signatureText(newGroup.primary),
          details: [`${oldGroup.kind} \`${oldGroup.name}\` shape changed`],
          addedParams: [], removedParams: [], changedParams: [], breaking: true, syncRecommended: false, callSites: [],
        });
      }
    }
    for (const [key, group] of newApi) {
      if (!oldApi.has(key)) newOnly.push([key, group]);
    }
    // Conservative rename detection: one removed callable/class and one added
    // callable/class with the same kind and containing parent in this file.
    const usedNew = new Set<string>();
    const renamedOld = new Set<string>();
    const newOnlyByParent = new Map<string, Array<[string, ApiGroup]>>();
    for (const entry of newOnly) {
      const [, group] = entry;
      const pkey = `${group.kind}\u0000${group.parent ?? ''}`;
      const bucket = newOnlyByParent.get(pkey);
      if (bucket) bucket.push(entry);
      else newOnlyByParent.set(pkey, [entry]);
    }
    for (const [oldKey, oldGroup] of oldOnly) {
      if (created.has(ed.path)) continue;
      if (!CALLABLE_KINDS.has(oldGroup.kind) && oldGroup.kind !== 'class') continue;
      const pool = newOnlyByParent.get(`${oldGroup.kind}\u0000${oldGroup.parent ?? ''}`) ?? [];
      const renameCandidates = pool.filter(([newKey, g]) =>
        !usedNew.has(newKey) && Math.abs(g.primary.line - oldGroup.primary.line) <= 5);
      if (renameCandidates.length === 1) {
        const [newKey, newGroup] = renameCandidates[0]!;
        usedNew.add(newKey);
        renamedOld.add(oldKey);
        pushChange({
          kind: 'api-renamed', file: ed.path, symbol: oldKey, newSymbol: newKey,
          line: newGroup.primary.line, column: newGroup.primary.column,
          oldSignatureText: signatureText(oldGroup.primary), newSignatureText: signatureText(newGroup.primary),
          details: [`renamed \`${oldGroup.name}\` → \`${newGroup.name}\``],
          addedParams: [], removedParams: [], changedParams: [], breaking: true, syncRecommended: true, callSites: [],
        }, oldGroup);
      }
    }
    for (const [oldKey, oldGroup] of oldOnly) {
      if (created.has(ed.path)) continue;
      if (!CALLABLE_KINDS.has(oldGroup.kind) && oldGroup.kind !== 'class') continue;
      if (renamedOld.has(oldKey)) continue;
      pushChange({
        kind: 'api-removed', file: ed.path, symbol: oldKey, line: oldGroup.primary.line, column: oldGroup.primary.column,
        oldSignatureText: signatureText(oldGroup.primary),
        details: [`removed ${oldGroup.kind} \`${oldGroup.name}\``],
        addedParams: [], removedParams: [], changedParams: [], breaking: true, syncRecommended: true, callSites: [],
      }, oldGroup);
    }
    // New-only symbols need no call-site sync yet; they can have call sites
    // elsewhere only if another op already added them, which is not this turn's
    // responsibility.
  }
  // Only pay for a repository index when a real API change was found.
  let indexReady = false;
  if (pendingSites.length) {
    try {
      const index: CodeIndex = buildCodeIndex(root, opts);
      indexReady = true;
      for (const pending of pendingSites) {
        const hits = findCallSitesForDeclaration(index, pending.file, pending.name, pending.key)
          .filter((h) => !isCallSiteEdited(h.file, h.line, edits));
        const direct = directBreakProbability(pending.change);
        const ranked = callSiteImpactRanking(index, hits, direct.p);
        pending.change.callSites = hits.map((hit) => {
          const impact = ranked.get(hit);
          return {
            ...toApiCallSite(hit),
            line: shiftedLine(hit.file, hit.line, edits),
            ...(impact ? {
              impactScore: impact.score,
              transitiveCallers: impact.transitive,
              centrality: impact.centrality,
              rankReason: impact.reason,
              impactProbability: `${impact.probability.num}/${impact.probability.den}`,
              impactProbabilityDecimal: Number(formatRational(impact.probability, 6)),
              probabilityReason: `${direct.reason}; ${impact.probabilityReason}`,
            } : {}),
          };
        }).sort((a, b) => (b.impactScore ?? 0) - (a.impactScore ?? 0)
          || cmpString(a.file, b.file) || a.line - b.line || a.column - b.column);
      }
    } catch (err) {
      warnings.push(`API impact: symbolic index could not be built (${(err as Error).message})`);
    }
  }
  changes.sort((a, b) => (a.file === b.file ? a.line - b.line : cmpString(a.file, b.file)));
  const callSiteCount = changes.reduce((sum, c) => sum + c.callSites.length, 0);
  return { root, changes, callSiteCount, warnings, indexReady, editedFiles };
}

export function apiChangesNeedingAttention(report: ApiImpactReport): ApiChange[] {
  return report.changes.filter((c) => c.syncRecommended && c.callSites.length > 0);
}

export interface ApiImpactSignal {
  kind: string;
  shape: 'breaking' | 'compatible';
  candidates: string;
}

/** Quantized, path/symbol-free observation for metrics and learning. */
export function apiImpactSignal(report: ApiImpactReport): ApiImpactSignal {
  const attention = apiChangesNeedingAttention(report);
  const kinds = [...new Set(attention.map((c) => String(c.kind || '').toLowerCase()).filter(Boolean))];
  const kindRaw = kinds.length === 0 ? 'none' : kinds.length === 1 ? kinds[0]! : 'mixed';
  const kind = kindRaw.replace(/[^a-z0-9_-]+/g, '_').slice(0, 32) || 'other';
  const shape = attention.some((c) => c.breaking) ? 'breaking' : 'compatible';
  const n = Math.max(0, Math.floor(Number(report.callSiteCount) || 0));
  const candidates = n === 0 ? '0' : n === 1 ? '1' : n <= 3 ? '2_3' : n <= 10 ? '4_10' : '11plus';
  return { kind, shape, candidates };
}

function siteLabel(s: ApiCallSite): string {
  return `${s.file}:${s.line}:${s.column}`;
}

/** Compact natural-language note for warnings / text replies. */
export function describeApiImpact(report: ApiImpactReport, limit = 3): string {
  const interesting = apiChangesNeedingAttention(report);
  if (!interesting.length) return '';
  const parts: string[] = [];
  for (const c of interesting.slice(0, limit)) {
    const sites = c.callSites.slice(0, 3).map(siteLabel).join(', ');
    const more = c.callSites.length > 3 ? `, +${c.callSites.length - 3} more` : '';
    const arrow = c.newSymbol ? ` → \`${c.newSymbol}\`` : '';
    parts.push(`${c.kind} \`${c.symbol}\`${arrow} in \`${c.file}\`: ${c.details.join('; ')} — ${plural(c.callSites.length, 'call site')} (${sites}${more})`);
  }
  if (interesting.length > limit) parts.push(`+${interesting.length - limit} more ${interesting.length - limit === 1 ? 'API change' : 'API changes'}`);
  return parts.join(' | ');
}

/** Build the question shown through the harness question tool. */
export function buildApiImpactQuestion(
  report: ApiImpactReport,
  opts: { forcedSyncCount?: number } = {},
): Question | null {
  const interesting = apiChangesNeedingAttention(report);
  if (!interesting.length) return null;
  const totalSites = interesting.reduce((sum, c) => sum + c.callSites.length, 0);
  const forcedSyncCount = Math.max(0, Number(opts.forcedSyncCount) || 0);
  const lines: string[] = [];
  for (const c of interesting.slice(0, 4)) {
    const arrow = c.newSymbol ? ` → \`${c.newSymbol}\`` : '';
    lines.push(`- \`${c.symbol}\`${arrow} in \`${c.file}:${c.line}\`: ${c.details.join('; ')}`);
    const sites = c.callSites.slice(0, 4).map((s) => `${s.file}:${s.line}`).join(', ');
    const more = c.callSites.length > 4 ? `, +${c.callSites.length - 4} more` : '';
    lines.push(`  Call sites: ${sites}${more}`);
  }
  if (interesting.length > 4) lines.push(`- …and ${interesting.length - 4} more ${interesting.length - 4 === 1 ? 'API change' : 'API changes'}`);
  if (forcedSyncCount > 0) {
    lines.push(`${plural(forcedSyncCount, 'call-site edit')} are uniquely forced by the signature change (for example, removed trailing parameters).`);
  }
  const question = [
    `This change alters ${plural(interesting.length, 'API declaration')} with ${plural(totalSites, 'existing call site')} in the repository:`,
    ...lines,
    forcedSyncCount > 0
      ? `Call sites are not updated automatically (arguments are not invented). Apply the change with the ${plural(forcedSyncCount, 'forced call-site edit')}, apply the change only, or cancel?`
      : 'Call sites are not updated automatically (arguments are not invented). Apply the diff without syncing call sites, or cancel to update them first?',
  ].join('\n');
  const options = forcedSyncCount > 0
    ? [
      {
        label: `Apply change + update ${forcedSyncCount} forced call site${forcedSyncCount === 1 ? '' : 's'}`,
        description: 'apply this diff and the uniquely determined call-site edits',
        value: { apply: true, syncForced: true },
      },
      { label: 'Apply change only', description: 'apply this diff and leave the listed call sites unchanged', value: { apply: true } },
      { label: 'Cancel', description: 'apply nothing; update the call sites first', value: { apply: false } },
    ]
    : [
      { label: 'Apply change only', description: 'apply this diff and leave the listed call sites unchanged', value: { apply: true } },
      { label: 'Cancel', description: 'apply nothing; update the call sites first', value: { apply: false } },
    ];
  return {
    kind: 'confirm',
    header: 'API change',
    question,
    options,
    multiple: false,
  };
}
