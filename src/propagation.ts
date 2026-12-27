// M0: offline signature-change propagation over mined commits.
//
// For a before/after pair we reuse the symbolic API-impact analysis to find
// signature changes and the call sites that resolve to them in the before
// state, then classify each site:
//   * forced            — an edit is uniquely determined (for example removing
//                         trailing surplus arguments after parameters were
//                         deleted); derived and applied offline;
//   * hypothesis        — a plausible edit/obligation is derived but needs an
//                         oracle (typecheck/language server) before trust;
//   * requires-decision — the signature alone does not determine a value or
//                         migration; emit a named constraint and options, never
//                         invent an edit.
//
// The harness also mines git commit pairs, applies forced changes to the before
// snapshot, compares against the actual after snapshot for exact-match and site
// coverage metrics, and treats a typecheck as an optional bounded certificate
// gate. When the oracle is not run or over budget the result says so with an
// unknown claim instead of claiming zero regressions.

import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, relative, resolve } from 'node:path';
import { analyzeApiImpact, type ApiChange, type ApiCallSite } from './api-impact.js';
import { buildCodeIndex, findCallSitesForDeclaration } from './code-intel.js';
import {
  derived, observed, unknown, isPass, type Claim, type EvidenceRef,
} from './claim.js';
import type { Change, Hunk, Op, Opts } from './types.js';

export type PropagationClass = 'forced' | 'hypothesis' | 'requires-decision';

export interface ParamSpec {
  name: string;
  type?: string;
  optional: boolean;
  rest: boolean;
  hasDefault: boolean;
  defaultText?: string;
  index: number;
}

export interface ForcedEditCandidate {
  file: string;
  line: number;
  column: number;
  /** Kind of textual edit; offline appliance knows how to apply each. */
  kind: 'replace-args' | 'replace-callee';
  oldText: string;
  newText: string;
  reason: string;
}

export interface PropagationConstraint {
  kind: string;
  detail: string;
  options: string[];
  evidence: EvidenceRef[];
}

export interface PropagationSite {
  changeKind: ApiChange['kind'];
  changeFile: string;
  changeSymbol: string;
  newSymbol?: string;
  file: string;
  line: number;
  column: number;
  symbol: string;
  caller?: string | null;
  callText: string;
  argsText?: string;
  classification: PropagationClass;
  /** The classification is itself a claim with evidence and dependency keys. */
  claim: Claim<{ classification: PropagationClass; reason: string }>;
  candidate?: ForcedEditCandidate;
  constraint?: PropagationConstraint;
  oracleRequired: boolean;
  oracleStatus: 'not-run' | 'passed' | 'failed' | 'unknown';
  reason: string;
  evidence: EvidenceRef[];
}

export interface PropPairReport {
  changes: ApiChange[];
  sites: PropagationSite[];
  siteCoverage: number;
  forcedCount: number;
  hypothesisCount: number;
  requiresDecisionCount: number;
  warnings: string[];
  indexReady: boolean;
}

export interface OfflineCommitResult {
  commit: string;
  parent: string;
  subject: string;
  changes: number;
  sites: number;
  forced: number;
  hypothesis: number;
  requiresDecision: number;
  /** Applied forced edits that match the actual after-commit bytes. */
  exactMatches: number;
  /** Forced candidates that differ from the after-commit bytes. */
  mismatches: number;
  exactMatchRate: number | null;
  siteCoverage: number;
  typecheck: {
    status: 'passed' | 'failed' | 'not-run' | 'unknown';
    regressions: number | null;
    claim: Claim<{ regressions: number | null }>;
    detail: string;
  };
}

export interface OfflineReport {
  root: string;
  commits: OfflineCommitResult[];
  totals: {
    commits: number;
    changes: number;
    sites: number;
    forced: number;
    hypothesis: number;
    requiresDecision: number;
    exactMatches: number;
    mismatches: number;
    exactMatchRate: number | null;
    typecheckRegressions: number | null;
  };
  warnings: string[];
}

const sha256 = (value: unknown): string => createHash('sha256').update(String(value ?? '')).digest('hex');
const normPath = (path: unknown): string => String(path ?? '').replace(/\\/g, '/').replace(/^\.\//, '');

function copyFiles(root: string, files: Record<string, string>): void {
  for (const [path, content] of Object.entries(files)) {
    const abs = resolve(root, path);
    const rel = relative(root, abs);
    if (!rel || rel.startsWith('..')) continue;
    mkdirSync(dirname(abs), { recursive: true });
    writeFileSync(abs, content);
  }
}

/* ------------------------- signature / call parsing ------------------------- */

function splitTopLevel(text: string, sep = ','): Array<{ text: string; start: number; end: number }> {
  const out: Array<{ text: string; start: number; end: number }> = [];
  let depthParen = 0;
  let depthBracket = 0;
  let depthBrace = 0;
  let depthAngle = 0;
  let quote: string | null = null;
  let start = 0;
  const push = (end: number): void => {
    const raw = text.slice(start, end);
    const lead = raw.length - raw.trimStart().length;
    const trimmed = raw.trim();
    if (trimmed) out.push({ text: trimmed, start: start + lead, end: start + lead + trimmed.length });
  };
  for (let i = 0; i < text.length; i += 1) {
    const c = text[i]!;
    if (quote) {
      if (c === '\\') { i += 1; continue; }
      if (c === quote) quote = null;
      continue;
    }
    if (c === '"' || c === "'" || c === '`') { quote = c; continue; }
    if (c === '(') depthParen += 1;
    else if (c === ')') depthParen = Math.max(0, depthParen - 1);
    else if (c === '[') depthBracket += 1;
    else if (c === ']') depthBracket = Math.max(0, depthBracket - 1);
    else if (c === '{') depthBrace += 1;
    else if (c === '}') depthBrace = Math.max(0, depthBrace - 1);
    else if (c === '<') depthAngle += 1;
    else if (c === '>') depthAngle = Math.max(0, depthAngle - 1);
    else if (c === sep && depthParen === 0 && depthBracket === 0 && depthBrace === 0 && depthAngle === 0) {
      push(i);
      start = i + 1;
    }
  }
  push(text.length);
  return out;
}

function matchingParen(text: string, open: number): number {
  let depth = 0;
  let quote: string | null = null;
  for (let i = open; i < text.length; i += 1) {
    const c = text[i]!;
    if (quote) {
      if (c === '\\') { i += 1; continue; }
      if (c === quote) quote = null;
      continue;
    }
    if (c === '"' || c === "'" || c === '`') { quote = c; continue; }
    if (c === '(') depth += 1;
    else if (c === ')') {
      depth -= 1;
      if (depth === 0) return i;
    }
  }
  return -1;
}

/** Parse parameters from a signature text such as `add(a: number, b = 1)`. */
export function parseSignatureParams(signatureText: string): ParamSpec[] {
  const text = String(signatureText ?? '');
  const open = text.indexOf('(');
  if (open < 0) return [];
  const close = matchingParen(text, open);
  const body = text.slice(open + 1, close >= 0 ? close : text.length);
  return splitTopLevel(body, ',').map((part, index) => {
    let raw = part.text.trim();
    let rest = false;
    if (raw.startsWith('...')) { rest = true; raw = raw.slice(3).trim(); }
    let optional = false;
    let hasDefault = false;
    let defaultText: string | undefined;
    const eq = splitTopLevel(raw, '=');
    if (eq.length > 1) {
      hasDefault = true;
      defaultText = raw.slice(eq[0]!.end).replace(/^\s*=\s*/, '').trim();
      raw = raw.slice(0, eq[0]!.end).trim();
    }
    // A top-level `:` separates the name from the type.
    const colonParts = splitTopLevel(raw, ':');
    let namePart = colonParts[0]?.text ?? raw;
    const type = colonParts.length > 1 ? raw.slice(colonParts[0]!.end).replace(/^\s*:\s*/, '').trim() : undefined;
    if (namePart.endsWith('?')) { optional = true; namePart = namePart.slice(0, -1).trim(); }
    if (!namePart) namePart = `arg${index + 1}`;
    return {
      name: namePart,
      ...(type ? { type } : {}),
      optional,
      rest,
      hasDefault,
      ...(defaultText !== undefined ? { defaultText } : {}),
      index,
    };
  });
}

export interface ParsedCallArgs {
  args: string[];
  spans: Array<{ start: number; end: number }>;
  hasSpread: boolean;
  truncated: boolean;
}

/** Parse an argument list (callArgsText shape) with top-level spans. */
export function parseCallArgs(argsText: unknown): ParsedCallArgs {
  const text = String(argsText ?? '');
  const truncated = /\.\.\.\s*$/.test(text) && text.length >= 120;
  if (!text.trim()) return { args: [], spans: [], hasSpread: false, truncated };
  const spans = splitTopLevel(text, ',').map((p) => ({ start: p.start, end: p.end }));
  const args = splitTopLevel(text, ',').map((p) => p.text);
  const hasSpread = args.some((a) => a.trim().startsWith('...'));
  return { args, spans, hasSpread, truncated };
}

/* ------------------------------ classification ----------------------------- */

function siteEvidence(change: ApiChange, hit: ApiCallSite): EvidenceRef[] {
  return [
    {
      kind: 'call-site',
      id: `${hit.file}:${hit.line}:${hit.column}`,
      note: `call ${change.symbol}${hit.argsText !== undefined ? `(${hit.argsText})` : '(...)'}`,
    },
    {
      kind: 'signature-change',
      id: `${change.file}:${change.symbol}`,
      digest: sha256(`${change.oldSignatureText}->${change.newSignatureText ?? ''}`),
      note: `${change.kind}: ${change.details.join('; ')}`,
    },
  ];
}

function siteClaim(
  change: ApiChange,
  hit: ApiCallSite,
  classification: PropagationClass,
  reason: string,
  evidence: EvidenceRef[],
): Claim<{ classification: PropagationClass; reason: string }> {
  return derived(
    { classification, reason },
    evidence,
    {
      assumes: [
        `file:${normPath(change.file)}`,
        `symbol:${change.symbol}`,
        `call:${normPath(hit.file)}:${hit.line}:${hit.column}`,
      ],
      about: [`call:${normPath(hit.file)}:${hit.line}:${hit.column}`, `symbol:${change.symbol}`],
    },
  );
}

function lineReplacement(
  hit: ApiCallSite,
  kind: 'replace-args' | 'replace-callee',
  newText: string,
  reason: string,
): ForcedEditCandidate | undefined {
  const callText = String(hit.callText ?? '');
  if (!callText) return undefined;
  return {
    file: normPath(hit.file),
    line: hit.line,
    column: hit.column,
    kind,
    oldText: callText,
    newText,
    reason,
  };
}

function replaceCallArgsInLine(
  hit: ApiCallSite,
  oldArgs: string,
  newArgs: string,
  nameHint = '',
): string | null {
  const line = String(hit.callText ?? '');
  if (!line) return null;
  // Prefer the known change symbol: callText from the index may be trimmed and
  // its column may still refer to the untrimmed file line, so the character at
  // column-1 is not reliably the callee token.
  const colIndex = Math.max(0, Number(hit.column) - 1);
  const atToken = /^[A-Za-z_$][\w$]*/.exec(line.slice(colIndex))?.[0] ?? '';
  const memberName = hit.member ? hit.member.slice(hit.member.lastIndexOf('.') + 1) : '';
  const names = [...new Set([nameHint, memberName, atToken].filter(Boolean))];
  let at = -1;
  let candidates: number[] = [];
  for (const name of names) {
    const tokenRe = new RegExp(`\\b${name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'g');
    const list: number[] = [];
    let m: RegExpExecArray | null;
    while ((m = tokenRe.exec(line))) list.push(m.index);
    if (!list.length) continue;
    if (list.length === 1) { at = list[0]!; candidates = list; break; }
    if (list.includes(colIndex)) { at = colIndex; candidates = list; break; }
    candidates = list;
  }
  if (at < 0 && candidates.length === 1) at = candidates[0]!;
  if (at < 0) return null;
  const open = line.indexOf('(', at);
  if (open < 0) return null;
  const close = matchingParen(line, open);
  if (close < 0) return null;
  const inside = line.slice(open + 1, close);
  if (inside.trim() !== oldArgs.trim()) return null;
  return `${line.slice(0, open + 1)}${newArgs}${line.slice(close)}`;
}

/**
 * Classify one call site against one API change. Pure and deterministic; the
 * caller can supply parsed old/new parameters to avoid re-parsing signatures.
 */
export function classifyCallSite(
  change: ApiChange,
  hit: ApiCallSite,
  oldParams: ParamSpec[] = parseSignatureParams(change.oldSignatureText),
  newParams: ParamSpec[] = change.newSignatureText ? parseSignatureParams(change.newSignatureText) : [],
): PropagationSite {
  const evidence = siteEvidence(change, hit);
  const base = {
    changeKind: change.kind,
    changeFile: normPath(change.file),
    changeSymbol: change.symbol,
    ...(change.newSymbol ? { newSymbol: change.newSymbol } : {}),
    file: normPath(hit.file),
    line: hit.line,
    column: hit.column,
    symbol: change.symbol,
    ...(hit.caller ? { caller: hit.caller } : {}),
    callText: hit.callText,
    ...(hit.argsText !== undefined ? { argsText: hit.argsText } : {}),
    oracleRequired: false,
    oracleStatus: 'not-run' as const,
    evidence,
  };
  const result = (
    classification: PropagationClass,
    reason: string,
    extra: Partial<PropagationSite> = {},
  ): PropagationSite => ({
    ...base,
    classification,
    claim: siteClaim(change, hit, classification, reason, evidence),
    reason,
    ...extra,
  });

  if (change.kind === 'api-removed') {
    return result('requires-decision', 'the target API was removed; migration is not uniquely determined by the signature', {
      constraint: {
        kind: 'removed-api',
        detail: `${change.symbol} was removed; call at ${normPath(hit.file)}:${hit.line} has no target in the after state`,
        options: ['replace the call with the replacement API', 'remove the call', 'revert the API removal'],
        evidence,
      },
    });
  }

  if (change.kind === 'api-renamed') {
    if (!change.newSymbol) {
      return result('requires-decision', 'API rename has no new symbol', {
        constraint: { kind: 'rename-unknown', detail: 'rename target is not known', options: ['update the call manually', 'revert the rename'], evidence },
      });
    }
    const line = String(hit.callText ?? '');
    const oldName = change.symbol;
    const newName = change.newSymbol;
    const tokenRe = new RegExp(`\\b${oldName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'g');
    const matches = [...line.matchAll(tokenRe)];
    const colIndex = Math.max(0, Number(hit.column) - 1);
    const chosen = matches.find((m) => m.index === colIndex) ?? (matches.length === 1 ? matches[0] : undefined);
    if (!chosen) {
      return result('requires-decision', 'cannot uniquely locate the renamed callee in the call line', {
        constraint: { kind: 'rename-site-ambiguous', detail: `caller line at ${hit.file}:${hit.line} does not expose one ${oldName} token`, options: ['rename the callee manually', 'revert the rename'], evidence },
      });
    }
    const newLine = `${line.slice(0, chosen.index)}${newName}${line.slice(chosen.index! + oldName.length)}`;
    return result('hypothesis', 'rename detection is conservative, not compiler-proven; candidate callee replacement needs oracle verification', {
      oracleRequired: true,
      candidate: lineReplacement(hit, 'replace-callee', newLine, `rename ${oldName} -> ${newName}`),
      constraint: {
        kind: 'verify-renamed-call',
        detail: `verify that the call at ${hit.file}:${hit.line} resolves to ${newName} and compiles`,
        options: ['accept candidate after typecheck', 'update call manually', 'revert rename'],
        evidence,
      },
    });
  }

  if (change.kind === 'type-changed') {
    return result('hypothesis', 'type/shape change may invalidate this call; a type oracle must check compatibility before any edit', {
      oracleRequired: true,
      constraint: {
        kind: 'verify-type-compatibility',
        detail: `verify the call at ${hit.file}:${hit.line} against the changed type of ${change.symbol}`,
        options: ['run type oracle and adapt the call', 'leave call unchanged if compatible', 'revert type change'],
        evidence,
      },
    });
  }

  // signature-changed
  const args = parseCallArgs(hit.argsText);
  if (args.truncated) {
    return result('requires-decision', 'the call argument list was truncated by the index boundary; an edit could not be derived exactly', {
      constraint: {
        kind: 'argument-list-truncated',
        detail: `call at ${hit.file}:${hit.line} has an argument list longer than the parser excerpt`,
        options: ['read the call site and update it manually', 'increase the index excerpt and rerun'],
        evidence,
      },
    });
  }
  if (args.hasSpread) {
    return result('requires-decision', 'spread arguments make exact arity adjustment undecidable from the call text', {
      constraint: {
        kind: 'spread-args',
        detail: `call at ${hit.file}:${hit.line} uses spread arguments; the new signature requires ${newParams.length} parameter(s)`,
        options: ['inspect the runtime argument list and update manually', 'revert the signature change'],
        evidence,
      },
    });
  }
  const oldNames = oldParams.map((p) => p.name);
  const newNames = newParams.map((p) => p.name);
  const removed = change.removedParams || [];
  const added = change.addedParams || [];

  // Removing trailing parameters: the new parameter list is a prefix of the
  // old one (same names/types/options), and the call has surplus trailing args.
  const prefixSame = newNames.length <= oldNames.length
    && newNames.every((name, i) => name === oldNames[i])
    && newParams.every((p, i) => (oldParams[i]?.type ?? '') === (p.type ?? '') && !!oldParams[i]?.rest === !!p.rest);
  const removedAreTrailing = removed.length > 0
    && oldNames.slice(newNames.length).join(',') === removed.join(',');
  if (prefixSame && removedAreTrailing && args.args.length > newParams.length) {
    const keep = newParams.length;
    const newArgs = keep <= 0 ? '' : args.args.slice(0, keep).map((a) => a.trim()).join(', ');
    // Reconstruct exactly from the caller's own text prefix to preserve spacing.
    const exactNewArgs = keep <= 0
      ? ''
      : String(hit.argsText ?? '').slice(0, args.spans[keep - 1]!.end).trimEnd();
    const newLine = replaceCallArgsInLine(
      hit,
      String(hit.argsText ?? ''),
      exactNewArgs || newArgs,
      change.symbol.includes('.') ? change.symbol.slice(change.symbol.lastIndexOf('.') + 1) : change.symbol,
    );
    if (newLine === null) {
      return result('requires-decision', 'surplus trailing arguments were found, but the call line could not be edited uniquely', {
        constraint: {
          kind: 'call-line-ambiguous',
          detail: `cannot uniquely locate ${change.symbol}(${hit.argsText ?? ''}) in ${hit.file}:${hit.line}`,
          options: ['remove the trailing arguments manually', 'revert the signature change'],
          evidence,
        },
      });
    }
    return result('forced', `${removed.length} trailing parameter(s) removed; surplus trailing argument(s) are uniquely removable`, {
      candidate: lineReplacement(hit, 'replace-args', newLine, `drop ${args.args.length - keep} trailing argument(s)`),
      oracleRequired: false,
    });
  }

  // Added required parameters: a value is not derivable from the signature, so
  // emit a constraint instead of inventing an argument.
  const addedRequired = added.filter((p) => p.required);
  if (addedRequired.length > 0) {
    return result('requires-decision', `new required parameter(s) ${addedRequired.map((p) => p.name).join(', ')} need a value that the signature does not provide`, {
      constraint: {
        kind: 'new-required-parameter',
        detail: `call at ${hit.file}:${hit.line} needs ${addedRequired.map((p) => p.name).join(', ')} after adding ${addedRequired.length} required parameter(s)`,
        options: [
          `supply value(s) for ${addedRequired.map((p) => p.name).join(', ')} at the call site`,
          'give the new parameter(s) a default/optional value',
          'revert the signature change',
        ],
        evidence,
      },
    });
  }

  // Optional added parameters or pure parameter renames leave positional calls
  // valid; still record the site as a hypothesis needing oracle verification.
  if (added.length > 0 || change.changedParams.length > 0) {
    return result('hypothesis', 'existing call arity still looks compatible, but compatibility with the changed signature requires oracle verification', {
      oracleRequired: true,
      constraint: {
        kind: 'verify-signature-compatibility',
        detail: `verify the call at ${hit.file}:${hit.line} against ${change.newSignatureText ?? change.symbol}`,
        options: ['accept if typecheck passes', 'adapt the call manually', 'revert signature change'],
        evidence,
      },
    });
  }

  return result('hypothesis', 'signature changed without a uniquely derivable call-site edit; oracle verification required', {
    oracleRequired: true,
    constraint: {
      kind: 'verify-signature-compatibility',
      detail: `verify the call at ${hit.file}:${hit.line} against the changed signature`,
      options: ['accept if typecheck passes', 'adapt the call manually', 'revert signature change'],
      evidence,
    },
  });
}

export function classifyApiChangeSites(change: ApiChange): PropagationSite[] {
  const oldParams = parseSignatureParams(change.oldSignatureText);
  const newParams = change.newSignatureText ? parseSignatureParams(change.newSignatureText) : [];
  return change.callSites.map((hit) => classifyCallSite(change, hit, oldParams, newParams));
}

/* --------------------------- offline pair analysis -------------------------- */

/** Analyze one in-memory before/after repository pair. */
export function analyzePropagationPair(
  beforeFiles: Record<string, string>,
  afterFiles: Record<string, string>,
  opts: Opts = {},
): PropPairReport {
  const warnings: string[] = [];
  const temp = mkdtempSync(join(tmpdir(), 'thaum-prop-'));
  try {
    copyFiles(temp, beforeFiles);
    const ops: Op[] = [];
    const changed = new Set([...Object.keys(beforeFiles), ...Object.keys(afterFiles)]);
    for (const path of [...changed].sort()) {
      const before = beforeFiles[path];
      const after = afterFiles[path];
      if (before === after) continue;
      if (before === undefined) { ops.push({ kind: 'add', path, content: after ?? '' }); continue; }
      if (after === undefined) { ops.push({ kind: 'delete', path }); continue; }
      ops.push({ kind: 'write', path, content: after });
    }
    const report = analyzeApiImpact(ops, { ...opts, root: temp, preEditTexts: beforeFiles });
    warnings.push(...report.warnings);
    // analyzeApiImpact excludes edited hunks from its call sites (right for a
    // live pending edit, wrong for offline mining where the after commit often
    // contains the call-site update we are predicting). Re-query the before
    // index for every API change so edited caller files are included too.
    if (report.changes.length) {
      try {
        const index = buildCodeIndex(temp, opts);
        for (const change of report.changes) {
          const name = change.symbol.includes('.') ? change.symbol.slice(change.symbol.lastIndexOf('.') + 1) : change.symbol;
          const hits = findCallSitesForDeclaration(index, change.file, name, change.symbol);
          change.callSites = hits.map((h) => ({
            file: h.file,
            line: h.line,
            column: h.column,
            ...(h.callerQualifiedName || h.callerName
              ? { caller: h.callerQualifiedName ?? h.callerName ?? null }
              : {}),
            callText: h.callText,
            ...(h.argsText !== undefined ? { argsText: h.argsText } : {}),
            ...(h.member ? { member: h.member } : {}),
            ...(h.isNew ? { isNew: true } : {}),
          }));
        }
      } catch (err) {
        warnings.push(`M0 propagation: before-state call-site index failed (${(err as Error).message})`);
      }
    }
    const sites: PropagationSite[] = [];
    for (const change of report.changes) sites.push(...classifyApiChangeSites(change));
    sites.sort((a, b) => (
      a.file === b.file
        ? a.line - b.line || a.column - b.column || a.changeSymbol.localeCompare(b.changeSymbol)
        : a.file.localeCompare(b.file)
    ));
    const siteCoverage = report.changes.reduce((sum, c) => sum + c.callSites.length, 0);
    const forcedCount = sites.filter((s) => s.classification === 'forced').length;
    const hypothesisCount = sites.filter((s) => s.classification === 'hypothesis').length;
    const requiresDecisionCount = sites.filter((s) => s.classification === 'requires-decision').length;
    return {
      changes: report.changes,
      sites,
      siteCoverage,
      forcedCount,
      hypothesisCount,
      requiresDecisionCount,
      warnings,
      indexReady: report.indexReady,
    };
  } finally {
    rmSync(temp, { recursive: true, force: true });
  }
}

/** Apply one candidate edit to a file text; returns null when it no longer matches. */
export function applyPropagationCandidate(
  fileText: string,
  candidate: ForcedEditCandidate,
): string | null {
  const lines = fileText.split('\n');
  const index = candidate.line - 1;
  if (index < 0 || index >= lines.length) return null;
  const current = lines[index]!;
  if (current === candidate.oldText) {
    lines[index] = candidate.newText;
    return lines.join('\n');
  }
  // The symbolic index trims callText. Match the trimmed content and carry the
  // real file line's indentation onto the replacement.
  if (current.trim() === candidate.oldText.trim()) {
    const lead = current.slice(0, current.length - current.trimStart().length);
    lines[index] = `${lead}${candidate.newText.replace(/^[ \t]*/, '')}`;
    return lines.join('\n');
  }
  return null;
}

function oracleTypecheck(
  files: Record<string, string>,
  opts: Opts,
): OfflineCommitResult['typecheck'] {
  const budgetMs = Number(opts.oracleBudgetMs ?? 60_000);
  const root = mkdtempSync(join(tmpdir(), 'thaum-prop-tsc-'));
  try {
    copyFiles(root, files);
    // A minimal tsconfig keeps the gate bounded to the fixture sources.
    if (!files['tsconfig.json']) {
      writeFileSync(join(root, 'tsconfig.json'), JSON.stringify({
        compilerOptions: {
          target: 'ES2020', module: 'ESNext', moduleResolution: 'bundler',
          strict: true, noEmit: true, skipLibCheck: true, allowJs: true,
        },
        include: ['**/*.ts', '**/*.tsx'],
      }, null, 2));
    }
    if (opts.oracle !== 'tsc' && opts.typecheck !== true) {
      return {
        status: 'not-run',
        regressions: null,
        claim: unknown<{ regressions: number | null }>('typecheck oracle not requested (set oracle:"tsc" or typecheck:true)', {
          about: ['oracle:typecheck'],
          assumes: ['dependency:typescript'],
        }),
        detail: 'typecheck oracle not run; regression count is unknown, not zero',
      };
    }
    const tsc = resolve(process.cwd(), 'node_modules', 'typescript', 'bin', 'tsc');
    if (!existsSync(tsc)) {
      return {
        status: 'unknown',
        regressions: null,
        claim: unknown<{ regressions: number | null }>('typescript compiler not found for oracle', {
          about: ['oracle:typecheck'],
          assumes: ['dependency:typescript'],
        }),
        detail: `typescript compiler missing at ${tsc}; regression count is unknown`,
      };
    }
    try {
      execFileSync(process.execPath, [tsc, '--noEmit', '-p', join(root, 'tsconfig.json')], {
        cwd: root,
        encoding: 'utf8',
        timeout: budgetMs,
        stdio: 'pipe',
      });
      return {
        status: 'passed',
        regressions: 0,
        claim: derived({ regressions: 0 }, [{ kind: 'typecheck', id: 'tsc --noEmit', note: 'zero diagnostics in offline snapshot' }], {
          about: ['oracle:typecheck'],
          assumes: ['dependency:typescript'],
        }),
        detail: 'tsc --noEmit passed once at the certificate gate',
      };
    } catch (err) {
      const e = err as { killed?: boolean; signal?: string; stdout?: unknown; stderr?: unknown };
      if (e.killed || e.signal === 'SIGTERM') {
        return {
          status: 'unknown',
          regressions: null,
          claim: unknown<{ regressions: number | null }>(`typecheck oracle exceeded budget ${budgetMs}ms`, {
            about: ['oracle:typecheck'],
            assumes: ['dependency:typescript'],
          }),
          detail: `typecheck oracle exceeded ${budgetMs}ms; regression count unknown`,
        };
      }
      const out = `${e.stdout ?? ''}${e.stderr ?? ''}`.trim();
      const count = (out.match(/error TS\d+/g) || []).length;
      return {
        status: 'failed',
        regressions: count,
        claim: observed({ regressions: count }, [{ kind: 'typecheck', id: 'tsc --noEmit', note: out.slice(0, 500) }], {
          about: ['oracle:typecheck'],
          assumes: ['dependency:typescript'],
        }),
        detail: `tsc --noEmit reported ${count} diagnostic(s)`,
      };
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

/**
 * Offline M0 run over an in-memory before/after pair. Applies forced candidates
 * to the before snapshot and compares each changed file to the actual after
 * bytes; the exact-match rate is null when there are no forced candidates.
 */
export function runOfflinePropagationPair(
  beforeFiles: Record<string, string>,
  afterFiles: Record<string, string>,
  opts: Opts & { commit?: string; parent?: string; subject?: string } = {},
): OfflineCommitResult {
  const report = analyzePropagationPair(beforeFiles, afterFiles, opts);
  // The signature change is the input to propagation, not something we are
  // predicting: start from the after state for files that declare the changed
  // APIs, then apply only our predicted call-site edits to caller files.
  const predicted = { ...beforeFiles };
  for (const change of report.changes) {
    if (afterFiles[change.file] !== undefined) predicted[change.file] = afterFiles[change.file];
  }
  let exactFiles = 0;
  let mismatchedFiles = 0;
  const changedTargets = new Set<string>();
  for (const site of report.sites) {
    if (site.classification !== 'forced' || !site.candidate) continue;
    const candidate = site.candidate;
    changedTargets.add(candidate.file);
    const current = predicted[candidate.file];
    if (current == null) { mismatchedFiles += 1; continue; }
    const next = applyPropagationCandidate(current, candidate);
    if (next != null) predicted[candidate.file] = next;
  }
  for (const file of [...changedTargets].sort()) {
    if (predicted[file] === afterFiles[file]) exactFiles += 1;
    else mismatchedFiles += 1;
  }
  const forcedCandidates = report.sites.filter((s) => s.classification === 'forced' && s.candidate).length;
  const exactMatchRate = forcedCandidates > 0
    ? (exactFiles / Math.max(1, changedTargets.size))
    : null;
  const typecheck = oracleTypecheck(predicted, opts);
  return {
    commit: String(opts.commit ?? 'working'),
    parent: String(opts.parent ?? 'before'),
    subject: String(opts.subject ?? ''),
    changes: report.changes.length,
    sites: report.sites.length,
    forced: report.forcedCount,
    hypothesis: report.hypothesisCount,
    requiresDecision: report.requiresDecisionCount,
    exactMatches: exactFiles,
    mismatches: mismatchedFiles,
    exactMatchRate,
    siteCoverage: report.siteCoverage,
    typecheck,
  };
}

/* --------------------------------- git mining ------------------------------- */

function git(root: string, args: string[], timeout = 15_000): string | null {
  try {
    return execFileSync('git', ['-C', root, ...args], {
      encoding: 'utf8',
      timeout,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
  } catch {
    return null;
  }
}

export interface MinedCommit {
  commit: string;
  parent: string;
  subject: string;
  changedFiles: string[];
}

/** Mine recent commit pairs whose parent exists (bounded, deterministic). */
export function mineCommits(root: string, opts: { maxCommits?: number; range?: string } = {}): MinedCommit[] {
  const max = Math.max(1, Math.min(100, Number(opts.maxCommits) || 10));
  const range = String(opts.range || 'HEAD').trim() || 'HEAD';
  const raw = git(root, ['log', `-n`, String(max), '--format=%H%x1f%P%x1f%s', range]);
  if (!raw) return [];
  const out: MinedCommit[] = [];
  for (const line of raw.split('\n')) {
    if (!line.trim()) continue;
    const [commit, parents, ...rest] = line.split('\x1f');
    const parent = (parents || '').trim().split(/\s+/)[0] || '';
    if (!commit || !parent) continue;
    const names = git(root, ['diff', '--name-only', '--diff-filter=ACMR', parent, commit]);
    const changedFiles = (names || '').split('\n').map((s) => s.trim()).filter(Boolean).filter((p) => /\.(?:ts|tsx|js|jsx|mjs|cjs|py)$/i.test(p));
    if (!changedFiles.length) continue;
    out.push({ commit: commit.trim(), parent, subject: rest.join('\x1f').trim(), changedFiles });
  }
  return out;
}

function gitFile(root: string, rev: string, path: string): string | undefined {
  const out = git(root, ['show', `${rev}:${path}`], 10_000);
  return out == null ? undefined : out;
}

/** Snapshot tracked source files at a revision into memory (bounded). */
function snapshotAt(root: string, rev: string, maxFiles = 500): Record<string, string> {
  const names = git(root, ['ls-tree', '-r', '--name-only', rev]) || '';
  const files: Record<string, string> = {};
  for (const path of names.split('\n')) {
    if (Object.keys(files).length >= maxFiles) break;
    const p = path.trim();
    if (!p || !/\.(?:ts|tsx|js|jsx|mjs|cjs|py)$/i.test(p)) continue;
    if (/(^|\/)(?:node_modules|dist|build|coverage|\.git)\//.test(p)) continue;
    const text = gitFile(root, rev, p);
    if (text !== undefined) files[p] = text;
  }
  return files;
}

/**
 * Mine git commits and run offline propagation on each pair. Nothing is written
 * to the working tree; snapshots are held in memory and the typecheck gate runs
 * in a temporary directory once per commit when requested.
 */
export function runOfflinePropagation(
  root: string,
  opts: Opts & { maxCommits?: number; range?: string } = {},
): OfflineReport {
  const absRoot = resolve(root);
  const warnings: string[] = [];
  const commits = mineCommits(absRoot, opts);
  if (!commits.length) warnings.push('no mineable source-changing commits with a parent were found');
  const results: OfflineCommitResult[] = [];
  for (const mined of commits) {
    const after = snapshotAt(absRoot, mined.commit);
    const before = snapshotAt(absRoot, mined.parent);
    if (!Object.keys(before).length || !Object.keys(after).length) {
      warnings.push(`${mined.commit.slice(0, 8)}: snapshot unavailable; skipped`);
      continue;
    }
    try {
      results.push(runOfflinePropagationPair(before, after, {
        ...opts,
        commit: mined.commit,
        parent: mined.parent,
        subject: mined.subject,
      }));
    } catch (err) {
      warnings.push(`${mined.commit.slice(0, 8)}: ${(err as Error).message}`);
    }
  }
  const sum = (fn: (r: OfflineCommitResult) => number): number => results.reduce((n, r) => n + fn(r), 0);
  const totalExactMatches = sum((r) => r.exactMatches);
  const totalMismatches = sum((r) => r.mismatches);
  const rated = totalExactMatches + totalMismatches;
  const typechecks = results.map((r) => r.typecheck.regressions).filter((n): n is number => n != null);
  return {
    root: absRoot,
    commits: results,
    totals: {
      commits: results.length,
      changes: sum((r) => r.changes),
      sites: sum((r) => r.sites),
      forced: sum((r) => r.forced),
      hypothesis: sum((r) => r.hypothesis),
      requiresDecision: sum((r) => r.requiresDecision),
      exactMatches: totalExactMatches,
      mismatches: totalMismatches,
      exactMatchRate: rated > 0 ? totalExactMatches / rated : null,
      typecheckRegressions: typechecks.length ? typechecks.reduce((a, b) => a + b, 0) : null,
    },
    warnings,
  };
}

/* ------------------------------ live propagation ---------------------------- */

export interface LivePropagationResult {
  sites: PropagationSite[];
  forcedSites: PropagationSite[];
  hypothesisSites: PropagationSite[];
  requiresDecisionSites: PropagationSite[];
  /** Candidate caller edits that are uniquely determined and ready to plan. */
  forcedOps: Op[];
  constraints: PropagationConstraint[];
  warnings: string[];
}

/**
 * Convert one uniquely determined live candidate edit into an update Op against
 * the working tree. The hunk carries bounded context so the normal anchor pass
 * can place it; if the file is unavailable or the line changed, return null and
 * the caller must not invent an edit.
 */
export function forcedCandidateToOp(candidate: ForcedEditCandidate, opts: Opts = {}): Op | null {
  const rootRaw = opts.root ?? opts.projectRoot;
  if (!rootRaw) return null;
  const root = resolve(String(rootRaw));
  const rel = normPath(candidate.file);
  if (!rel) return null;
  const abs = resolve(root, rel);
  const relCheck = relative(root, abs);
  if (!relCheck || relCheck.startsWith('..')) return null;
  let text: string;
  try {
    if (!existsSync(abs)) return null;
    text = readFileSync(abs, 'utf8');
  } catch {
    return null;
  }
  const lines = text.split('\n');
  const index = candidate.line - 1;
  if (index < 0 || index >= lines.length) return null;
  const current = lines[index]!;
  let next: string | null = null;
  if (current === candidate.oldText) {
    next = candidate.newText;
  } else if (current.trim() === candidate.oldText.trim()) {
    const lead = current.slice(0, current.length - current.trimStart().length);
    next = `${lead}${candidate.newText.replace(/^[ \t]*/, '')}`;
  }
  if (next === null || next === current) return null;
  const before = Math.max(0, index - 2);
  const after = Math.min(lines.length - 1, index + 2);
  const changes: Change[] = [];
  for (let i = before; i < index; i += 1) changes.push({ type: 'ctx', text: lines[i]! });
  changes.push({ type: 'del', text: current });
  changes.push({ type: 'add', text: next });
  for (let i = index + 1; i <= after; i += 1) changes.push({ type: 'ctx', text: lines[i]! });
  const hunk: Hunk = {
    changes,
    header: null,
    startOld: before + 1,
    startNew: before + 1,
  };
  return { kind: 'update', path: rel, hunks: [hunk] };
}

/**
 * Live propagation for an API-impact report: classify every affected call site,
 * materialize only forced edits as Ops, and surface constraints for hypotheses
 * and decisions without inventing arguments.
 */
export function analyzeLivePropagation(
  impact: { changes: ApiChange[] } | readonly ApiChange[],
  opts: Opts = {},
): LivePropagationResult {
  const changes = Array.isArray(impact) ? [...impact] : [...(impact as { changes: ApiChange[] }).changes];
  const sites: PropagationSite[] = [];
  for (const change of changes) {
    if (!change.callSites?.length) continue;
    sites.push(...classifyApiChangeSites(change));
  }
  const forcedSites = sites.filter((s) => s.classification === 'forced' && s.candidate);
  const hypothesisSites = sites.filter((s) => s.classification === 'hypothesis');
  const requiresDecisionSites = sites.filter((s) => s.classification === 'requires-decision');
  const warnings: string[] = [];
  const forcedOps: Op[] = [];
  for (const site of forcedSites) {
    const op = forcedCandidateToOp(site.candidate!, opts);
    if (op) forcedOps.push(op);
    else warnings.push(`API propagation: forced call-site edit could not be materialized for ${site.file}:${site.line}; left untouched`);
  }
  const constraints = sites
    .map((s) => s.constraint)
    .filter((c): c is PropagationConstraint => !!c);
  for (const site of requiresDecisionSites.slice(0, 4)) {
    const detail = site.constraint?.detail || 'signature alone does not determine the call-site change';
    warnings.push(`API propagation requires a decision at ${site.file}:${site.line}: ${detail}`);
  }
  for (const site of hypothesisSites.slice(0, 4)) {
    const detail = site.constraint?.detail || 'requires oracle verification';
    warnings.push(`API propagation hypothesis at ${site.file}:${site.line}: ${detail}`);
  }
  return { sites, forcedSites, hypothesisSites, requiresDecisionSites, forcedOps, constraints, warnings };
}

/** Compact report for CLI/JSON consumers. */
export function offlineReportJson(report: OfflineReport): Record<string, unknown> {
  return {
    root: report.root,
    totals: report.totals,
    commits: report.commits.map((c) => ({
      commit: c.commit, parent: c.parent, subject: c.subject,
      changes: c.changes, sites: c.sites,
      forced: c.forced, hypothesis: c.hypothesis, requiresDecision: c.requiresDecision,
      exactMatches: c.exactMatches, mismatches: c.mismatches, exactMatchRate: c.exactMatchRate,
      siteCoverage: c.siteCoverage,
      typecheck: {
        status: c.typecheck.status,
        regressions: c.typecheck.regressions,
        claimStatus: c.typecheck.claim.status,
        claimPass: isPass(c.typecheck.claim),
        detail: c.typecheck.detail,
      },
    })),
    warnings: report.warnings,
  };
}

// Re-export a small helper for callers that want to verify a claim before
// trusting a propagation decision (unknown/invalidated/contradicted never pass).
export { isPass as isPropagationClaimPass };
