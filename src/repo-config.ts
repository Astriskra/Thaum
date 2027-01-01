// Deterministic .editorconfig and .gitattributes policy parsing/application.
//
// Pure data transforms over text: parse the files, resolve the policy for a
// repo-relative path, audit it, or apply the exact EOL/final-newline/trailing-
// whitespace policy in memory. No filesystem writes and no style inference.

import { globMatches } from './automata.js';

export interface EditorConfigSection {
  pattern: string;
  properties: Record<string, string>;
}

export interface EditorConfigParse {
  root: boolean;
  sections: EditorConfigSection[];
  warnings: string[];
}

export interface RepoPolicy {
  path: string;
  properties: Record<string, string>;
  attributes: Record<string, string | boolean>;
}

export interface PolicyIssue {
  code: string;
  detail: string;
}

export interface PolicyAudit {
  ok: boolean;
  path: string;
  policy: RepoPolicy;
  issues: PolicyIssue[];
}

export interface PolicyApplyResult {
  ok: true;
  text: string;
  changed: boolean;
  changes: string[];
  policy: RepoPolicy;
}

function expandBraces(pattern: string, depth = 0): string[] {
  if (depth > 8) return [pattern];
  const start = pattern.indexOf('{');
  if (start < 0) return [pattern];
  let level = 0;
  let end = -1;
  for (let i = start; i < pattern.length; i += 1) {
    if (pattern[i] === '{') level += 1;
    else if (pattern[i] === '}') {
      level -= 1;
      if (level === 0) { end = i; break; }
    }
  }
  if (end < 0) return [pattern];
  const before = pattern.slice(0, start);
  const body = pattern.slice(start + 1, end);
  const after = pattern.slice(end + 1);
  const parts: string[] = [];
  let current = '';
  let brace = 0;
  for (const ch of body) {
    if (ch === ',' && brace === 0) { parts.push(current); current = ''; continue; }
    if (ch === '{') brace += 1;
    else if (ch === '}') brace -= 1;
    current += ch;
  }
  parts.push(current);
  return parts.flatMap((part) => expandBraces(before + part + after, depth + 1));
}

function sectionMatches(pattern: string, path: string): boolean {
  const cleanPath = path.normalize('NFC').replace(/\\/g, '/').replace(/^\.\//, '');
  for (const expanded of expandBraces(pattern)) {
    const clean = expanded.replace(/^\/+/, '');
    const target = clean.includes('/') ? cleanPath : cleanPath.split('/').pop() || cleanPath;
    if (globMatches(clean, target) === true) return true;
  }
  return false;
}

/** Parse an .editorconfig file deterministically. */
export function parseEditorConfig(text: string): EditorConfigParse {
  const sections: EditorConfigSection[] = [];
  const warnings: string[] = [];
  let root = false;
  let current: EditorConfigSection | null = null;
  const lines = String(text ?? '').split(/\r\n?|\n/);
  for (let i = 0; i < lines.length; i += 1) {
    const raw = lines[i]!;
    const line = raw.trim();
    if (!line || line.startsWith('#') || line.startsWith(';')) continue;
    if (line.startsWith('[') && line.endsWith(']')) {
      const pattern = line.slice(1, -1).trim();
      if (!pattern) { warnings.push(`line ${i + 1}: empty section header`); continue; }
      current = { pattern, properties: {} };
      sections.push(current);
      continue;
    }
    const eq = line.indexOf('=');
    if (eq <= 0) { warnings.push(`line ${i + 1}: expected key = value`); continue; }
    const key = line.slice(0, eq).trim().toLowerCase();
    const value = line.slice(eq + 1).trim();
    if (!current) {
      if (key === 'root') root = /^true$/i.test(value);
      else warnings.push(`line ${i + 1}: property outside a section`);
      continue;
    }
    current.properties[key] = value;
  }
  return { root, sections, warnings };
}

/** Resolve .editorconfig properties for one path (later sections override). */
export function editorConfigFor(parsed: EditorConfigParse | string, path: string): Record<string, string> {
  const config = typeof parsed === 'string' ? parseEditorConfig(parsed) : parsed;
  const props: Record<string, string> = {};
  for (const section of config.sections) {
    if (!sectionMatches(section.pattern, path)) continue;
    for (const [k, v] of Object.entries(section.properties)) props[k] = v;
  }
  return props;
}

/** Parse .gitattributes lines into ordered pattern/attribute rules. */
export function parseGitAttributes(text: string): { rules: Array<{ pattern: string; attrs: Record<string, string | boolean> }>; warnings: string[] } {
  const rules: Array<{ pattern: string; attrs: Record<string, string | boolean> }> = [];
  const warnings: string[] = [];
  const lines = String(text ?? '').split(/\r\n?|\n/);
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i]!.trim();
    if (!line || line.startsWith('#')) continue;
    const parts = line.split(/\s+/);
    const pattern = parts.shift()!;
    const attrs: Record<string, string | boolean> = {};
    for (const token of parts) {
      if (!token) continue;
      if (token.startsWith('!')) attrs[token.slice(1)] = false;
      else if (token.startsWith('-')) attrs[token.slice(1)] = false;
      else if (token.startsWith('+')) attrs[token.slice(1)] = true;
      else {
        const eq = token.indexOf('=');
        if (eq > 0) attrs[token.slice(0, eq)] = token.slice(eq + 1);
        else attrs[token] = true;
      }
    }
    rules.push({ pattern, attrs });
  }
  return { rules, warnings };
}

/** Resolve .gitattributes for one path (later rules override). */
export function gitAttributesFor(parsed: { rules: Array<{ pattern: string; attrs: Record<string, string | boolean> }> } | string, path: string): Record<string, string | boolean> {
  const rules = typeof parsed === 'string' ? parseGitAttributes(parsed).rules : parsed.rules;
  const attrs: Record<string, string | boolean> = {};
  for (const rule of rules) {
    if (!sectionMatches(rule.pattern, path)) continue;
    Object.assign(attrs, rule.attrs);
  }
  return attrs;
}

/** Resolve combined policy for one path. */
export function resolveRepoPolicy(path: string, opts: { editorconfig?: string; gitattributes?: string } = {}): RepoPolicy {
  return {
    path: path.normalize('NFC').replace(/\\/g, '/').replace(/^\.\//, ''),
    properties: opts.editorconfig ? editorConfigFor(opts.editorconfig, path) : {},
    attributes: opts.gitattributes ? gitAttributesFor(opts.gitattributes, path) : {},
  };
}

function eolOf(text: string): 'lf' | 'crlf' | 'cr' | 'none' {
  if (!text.includes('\n') && !text.includes('\r')) return 'none';
  const crlf = (text.match(/\r\n/g) || []).length;
  const cr = (text.match(/\r(?!\n)/g) || []).length;
  const lf = (text.match(/(?<!\r)\n/g) || []).length;
  if (crlf >= lf && crlf >= cr && crlf > 0) return 'crlf';
  if (cr > lf && cr > 0) return 'cr';
  return 'lf';
}

function desiredEol(policy: RepoPolicy): string | null {
  const attr = policy.attributes;
  if (attr.binary === true || attr.text === false) return null;
  const attrEol = typeof attr.eol === 'string' ? attr.eol.toLowerCase() : '';
  const propEol = (policy.properties.end_of_line || '').toLowerCase();
  if (attrEol === 'crlf') return '\r\n';
  if (attrEol === 'lf') return '\n';
  if (attrEol === 'cr') return '\r';
  if (propEol === 'crlf') return '\r\n';
  if (propEol === 'lf') return '\n';
  if (propEol === 'cr') return '\r';
  return null;
}

/** Audit one text against its resolved policy. */
export function auditRepoPolicy(path: string, text: string, opts: { editorconfig?: string; gitattributes?: string } = {}): PolicyAudit {
  const policy = resolveRepoPolicy(path, opts);
  const issues: PolicyIssue[] = [];
  const src = String(text ?? '');
  const attrs = policy.attributes;
  if (attrs.binary === true || attrs.text === false) {
    return { ok: true, path: policy.path, policy, issues };
  }
  const wantEol = desiredEol(policy);
  const haveEol = eolOf(src);
  if (wantEol && haveEol !== 'none') {
    const wantName = wantEol === '\r\n' ? 'crlf' : wantEol === '\r' ? 'cr' : 'lf';
    if (haveEol !== wantName) {
      issues.push({ code: 'eol-mismatch', detail: `expected ${wantName}, found ${haveEol}` });
    }
  }
  if (policy.properties.trim_trailing_whitespace === 'true') {
    const bad = src.split(/\r\n?|\n/).findIndex((line) => /[ \t]+$/.test(line));
    if (bad >= 0) issues.push({ code: 'trailing-whitespace', detail: `line ${bad + 1} has trailing whitespace` });
  }
  if (policy.properties.insert_final_newline === 'true' && src.length > 0 && !/[\r\n]$/.test(src)) {
    issues.push({ code: 'missing-final-newline', detail: 'file should end with a newline' });
  }
  if (policy.properties.insert_final_newline === 'false' && /[\r\n]$/.test(src)) {
    issues.push({ code: 'extra-final-newline', detail: 'file should not end with a newline' });
  }
  const indentStyle = policy.properties.indent_style;
  if (indentStyle === 'space') {
    const tabLine = src.split(/\r\n?|\n/).findIndex((line) => /^\t/.test(line));
    if (tabLine >= 0) issues.push({ code: 'indent-style', detail: `line ${tabLine + 1} starts with a tab; expected spaces` });
  } else if (indentStyle === 'tab') {
    const spaceLine = src.split(/\r\n?|\n/).findIndex((line) => /^ {2,}/.test(line));
    if (spaceLine >= 0) issues.push({ code: 'indent-style', detail: `line ${spaceLine + 1} starts with spaces; expected tabs` });
  }
  return { ok: issues.length === 0, path: policy.path, policy, issues };
}

/** Apply deterministic policy transforms in memory (EOL, trailing spaces, final newline). */
export function applyRepoPolicy(path: string, text: string, opts: { editorconfig?: string; gitattributes?: string } = {}): PolicyApplyResult {
  const policy = resolveRepoPolicy(path, opts);
  const changes: string[] = [];
  let out = String(text ?? '');
  if (policy.attributes.binary === true || policy.attributes.text === false) {
    return { ok: true, text: out, changed: false, changes, policy };
  }
  const wantEol = desiredEol(policy);
  if (wantEol) {
    const normalized = out.replace(/\r\n|\r|\n/g, wantEol);
    if (normalized !== out) { changes.push('normalized line endings'); out = normalized; }
  }
  if (policy.properties.trim_trailing_whitespace === 'true') {
    const eol = wantEol || (out.includes('\r\n') ? '\r\n' : out.includes('\r') ? '\r' : '\n');
    const lines = out.split(/\r\n|\r|\n/);
    const trimmed = lines.map((line) => line.replace(/[ \t]+$/, '')).join(eol);
    if (trimmed !== out) { changes.push('trimmed trailing whitespace'); out = trimmed; }
  }
  const final = policy.properties.insert_final_newline;
  if (final === 'true' && out.length > 0 && !/[\r\n]$/.test(out)) {
    out += wantEol || '\n';
    changes.push('added final newline');
  } else if (final === 'false' && /[\r\n]+$/.test(out)) {
    out = out.replace(/[\r\n]+$/, '');
    changes.push('removed final newline');
  }
  return { ok: true, text: out, changed: out !== String(text ?? ''), changes, policy };
}
