// Token-level lexical facts: identifiers, imports, import graph and cycles.
//
// This is deliberately lexical, not a parser: lang-profile lexLine removes
// comments/strings and yields tokens; import edges come from a small set of
// language-shaped import statements. Unresolved imports are reported, never
// guessed. The graph is bounded by the caller's file map size.

import { posix } from 'node:path';
import { detectProfile, lexLine } from './lang-profile.js';
import type { LangProfile } from './types.js';

export interface LexicalSymbolTable {
  path: string;
  language: string | null;
  identifiers: string[];
  definitions: string[];
  imports: string[];
  unresolvedImports: string[];
  truncated: boolean;
}

export interface ImportGraph {
  files: string[];
  edges: Array<{ from: string; to: string; specifier: string }>;
  unresolved: Array<{ from: string; specifier: string; reason: string }>;
  /** Reverse lookup: imported file -> importers. */
  importedBy: Record<string, string[]>;
  cycles: string[][];
  topoOrder: string[] | null;
  unused: string[];
  truncated: boolean;
}

const KEYWORDS = new Set([
  'if', 'else', 'for', 'while', 'do', 'switch', 'case', 'default', 'return', 'break', 'continue',
  'function', 'const', 'let', 'var', 'class', 'extends', 'new', 'this', 'super', 'import', 'from',
  'export', 'as', 'async', 'await', 'try', 'catch', 'finally', 'throw', 'typeof', 'instanceof',
  'in', 'of', 'void', 'delete', 'true', 'false', 'null', 'undefined', 'def', 'lambda', 'pass',
  'yield', 'with', 'raise', 'except', 'elif', 'and', 'or', 'not', 'is', 'None', 'True', 'False',
  'fn', 'pub', 'struct', 'enum', 'impl', 'trait', 'use', 'mod', 'crate', 'self', 'Self', 'mut',
  'package', 'func', 'type', 'interface', 'map', 'chan', 'go', 'defer', 'select', 'range',
  'public', 'private', 'protected', 'static', 'final', 'abstract', 'synchronized', 'native',
  'int', 'long', 'short', 'byte', 'char', 'float', 'double', 'boolean', 'string', 'bool',
]);

const EXT_LANG: Record<string, string> = {
  '.ts': 'typescript', '.tsx': 'typescript', '.js': 'javascript', '.jsx': 'javascript', '.mjs': 'javascript', '.cjs': 'javascript',
  '.py': 'python', '.rs': 'rust', '.go': 'go', '.java': 'java', '.c': 'c', '.h': 'c', '.cpp': 'cpp', '.cc': 'cpp',
  '.hpp': 'cpp', '.cs': 'csharp', '.rb': 'ruby', '.php': 'php', '.sh': 'bash', '.bash': 'bash',
};

function profileFor(path: string, text: string): LangProfile | null {
  return detectProfile(path, text, {});
}

function isIdentifierToken(tok: string): boolean {
  return /^[A-Za-z_$][A-Za-z0-9_$]*$/.test(tok) && !KEYWORDS.has(tok);
}

function looksLikeCommentOrString(tok: string, profile: LangProfile | null): boolean {
  if (!profile) return false;
  if ((profile.lineComments || []).some((c) => tok.startsWith(c))) return true;
  if ((profile.blockComments || []).some(([open]) => tok.startsWith(open))) return true;
  if ((profile.strings || []).some((rule) => tok.startsWith(rule.open))) return true;
  return false;
}

function isDefinitionLine(line: string, lang: string): boolean {
  const t = line.trim();
  if (!t) return false;
  if (lang === 'python') return /^(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(|^class\s+[A-Za-z_]\w*\b|^[A-Za-z_]\w*\s*(?::[^=]+)?=/.test(t);
  if (lang === 'rust') return /^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|type|const|static|mod)\s+[A-Za-z_]\w*/.test(t);
  if (lang === 'go') return /^(?:func|type|var|const)\s+(?:\([^)]*\)\s*)?[A-Za-z_]\w*/.test(t);
  if (lang === 'java' || lang === 'csharp') return /\b(?:class|interface|enum|record|void|[A-Za-z_]\w*(?:<[^>]*>)?)\s+[A-Za-z_]\w*\s*\(/.test(t) || /\b(?:class|interface|enum|record)\s+[A-Za-z_]\w*/.test(t);
  if (lang === 'c' || lang === 'cpp') return /^(?:static\s+|inline\s+|extern\s+|const\s+|unsigned\s+|struct\s+|enum\s+)*[A-Za-z_]\w*[\s*&]+[A-Za-z_]\w*\s*\(/.test(t) || /^(?:struct|enum|class)\s+[A-Za-z_]\w*/.test(t);
  return /^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|const|let|var|interface|type|enum)\s+[A-Za-z_$][\w$]*/.test(t)
    || /^(?:export\s+)?(?:const|let|var|function|class)\s+[A-Za-z_$][\w$]*/.test(t);
}

function importSpecifiers(line: string, lang: string): string[] {
  const t = line.trim();
  const out: string[] = [];
  if (lang === 'python') {
    const from = /^from\s+([.\w]+)\s+import\b/.exec(t);
    if (from) out.push(from[1]!);
    const imp = /^import\s+([.\w]+)/.exec(t);
    if (imp) out.push(imp[1]!);
  } else if (lang === 'rust') {
    const use = /^use\s+([A-Za-z0-9_:]+)/.exec(t);
    if (use) out.push(use[1]!);
    const mod = /^(?:pub\s+)?mod\s+([A-Za-z_]\w*)/.exec(t);
    if (mod) out.push(`./${mod[1]}`);
  } else if (lang === 'go') {
    const single = /^import\s+(?:[\w.]+\s+)?"([^"]+)"/.exec(t);
    if (single) out.push(single[1]!);
  } else if (lang === 'ruby') {
    const req = /^require(?:_relative)?\s+['"]([^'"]+)['"]/.exec(t);
    if (req) out.push(req[1]!);
  } else if (lang === 'php') {
    const use = /^use\s+([A-Za-z0-9_\\]+)/.exec(t);
    if (use) out.push(use[1]!);
    const req = /^(?:require|include)(?:_once)?\s*\(?\s*['"]([^'"]+)['"]/.exec(t);
    if (req) out.push(req[1]!);
  } else {
    const from = /^(?:import|export)\b[\s\S]*?\bfrom\s*['"]([^'"]+)['"]/.exec(t);
    if (from) out.push(from[1]!);
    const bare = /^import\s*['"]([^'"]+)['"]/.exec(t);
    if (bare) out.push(bare[1]!);
    const req = /\brequire\s*\(\s*['"]([^'"]+)['"]\s*\)/.exec(t);
    if (req) out.push(req[1]!);
    const inc = /^#include\s*[<"]([^>"]+)[>"]/.exec(t);
    if (inc) out.push(inc[1]!);
  }
  return out;
}

/** Extract identifiers, definitions and import specifiers for one file. */
export function lexicalSymbolTable(path: string, text: string, opts: { maxTokens?: number } = {}): LexicalSymbolTable {
  const cleanPath = path.normalize('NFC').replace(/\\/g, '/').replace(/^\.\//, '');
  const profile = profileFor(cleanPath, text);
  const ext = /\.[^./]+$/.exec(cleanPath)?.[0]?.toLowerCase() || '';
  const language = EXT_LANG[ext] || profile?.id || null;
  const maxTokens = Math.max(1, Number(opts.maxTokens) || 20000);
  const identifiers = new Set<string>();
  const definitions = new Set<string>();
  const imports: string[] = [];
  let truncated = false;
  let tokensSeen = 0;
  const lines = String(text ?? '').split(/\r\n?|\n/);
  for (const line of lines) {
    for (const spec of importSpecifiers(line, language || '')) if (!imports.includes(spec)) imports.push(spec);
    const tokens = profile ? lexLine(line, profile) : line.split(/\s+/).filter(Boolean);
    if (!tokens) continue;
    const lineDef = isDefinitionLine(line, language || '');
    for (const tok of tokens) {
      tokensSeen += 1;
      if (tokensSeen > maxTokens) { truncated = true; break; }
      if (!isIdentifierToken(tok) || looksLikeCommentOrString(tok, profile)) continue;
      identifiers.add(tok);
      if (lineDef) definitions.add(tok);
    }
    if (truncated) break;
  }
  return {
    path: cleanPath,
    language,
    identifiers: [...identifiers].sort(),
    definitions: [...definitions].sort(),
    imports,
    unresolvedImports: [],
    truncated,
  };
}

function resolveSpecifier(fromPath: string, spec: string, files: Set<string>): string | null {
  const clean = spec.replace(/\\/g, '/');
  const fromDir = posix.dirname(fromPath);
  const joinRel = (base: string) => posix.normalize(base).replace(/^\.\//, '');
  const tryCandidates = (base: string): string | null => {
    const candidates = [
      base,
      `${base}.ts`, `${base}.tsx`, `${base}.js`, `${base}.jsx`, `${base}.mjs`, `${base}.cjs`,
      `${base}.py`, `${base}.rs`, `${base}.go`, `${base}.java`, `${base}.rb`, `${base}.php`,
      `${base}/index.ts`, `${base}/index.tsx`, `${base}/index.js`, `${base}/index.jsx`,
      `${base}/mod.rs`, `${base}/__init__.py`,
    ];
    for (const candidate of candidates) if (files.has(candidate)) return candidate;
    return null;
  };
  if (clean.startsWith('.')) {
    return tryCandidates(joinRel(fromDir === '.' ? clean : `${fromDir}/${clean}`));
  }
  if (clean.startsWith('src/') || clean.startsWith('lib/') || clean.startsWith('packages/')) {
    const hit = tryCandidates(clean);
    if (hit) return hit;
  }
  // Rust crate-style `crate::foo::bar` / Go import suffix / relative bare paths.
  if (clean.includes('::')) {
    const parts = clean.split('::').filter(Boolean);
    const tail = parts[parts.length - 1] || '';
    const hit = tryCandidates(posix.join(fromDir === '.' ? '' : fromDir, tail));
    if (hit) return hit;
    for (const f of files) if (posix.basename(f, posix.extname(f)) === tail) return f;
  }
  // Exact relative-without-dot fallback for Python same-dir imports.
  const local = tryCandidates(joinRel(fromDir === '.' ? clean : `${fromDir}/${clean}`));
  if (local) return local;
  return null;
}

/** Build the lexical import graph over an in-memory file map. */
export function buildImportGraph(files: Record<string, string>, opts: { maxFiles?: number } = {}): ImportGraph {
  const maxFiles = Math.max(1, Number(opts.maxFiles) || 5000);
  const paths = Object.keys(files || {}).map((p) => p.normalize('NFC').replace(/\\/g, '/').replace(/^\.\//, '')).sort();
  const truncated = paths.length > maxFiles;
  const selected = paths.slice(0, maxFiles);
  const fileSet = new Set(selected);
  const tables = selected.map((path) => lexicalSymbolTable(path, files[path] ?? ''));
  const edges: ImportGraph['edges'] = [];
  const unresolved: ImportGraph['unresolved'] = [];
  const importedBy: Record<string, string[]> = {};
  for (const table of tables) {
    for (const spec of table.imports) {
      const target = resolveSpecifier(table.path, spec, fileSet);
      if (!target || target === table.path) {
        unresolved.push({ from: table.path, specifier: spec, reason: target === table.path ? 'self import' : 'not found in file map' });
        continue;
      }
      edges.push({ from: table.path, to: target, specifier: spec });
      (importedBy[target] ||= []).push(table.path);
    }
  }
  for (const key of Object.keys(importedBy)) importedBy[key]!.sort();
  // Deterministic DFS cycle detection (sorted nodes/edges).
  const adjacency = new Map<string, string[]>();
  for (const path of selected) adjacency.set(path, []);
  for (const e of edges) adjacency.get(e.from)?.push(e.to);
  for (const list of adjacency.values()) list.sort();
  const cycles: string[][] = [];
  const color = new Map<string, 0 | 1 | 2>();
  const stack: string[] = [];
  const visit = (node: string): void => {
    color.set(node, 1);
    stack.push(node);
    for (const next of adjacency.get(node) || []) {
      const c = color.get(next) || 0;
      if (c === 0) visit(next);
      else if (c === 1) {
        const idx = stack.indexOf(next);
        if (idx >= 0) {
          const cycle = [...stack.slice(idx), next];
          const key = cycle.join('>');
          if (!cycles.some((existing) => existing.join('>') === key)) cycles.push(cycle);
        }
      }
    }
    stack.pop();
    color.set(node, 2);
  };
  for (const path of selected) if (!color.get(path)) visit(path);
  // Kahn topological order; null when a cycle exists.
  const indegree = new Map<string, number>();
  for (const path of selected) indegree.set(path, 0);
  for (const e of edges) indegree.set(e.to, (indegree.get(e.to) || 0) + 1);
  const ready = selected.filter((p) => (indegree.get(p) || 0) === 0);
  const topo: string[] = [];
  while (ready.length) {
    ready.sort();
    const node = ready.shift()!;
    topo.push(node);
    for (const next of adjacency.get(node) || []) {
      const deg = (indegree.get(next) || 0) - 1;
      indegree.set(next, deg);
      if (deg === 0) ready.push(next);
    }
  }
  const unused = selected.filter((p) => !importedBy[p]?.length && !edges.some((e) => e.from === p)).sort();
  return {
    files: selected,
    edges,
    unresolved,
    importedBy,
    cycles,
    topoOrder: topo.length === selected.length ? topo : null,
    unused,
    truncated,
  };
}
