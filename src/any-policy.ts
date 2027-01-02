// Repository-wide explicit-any policy.
//
// The codebase contains a fixed baseline of existing `as any` casts from the
// typed boundary adapters. New code must not raise that count: use the domain
// types, a narrow interface, or an `unknown` guard instead. The test suite runs
// this gate and `npm run lint:any` exposes it as a standalone check.

import { readFileSync, readdirSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';

export const EXPLICIT_ANY_BASELINE = 94;

export interface ExplicitAnyOccurrence {
  file: string;
  line: number;
  count: number;
  text: string;
}

function walkTypeScript(dir: string, out: string[]): void {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) walkTypeScript(full, out);
    else if (entry.isFile() && entry.name.endsWith('.ts')) out.push(full);
  }
}

/** Deterministic per-line explicit-any occurrences (`as any`, `: any`, `<any>`, `any[]`) under src/. */
export function findExplicitAny(root: string): ExplicitAnyOccurrence[] {
  const src = resolve(root, 'src');
  const files: string[] = [];
  walkTypeScript(src, files);
  files.sort((a, b) => a.localeCompare(b));
  const out: ExplicitAnyOccurrence[] = [];
  const ANY_RE = /(?:\bas\s+any\b|:\s*any\b|<any>|\bany\s*\[\s*\]|\bArray\s*<\s*any\s*>)/g;
  for (const full of files) {
    const rel = relative(root, full).replace(/\\/g, '/');
    // This module's comments and regex describe the policy itself; it is not
    // user code and would otherwise count its own explanatory text.
    if (rel === 'src/any-policy.ts') continue;
    const lines = readFileSync(full, 'utf8').split(/\r?\n/);
    for (let i = 0; i < lines.length; i += 1) {
      const text = lines[i]!;
      const matches = text.match(ANY_RE);
      if (!matches?.length) continue;
      out.push({
        file: rel,
        line: i + 1,
        count: matches.length,
        text: text.trim().slice(0, 160),
      });
    }
  }
  return out;
}

export interface ExplicitAnyGate {
  ok: boolean;
  found: number;
  baseline: number;
  occurrences: ExplicitAnyOccurrence[];
  message: string;
}

/** Fail when the source tree has more explicit-any casts than the baseline. */
export function checkExplicitAny(root: string, baseline = EXPLICIT_ANY_BASELINE): ExplicitAnyGate {
  const occurrences = findExplicitAny(root);
  const found = occurrences.reduce((sum, o) => sum + o.count, 0);
  const ok = found <= baseline;
  const message = ok
    ? `explicit-any policy ok: ${found} <= baseline ${baseline}`
    : `explicit-any policy failed: ${found} occurrence${found === 1 ? '' : 's'} > baseline ${baseline}; replace new casts with typed/unknown-safe code\n`
      + occurrences.slice(-20).map((o) => `  ${o.file}:${o.line}: ${o.text}`).join('\n');
  return { ok, found, baseline, occurrences, message };
}
