// Deterministic review of a parsed patch. This is the "symbolic-review" second
// model: it never invents anything, it only states facts about the ops that are
// about to be sent to the harness. Useful as a pre-flight step in an agent loop,
// and as a CLI (`thaum review`) before applying a patch for real.

import { hunkOld, hunkNew } from './diff-parser.js';
import { detectProfile, scanSyntax } from './lang-profile.js';
import { readMetrics } from './metrics.js';
import { betaEstimate, wilsonInterval, formatRational } from './stats.js';
import { binaryFailureConformal } from './conformal.js';
import type { Op, Opts } from './types.js';

/** Calibrated confidence for one review finding type from recorded feedback. */
export interface IssueCalibration {
  code: string;
  samples: number;
  successes: number;
  failures: number;
  /** Exact Beta posterior as `num/den`. */
  p: string;
  probability: number;
  /** Wilson 95% interval over the same counts. */
  lower: number;
  upper: number;
  /** Exact binary conformal failure p-value (1 + bad)/(ok + bad + 1). */
  conformalFailurePValue?: string;
  source: 'feedback-posterior';
}

/** One finding. `path` is null for a patch-wide remark. */
export interface ReviewIssue {
  level: 'error' | 'warn' | 'info';
  code: string;
  path: string | null;
  message: string;
  line?: number;
  calibration?: IssueCalibration;
}

export interface ReviewReport {
  ok: boolean;
  issues: ReviewIssue[];
  counts: Record<string, number>;
  calibration?: { codes: number; samples: number; source: string };
}

/**
 * Count `ok`/`bad` feedback rows per finding code. A caller records feedback
 * with `reason=<finding-code>` (or `code=<finding-code>`); no paths or contents
 * are read here, only the fixed-vocabulary ledger tags.
 */
export function reviewFeedbackCounts(
  root: string | null | undefined,
  opts: Opts = {},
): Map<string, { ok: number; bad: number }> {
  const out = new Map<string, { ok: number; bad: number }>();
  if (!root) return out;
  let rows: Array<Record<string, any>>;
  try { rows = readMetrics(root, opts); } catch { return out; }
  for (const row of rows) {
    if (row?.name !== 'feedback') continue;
    const tags = row.tags || {};
    const code = String(tags.code ?? tags.reason ?? '').trim().toLowerCase();
    if (!code) continue;
    const entry = out.get(code) ?? { ok: 0, bad: 0 };
    if (tags.ok === 'ok') entry.ok += 1;
    else if (tags.ok === 'bad') entry.bad += 1;
    else continue;
    out.set(code, entry);
  }
  return out;
}

function calibrateIssue(code: string, counts: { ok: number; bad: number } | undefined): IssueCalibration | undefined {
  if (!counts || counts.ok + counts.bad <= 0) return undefined;
  const est = betaEstimate(counts.ok, counts.bad);
  const interval = wilsonInterval(counts.ok, counts.ok + counts.bad);
  const conformal = binaryFailureConformal(counts.ok, counts.bad);
  return {
    code,
    samples: est.samples,
    successes: counts.ok,
    failures: counts.bad,
    p: `${est.p.num}/${est.p.den}`,
    probability: Number(formatRational(est.p, 4)),
    lower: Math.round(interval.low * 10000) / 10000,
    upper: Math.round(interval.high * 10000) / 10000,
    conformalFailurePValue: `${conformal.num}/${conformal.den}`,
    source: 'feedback-posterior',
  };
}

const OVERSIZED_OLD_CHARS = 8000;
const OVERSIZED_OLD_LINES = 120;
const MANY_FILES = 10;

const squash = (s: unknown): string => String(s ?? '').replace(/\s+/g, '');

/**
 * @returns {{ok: boolean, issues: Array<{level:string, code:string, path:?string, message:string, line:?number}>, counts: object}}
 */
export function reviewOps(ops: readonly Op[], opts: Opts = {}): ReviewReport {
  const issues: ReviewIssue[] = [];
  const add = (level: ReviewIssue['level'], code: string, path: string | null | undefined, message: string, line?: number) =>
    issues.push({ level, code, path: path ?? null, message, ...(line ? { line } : {}) });

  const files = new Set<string>();
  let hunks = 0;

  for (const op of ops || []) {
    const path = op.kind === 'move' ? op.to : op.path;
    if (path) files.add(path);

    if (op.kind === 'add' || op.kind === 'write') {
      const content = String(op.content ?? '');
      if (content.includes('\r')) add('warn', 'crlf', path, 'added content contains CRLF line endings');
      if (content && !content.endsWith('\n') && opts.eofNewline !== false) {
        add('warn', 'no-eof-newline', path, 'file content does not end with a newline');
      }
      if (!content.trim()) add('warn', 'empty-file', path, `${op.kind} operation writes an empty file`);
    }

    if (op.kind === 'update') {
      if (op.modeChange) {
        add('warn', 'mode-change', path,
          `file mode changes ${op.modeChange.old || '?'} -> ${op.modeChange.new || '?'}; most edit tools cannot express this`);
      }
      const seen: Array<{ start: number; end: number }> = [];
      for (const h of op.hunks || []) {
        hunks += 1;
        const old = hunkOld(h);
        const nw = hunkNew(h);

        if (!old) {
          add('error', 'no-context', path,
            'hunk has no context or removed lines; edit(oldString) cannot express it (needs the patch tool or a bash fallback)');
        } else if (old.length > OVERSIZED_OLD_CHARS || old.split('\n').length > OVERSIZED_OLD_LINES) {
          add('error', 'oversized-old', path,
            `oldString is ${old.length} chars / ${old.split('\n').length} lines; trim it to the changed region or the edit will be rejected`);
        }

        if (old && nw && old !== nw && squash(old) === squash(nw)) {
          add('warn', 'whitespace-only', path, 'hunk only changes whitespace');
        }

        // A context-free replace whose added lines unbalance brackets or leave a
        // string open is almost always a truncated paste, not a real edit. The
        // scanner skips strings and comments, so regex literals, template
        // literals, Rust lifetimes and Python docstrings no longer trip it.
        const adds = h.changes.filter((c) => c.type === 'add').map((c) => c.text);
        const dels = h.changes.filter((c) => c.type === 'del').map((c) => c.text);
        if (adds.length && dels.length) {
          const profile = detectProfile(path, [...dels, ...adds].join('\n'), opts);
          if (profile) {
            const before = scanSyntax(dels.join('\n'), profile);
            const after = scanSyntax(adds.join('\n'), profile);
            for (const [open, close] of profile.brackets) {
              const delta = (after.counts[open] || 0) - (before.counts[open] || 0);
              if (delta !== 0) {
                add('warn', 'unbalanced-brackets', path,
                  `added lines change ${open}${close} balance by ${delta > 0 ? '+' : ''}${delta}; the paste may be truncated`);
              }
            }
            if (after.mismatched?.length) {
              const mm = after.mismatched[0]!;
              add('warn', 'mismatched-brackets', path,
                `added lines close ${mm.close} against ${mm.open ?? 'nothing open'} on added line ${mm.line}; brackets are not properly nested (the paste may be truncated)`);
            }
            if (after.unterminated.length) {
              const u = after.unterminated[0];
              add('warn', 'unbalanced-quotes', path,
                `added lines leave a ${u.open} string open (added line ${u.at}); the paste may be truncated`);
            }
          }
        }
        if (old.includes('\r') || nw.includes('\r')) {
          add('warn', 'crlf', path, 'hunk contains CR bytes');
        }
        if (!h.header && old) {
          add('info', 'no-hunk-header', path, 'hunk has no @@ header; line numbers are unknown');
        }

        const start = h.startOld;
        if (start != null) {
          const oldCount = h.changes.filter((c) => c.type !== 'add').length;
          const clash = seen.find((r) => start < r.end && r.start < start + Math.max(1, oldCount));
          if (clash) {
            add('error', 'overlap', path,
              `hunks overlap at old line ${start}; two edits touch the same region and may conflict`);
          }
          seen.push({ start, end: start + Math.max(1, oldCount) });
        }
      }
    }

    if (op.kind === 'delete') {
      add('info', 'delete', path, 'whole-file delete; the contents cannot be recovered from the diff');
    }
  }

  if (files.size > MANY_FILES) {
    add('info', 'many-files', null, `${files.size} files in one patch; a single patch call may be preferable to many edits`);
  }

  const calibrationRoot = opts.root ?? opts.projectRoot;
  const feedback = reviewFeedbackCounts(
    typeof calibrationRoot === 'string' && calibrationRoot ? calibrationRoot : null,
    opts,
  );
  for (const issue of issues) {
    const calibration = calibrateIssue(issue.code, feedback.get(issue.code));
    if (calibration) issue.calibration = calibration;
  }
  if (issues.some((i) => i.calibration)) {
    const levelRank = (lvl: ReviewIssue['level']): number => (lvl === 'error' ? 0 : lvl === 'warn' ? 1 : 2);
    issues.sort((a, b) => {
      const level = levelRank(a.level) - levelRank(b.level);
      if (level !== 0) return level;
      const pa = a.calibration?.probability ?? -1;
      const pb = b.calibration?.probability ?? -1;
      return pb - pa;
    });
  }
  const errors = issues.filter((i) => i.level === 'error').length;
  const calibratedCodes = issues.filter((i) => i.calibration).length;
  const calibratedSamples = issues.reduce((sum, i) => sum + (i.calibration?.samples ?? 0), 0);
  return {
    ok: errors === 0,
    issues,
    counts: { files: files.size, ops: (ops || []).length, hunks, errors, warnings: issues.filter((i) => i.level === 'warn').length },
    ...(calibratedCodes > 0
      ? { calibration: { codes: calibratedCodes, samples: calibratedSamples, source: 'feedback-posterior' } }
      : {}),
  };
}

/** Render a review report as terse text a harness (or a human) can read. */
export function reviewText(report: ReviewReport | null | undefined): string {
  if (!report || !report.issues?.length) {
    return `review: clean (${report?.counts?.ops ?? 0} ${(report?.counts?.ops ?? 0) === 1 ? 'op' : 'ops'}, ${report?.counts?.hunks ?? 0} ${(report?.counts?.hunks ?? 0) === 1 ? 'hunk' : 'hunks'})`;
  }
  const lines = [`review: ${report.ok ? 'ok with warnings' : 'problems found'} (${report.counts.errors} error${report.counts.errors === 1 ? '' : 's'}, ${report.counts.warnings} warning${report.counts.warnings === 1 ? '' : 's'})`];
  for (const i of report.issues) {
    const where = i.path ? `${i.path}: ` : '';
    const calibrated = i.calibration
      ? ` [P(real problem)=${i.calibration.probability.toFixed(2)} n=${i.calibration.samples}]`
      : '';
    lines.push(`  [${i.level}] ${i.code}: ${where}${i.message}${calibrated}`);
  }
  return lines.join('\n');
}
