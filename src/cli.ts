#!/usr/bin/env node
// Thaum CLI. Pure reuse of the same modules the server uses, so a diff can be
// inspected, reviewed, normalized, reversed, undone or applied without a
// harness.
//
//   thaum serve [--port 8787] [--host 127.0.0.1]
//   thaum apply patch.diff [--root .] [--dry-run] [--prefer patch|edit|bash]
//                          [--print-diff] [--json] [--force]
//   thaum reverse patch.diff [--json]
//   thaum undo [--apply] [--root .] [--json]
//   thaum recover [--txn <id>] [--roll-forward] [--force] [--root .]
//   thaum normalize messy.txt [--explain]
//   thaum parse patch.diff [--explain] [--json]
//   thaum review patch.diff [--json]
//   thaum init
//   thaum --print-config | --version

import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { resolve, join, relative, isAbsolute } from 'node:path';
import { config, MODELS } from './config.js';
import { repoFile } from './paths.js';
import { normalizeText } from './normalize.js';
import { parseAny } from './diff-parser.js';
import type { Op } from './types.js';
import { buildPlan, optimizePlan } from './plan.js';
import { buildDependencyGraph, composePatches, type PatchSet } from './conflict.js';
import type { RefactorResult } from './refactor.js';
import { touchedPaths, type CalculusState } from './calculus.js';
import { planCalls, canonicalPatch, toUnified, DEFAULT_TOOLS } from './tool-adapter.js';
import type { PlanResult } from './tool-adapter.js';

/** argv after parsing: `_` is always present, so commands index it directly. */
type ParsedArgs = Opts & { _: string[] };
import { reviewOps, reviewText } from './review.js';
import { auditOps } from './safety.js';
import { reverseOps } from './reverse.js';
import { applyOpsToDisk, recoverLast, auditJournal, journalEntries, replayJournal, repairJournalWithEcc } from './apply.js';
import {
  resolveUnresolved, applySelections, selectFromPicks, describeQuestions, unresolvedOps,
} from './resolve.js';
import { lastConfirmed, rememberApplied, confirmAllPending, undoTargets } from './history.js';
import { pickFreePort, portCandidates } from './ports.js';
import { parseReleaseRequest } from './release.js';
import { friendlyCliFailure, friendlySnag, logText, statusLine } from './voice.js';
import { auditLearning } from './learn-store.js';
import { plural } from './plural.js';
import { eraseEchoedInterrupt } from './terminal.js';

/**
 * The command modules are loaded on demand.
 *
 * `thaum --version` and `thaum --help` used to parse and compile the whole
 * module graph — the HTTP server, the refactoring algebra, metrics, the daemon —
 * to print one line and exit. Each of these is a dynamic import inside the one
 * command that needs it, so the trivial commands pay for config and paths only.
 */
const lazy = {
  server: () => import('./server.js'),
  refactor: () => import('./refactor.js'),
  metrics: () => import('./metrics.js'),
  learn: () => import('./learn.js'),
  state: () => import('./state.js'),
  behavior: () => import('./behavior-store.js'),
  causal: () => import('./causal.js'),
  daemon: () => import('./daemon.js'),
  codeIntel: () => import('./code-intel.js'),
  secrets: () => import('./secrets.js'),
  release: () => import('./release.js'),
  changeReview: () => import('./change-review.js'),
};

const pkg = JSON.parse(readFileSync(repoFile('package.json'), 'utf8'));

const HELP = `thaum ${pkg.version} - deterministic diff -> harness tool calls

usage:
  thaum serve [--port N] [--host H]       start the OpenAI-compatible server
  thaum apply <file|-> [options]          parse, review and apply a diff on disk
  thaum reverse <file|->                  print the reverse patch
  thaum undo [--apply]                    invert the last confirmed patch
  thaum recover [--txn <id>] [--roll-forward] [--force]
                                          recover the last/selected apply (rollback by default; --roll-forward completes post-state)
  thaum audit [--repair]                  verify the journal and metrics hash chains (--repair uses RS row parity)
  thaum replay                            re-derive every journaled edit from its backup
  thaum stats [--json]                    show the local metrics ledger summary
  thaum posterior [--min-trials N] [--json]
                                          show exact repair posteriors from recorded tool verdicts
  thaum state [--session <id>] [--json]   show in-memory state machines (pending, memory, history)
  thaum learn [--dry-run|--accept <pid|N>] [--mine-history|--no-mine-history] [--commits N] [--min-sources N]
                                          propose signed learning changes from ledger + history-mined rewrite rules
  thaum feedback ok|bad                   tag this install's last verdict
  thaum behavior [summary|train|recommend <context> <action...>] [--root .] [--json]
                                          inspect/rebuild behaviorist conditioning and choose a response
  thaum normalize <file|-> [--explain]    print the cleaned-up diff
  thaum parse <file|-> [--explain]        print format, ops and planned calls
  thaum review <file|->                   deterministic lint of the diff
  thaum review-changes [--root .] [--json]
                                          deterministic review of the current working-tree diff
  thaum plan <file|-> [--optimize]        build and print a PatchPlan IR (digest, conditions)
  thaum conflict <diff>...                prove patch independence or report conflict witnesses
  thaum refactor rename <file> <from> <to>
  thaum refactor extract <file> <start> <end> <name> [--params a,b]
  thaum refactor inline <file> <name>     symbolic refactorings (certificate + inverse)
  thaum ask "<question>" [--root .] [--file path] [--json]
                                          answer a codebase fact question from the symbolic index
  thaum causal <model.json> [--kind observe|intervene|counterfactual|identify|do-calculus]
               [--x X] [--y Y] [--value v] [--do JSON] [--evidence JSON]
               [--observed A,B] [--rule 1|2|3] [--x-set A,B] [--z-set C,D] [--w E]
                                          exact causal query over a structural causal model (read-only)
  thaum bump [major|minor|patch|to <ver>] [--all] [--force] [--dry-run] [--json]
                                          bump package versions and sync manifests/lockfiles
  thaum ship [--major|--minor|--patch|--to <ver>] [--all] [--dry-run] [--json]
                                          prepare version bump, changelog and release steps
  thaum secret set <name> [--kind ssh-password] [--scope user|project] [--stdin]
  thaum secret get <name> [--reveal]      encrypted credential vault (never stores plaintext)
  thaum secret list | describe | remove <name>
  thaum init                              scaffold thaum.json and .gitignore
  thaum --print-config                    show effective configuration
  thaum --version

options:
  --root <dir>      repository root (also accepts absolute paths inside it)
  --prefer <mode>   auto | patch | edit | bash
  --dry-run         parse and plan, do not write
  --print-diff      print a git-apply-able unified diff instead of writing
  --apply           with undo: write the inverse to disk
  --json            machine-readable output
  --explain         include normalization decisions
  --force           apply despite review errors, and allow overwriting files
  --pick <path>     answer "which file?" when a pathless diff matches several
  --expect-hash <path>=<sha1>
                    refuse to write unless the file still has those bytes
                    (path=absent asserts the file must not exist yet)
  --actor <name>    who is applying this (recorded in the journal)
  --request <label> the request this edit serves (recorded in the journal)
  -h, --help        this text`;

function parseArgs(argv: string[]): ParsedArgs {
  const opts: ParsedArgs = { _: [] };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    // Every flag that takes a value asks for it here, so a flag at the end of the
    // line is a usage error instead of a silent `undefined` (which used to become
    // the literal path "undefined" or port NaN downstream).
    const value = (): string => {
      const v = argv[i + 1];
      if (v === undefined || v.startsWith('--')) fail(`${a} needs a value`, 2);
      i += 1;
      return v;
    };
    if (a === '--root') opts.root = value();
    else if (a === '--file') opts.file = value();
    else if (a === '--prefer') opts.prefer = value();
    else if (a === '--port') opts.port = Number(value());
    else if (a === '--host') opts.host = value();
    else if (a === '--dry-run') opts.dryRun = true;
    else if (a === '--print-diff') opts.printDiff = true;
    else if (a === '--apply') opts.apply = true;
    else if (a === '--accept') opts.accept = value();
    else if (a === '--min-evidence') opts.minEvidence = Number(value());
    else if (a === '--mine-history') opts.mineHistory = true;
    else if (a === '--no-mine-history') opts.mineHistory = false;
    else if (a === '--commits') opts.maxCommits = Number(value());
    else if (a === '--min-sources') opts.minSources = Number(value());
    else if (a === '--max-candidates') opts.maxCandidates = Number(value());
    else if (a === '--json') opts.json = true;
    else if (a === '--repair') opts.repair = true;
    else if (a === '--optimize') opts.optimize = true;
    else if (a === '--write') opts.write = true;
    else if (a === '--allow-exported') opts.allowExported = true;
    else if (a === '--allow-warnings') opts.allowWarnings = true;
    else if (a === '--params') opts.params = value();
    else if (a === '--explain') opts.explain = true;
    else if (a === '--force') opts.force = true;
    else if (a === '--allow-generated') opts.allowGenerated = true;
    else if (a === '--actor') opts.actor = value();
    else if (a === '--request') opts.request = value();
    else if (a === '--session') opts.sessionId = value();
    else if (a === '--txn') opts.txn = value();
    else if (a === '--reason') opts.reason = value();
    else if (a === '--call') opts.call = value();
    else if (a === '--window') opts.proposalWindow = Number(value());
    else if (a === '--min-trials') opts.minTrials = Number(value());
    else if (a === '--export') opts.exportFile = value();
    else if (a === '--import') opts.importFile = value();
    else if (a === '--roll-forward' || a === '--forward') opts.rollForward = true;
    else if (a === '--kind') opts.kind = value();
    else if (a === '--x') opts.x = value();
    else if (a === '--y') opts.y = value();
    else if (a === '--z') opts.z = value();
    else if (a === '--w') opts.w = value();
    else if (a === '--evidence') opts.evidence = value();
    else if (a === '--do') opts.do = value();
    else if (a === '--observed') opts.observed = value();
    else if (a === '--rule') opts.rule = value();
    else if (a === '--x-set') opts.xSet = value();
    else if (a === '--y-set') opts.ySet = value();
    else if (a === '--z-set') opts.zSet = value();
    else if (a === '--scope') opts.scope = value();
    else if (a === '--value') opts.value = value();
    else if (a === '--vault') opts.vaultFile = value();
    else if (a === '--reveal') opts.reveal = true;
    else if (a === '--stdin') opts.stdin = true;
    else if (a === '--expect-hash') {
      opts.expect = opts.expect || [];
      opts.expect.push(value());
    }
    else if (a === '--pick') {
      opts.pick = opts.pick || [];
      opts.pick.push(value());
    }
    else if (a === '--major' || a === '--minor' || a === '--patch'
      || a === '--premajor' || a === '--preminor' || a === '--prepatch' || a === '--prerelease') {
      opts.bumpKind = a.slice(2);
    }
    else if (a === '--to') opts.toVersion = value();
    else if (a === '--pre' || a === '--preid') opts.preId = value();
    else if (a === '--all') opts.all = true;
    else if (a === '--changelog') opts.changelog = true;
    else if (a === '--no-changelog') opts.noChangelog = true;
    else if (a === '--print-config') opts.printConfig = true;
    else if (a === '-v' || a === '--version') opts.version = true;
    else if (a === '-h' || a === '--help') opts.help = true;
    else opts._.push(a);
  }
  return opts;
}

function readInput(file: unknown): string {
  if (!file || file === '-') {
    try {
      return readFileSync(0, 'utf8');
    } catch (err) {
      fail(`I couldn't read from stdin: ${(err as Error).message}`, 1, 'Pipe a file into the command instead, or pass a file path.');
    }
  }
  try {
    return readFileSync(resolve(String(file)), 'utf8');
  } catch (err) {
    const e = err as NodeJS.ErrnoException;
    const why = e.code === 'ENOENT'
      ? `I couldn't find "${String(file)}" — check the path and try again`
      : e.code === 'EACCES' || e.code === 'EPERM'
        ? `I don't have permission to read "${String(file)}" — check the file permissions and try again`
        : e.code === 'EISDIR'
          ? `"${String(file)}" is a folder, not a file`
          : `I couldn't read "${String(file)}": ${e.message}`;
    fail(why, 1, 'Pass the path to a file that exists and is readable, or use `-` for stdin.');
  }
}

/**
 * `--expect-hash path=sha1` (repeatable). The value is the sha1 of the bytes the
 * plan was written against; `path=absent` asserts the file must not exist yet.
 */
function expectationEntries(opts: ParsedArgs): Map<string, string> {
  const out = new Map<string, string>();
  for (const raw of opts.expect || []) {
    const s = String(raw || '');
    const at = s.lastIndexOf('=');
    if (at <= 0) fail(`--expect-hash needs path=sha1 or path=absent (got "${s}")`, 2);
    const path = s.slice(0, at).replace(/\\/g, '/').replace(/^\.\//, '');
    const want = s.slice(at + 1).trim().toLowerCase();
    if (!want) fail(`--expect-hash needs a hash for ${path} (or \`absent\`)`, 2);
    out.set(path, want);
  }
  return out;
}

function fail(message: unknown, code = 1, hint?: string): never {
  process.stderr.write(friendlyCliFailure(message, { code, hint }));
  process.exit(code);
}

function effectiveConfig(opts: Opts): Opts {
  return {
    ...config,
    ...(opts.root ? { root: opts.root } : {}),
    ...(opts.prefer ? { prefer: opts.prefer } : {}),
  };
}

const countLines = (value: unknown): number => (value ? String(value).split('\n').length : 0);

/** Collapse a value to one readable line, truncated at `max`. */
const oneLine = (value: unknown, max = 90): string => {
  const text = String(value ?? '').replace(/\s+/g, ' ').trim();
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
};

/** One planned call in the words a person would use. */
function describeCall(name: string, args: Record<string, unknown>): string {
  const path = args.path ?? args.file_path ?? args.file;
  const where = path ? String(path) : '(no path)';
  switch (name) {
    case 'edit':
      return `edit ${where} — replace ${plural(countLines(args.oldString), 'line')} with ${countLines(args.newString)}`;
    case 'write':
      return `write ${where} — ${plural(countLines(args.content), 'line')}`;
    case 'read':
      return `read ${where}`;
    case 'list':
      return `list ${oneLine(args.path ?? args.dir ?? '.')}`;
    case 'glob':
      return `find files matching ${oneLine(args.pattern)}`;
    case 'grep':
      return `search for ${oneLine(args.pattern)}`;
    case 'bash':
      return `bash: ${oneLine(args.command)}`;
    case 'patch':
    case 'apply_patch':
      return `patch — ${plural(countLines(args.patchText ?? args.patch), 'line')} of unified diff`;
    default:
      return `${name} ${oneLine(JSON.stringify(args), 120)}`;
  }
}

function planLines(parsed: ParseResult, plan: PlanResult): string {
  const ops = parsed.ops.length;
  const calls = plan.calls.length;
  const lines = [
    `format: ${parsed.format}  ops: ${ops}  strategy: ${plan.strategy}`,
    `plan: ${calls} call${calls === 1 ? '' : 's'}${ops ? ` for ${ops} operation${ops === 1 ? '' : 's'}` : ''}`,
  ];
  for (const c of plan.calls) lines.push(`  ${describeCall(c.name, c.args)}`);
  for (const w of parsed.warnings) lines.push(`warning: ${w}`);
  for (const n of plan.notes) lines.push(`note: ${n}`);
  return lines.join('\n');
}

function cmdApply(opts: ParsedArgs) {
  const file = opts._[1];
  if (!file) fail('apply needs a patch file, or `-` to read stdin');
  const cfg = effectiveConfig(opts);
  const raw = readInput(file);
  const parsed = parseAny(normalizeText(raw, cfg), cfg);
  if (!parsed.ops.length) {
    fail(
      'no hunks found in that input — send a unified diff, a search/replace block, '
      + 'or hunks under a `File: <path>` header (`thaum parse` shows what I read)',
    );
  }

  // A hunk pasted without a path is located by its content. Several matches need
  // an explicit --pick, so a script can never edit the wrong file.
  let ops = parsed.ops;
  if (unresolvedOps(ops).length) {
    const res = resolveUnresolved(ops, { opts: { ...cfg, root: opts.root || cfg.root } });
    for (const w of res.warnings) process.stderr.write(`note: ${w}\n`);
    for (const u of res.unresolved) process.stderr.write(`note: could not locate the change target: ${u.reason}\n`);
    if (res.questions.length) {
      const chosen = selectFromPicks(opts.pick || [], res.questions);
      if (!chosen.size) {
        process.stderr.write(`${describeQuestions(res.questions)}\n`);
        fail('the patch matches more than one place; re-run with --pick <path> (or add a `File: <path>` header)', 2);
      }
      const selected = applySelections(ops, res.questions, chosen);
      for (const w of selected.warnings) process.stderr.write(`note: ${w}\n`);
      ops = selected.ops;
    } else {
      ops = res.ops;
    }
    if (unresolvedOps(ops).length) {
      fail('could not tell which file to edit; add a `File: <path>` header above the diff', 2);
    }
  }
  if (!ops.length) fail('nothing to apply after resolving the patch');

  const report = reviewOps(ops, cfg);
  const audit = auditOps(ops, cfg);
  for (const w of audit.warnings) process.stderr.write(`warning: ${w}\n`);
  const plan = planCalls(ops, DEFAULT_TOOLS, cfg);

  if (opts.printDiff) {
    const notes: string[] = [];
    process.stdout.write(toUnified(ops, notes));
    for (const n of [...notes, ...parsed.warnings]) process.stderr.write(`note: ${n}\n`);
    return;
  }

  if (!report.ok && !opts.force) {
    process.stderr.write(`${reviewText(report)}\n`);
    fail('review found problems; re-run with --force to apply anyway', 2);
  }
  if (audit.blocking.length && !opts.force) {
    fail(`refusing to write: ${audit.blocking.join('; ')}`, 2);
  }

  const root = opts.root || cfg.root || process.cwd();
  const result = applyOpsToDisk(ops, {
    root,
    dryRun: opts.dryRun === true,
    force: opts.force === true,
    fuzzy: cfg.fuzzyReanchor === true,
    allowGenerated: cfg.allowGenerated === true || opts.allowGenerated === true,
    allowPaths: cfg.allowPaths || opts.allowPaths,
    expectHashes: expectationEntries(opts),
    actor: opts.actor == null ? 'cli' : String(opts.actor),
    request: opts.request == null ? null : String(opts.request),
  });

  if (opts.json) {
    process.stdout.write(`${JSON.stringify({ format: parsed.format, ops, plan, review: report, audit, result }, null, 2)}\n`);
  } else {
    process.stdout.write(`${planLines(parsed, plan)}\n`);
    const verb = (action: unknown, dry: boolean): string => {
      const a = String(action);
      if (a === 'edit') return dry ? 'would edit' : 'edited';
      if (a === 'create') return dry ? 'would create' : 'created';
      if (a === 'write') return dry ? 'would write' : 'wrote';
      if (a === 'delete') return dry ? 'would delete' : 'deleted';
      if (a === 'rename') return dry ? 'would rename' : 'renamed';
      if (a === 'already-applied') return 'already up to date';
      if (a === 'would-edit') return 'would edit (file missing)';
      return dry ? `would ${a}` : a;
    };
    let unchanged = 0;
    for (const r of result.results) {
      if (r.action === 'already-applied') unchanged += 1;
      const target = r.path || `${r.from} → ${r.to}`;
      const hunks = Number(r.hunks) > 0 ? ` (${r.hunks} hunk${Number(r.hunks) === 1 ? '' : 's'})` : '';
      process.stdout.write(`  ${verb(r.action, opts.dryRun === true)} ${target}${hunks}\n`);
    }
    for (const e of result.errors) process.stderr.write(`${statusLine('error', `  could not apply: ${e}`, process.stderr)}\n`);
    if (result.errors.length) process.stderr.write(`${statusLine('info', '  Try: re-read the file and try again, or run `thaum recover --root .` if a previous apply was interrupted.', process.stderr)}\n`);
    const excludedRows = result.results.filter((r) => r.action === 'excluded');
    if (result.applied === 0 && excludedRows.length && result.results.every((r) => r.action === 'excluded')) {
      process.stdout.write(`No changes were applied — I left these excluded targets untouched: ${excludedRows.map((r) => `${r.path || ''} (${r.role || 'excluded'})`).join(', ')}. Pass --allow-generated if you meant to edit one.\n`);
    } else {
      const said = opts.dryRun ? (result.planned ?? 0) : result.applied;
      const summary = `${opts.dryRun ? 'Dry run: would apply' : 'Done: applied'} ${said} change${said === 1 ? '' : 's'} under ${root}`;
      process.stdout.write(`${statusLine(result.applied ? 'ok' : 'info', `${summary}${unchanged ? `, ${unchanged} already up to date` : ''}`, process.stdout)}\n`);
    }
  }
  // A conflict is its own outcome: nothing was written because the plan went
  // stale, which a caller must not confuse with a failed apply of a fresh plan.
  if (result.conflicts?.length) process.exit(2);
  if (result.errors.length) process.exit(1);
  if (!opts.dryRun) {
    rememberApplied(parsed.normalized, parsed.ops);
    const mutated = result.results
      .filter((r) => r.action !== 'already-applied' && r.action !== 'would-edit')
      .map((r) => (r.path ?? r.to ?? '') as string)
      .filter((p): p is string => !!p);
    confirmAllPending(mutated);
  }
}

function cmdReverse(opts: ParsedArgs) {
  const file = opts._[1];
  if (!file) fail('reverse needs a file (or - for stdin)');
  const cfg = effectiveConfig(opts);
  const parsed = parseAny(normalizeText(readInput(file), cfg), cfg);
  const reversed = reverseOps(parsed.ops);
  if (!reversed.ops.length) fail(`nothing to reverse\n${reversed.warnings.join('\n')}`);
  if (opts.json) {
    process.stdout.write(`${JSON.stringify({ ops: reversed.ops, warnings: reversed.warnings }, null, 2)}\n`);
    return;
  }
  process.stdout.write(canonicalPatch(reversed.ops, []));
  for (const w of reversed.warnings) process.stderr.write(`warning: ${w}\n`);
}

function cmdUndo(opts: ParsedArgs) {
  const cfg = effectiveConfig(opts);
  const last = lastConfirmed();
  if (!last) {
    fail('no confirmed patch to undo in this process (set historyFile in thaum.json to persist across runs)');
  }
  const reversed = reverseOps(undoTargets(last).ops);
  if (!reversed.ops.length) fail(`nothing to undo\n${reversed.warnings.join('\n')}`);

  if (opts.apply) {
    const root = opts.root || cfg.root || process.cwd();
    // The transaction being undone is the newest one in the journal: recording
    // it as a parent is what makes "which edit did this undo?" answerable.
    const recent = journalEntries(root);
    const parentTxn = recent.length ? String(recent[recent.length - 1].txn || '') : '';
    const result = applyOpsToDisk(reversed.ops, {
      root,
      force: true,
      fuzzy: cfg.fuzzyReanchor === true,
      actor: opts.actor == null ? 'cli' : String(opts.actor),
      request: opts.request == null ? null : String(opts.request),
      parents: parentTxn ? [parentTxn] : [],
    });
    if (opts.json) {
      process.stdout.write(`${JSON.stringify({ ops: reversed.ops, result }, null, 2)}\n`);
    } else {
      for (const r of result.results) process.stdout.write(`  ${r.action} ${r.path || `${r.from} -> ${r.to}`}\n`);
      for (const e of result.errors) process.stderr.write(`${statusLine('error', `  could not undo: ${e}`, process.stderr)}\n`);
      if (result.errors.length) process.stderr.write(`${statusLine('info', '  Try: read the file again and check nothing else changed it, then retry the undo.', process.stderr)}\n`);
    }
    if (result.errors.length) process.exit(1);
    return;
  }

  if (opts.json) {
    process.stdout.write(`${JSON.stringify({ ops: reversed.ops, warnings: reversed.warnings }, null, 2)}\n`);
    return;
  }
  process.stdout.write(canonicalPatch(reversed.ops, []));
  for (const w of reversed.warnings) process.stderr.write(`warning: ${w}\n`);
}

function cmdRecover(opts: ParsedArgs) {
  const root = opts.root || process.cwd();
  // Default recovery rolls back pre-images; --force allows clobbering newer
  // work, --txn selects an older transaction, and --roll-forward completes the
  // recorded post-state instead.
  const result = recoverLast(root, {
    force: opts.force === true,
    ...(opts.txn == null ? {} : { txn: String(opts.txn) }),
    rollForward: opts.rollForward === true,
  });
  if (opts.json) {
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
  } else {
    for (const r of result.results) process.stdout.write(`  ${r.action} ${r.path}\n`);
    for (const d of result.drift) {
      const why = d.unreadable ? `unreadable (${d.unreadable})` : `the journal recorded ${d.expected ?? '(absent)'}, the file is ${d.actual ?? '(absent)'}`;
      process.stdout.write(`  drift ${d.path}: ${why}\n`);
    }
    for (const e of result.errors) process.stderr.write(`${statusLine('error', `  could not recover: ${e}`, process.stderr)}\n`);
    if (result.errors.length) process.stderr.write(`${statusLine('info', '  Try: inspect the files above, then re-run with `--force` or choose the exact transaction with `--txn <id>`.', process.stderr)}\n`);
    process.stdout.write(`${statusLine(result.errors.length ? 'info' : 'ok', `recovered ${plural(result.restored, 'file')}${result.txn ? ` from transaction ${result.txn}` : ''}${result.rollForward ? ' (rolled forward)' : ''}${result.forced ? ' (forced)' : ''}`, process.stdout)}\n`);
  }
  if (result.errors.length) process.exit(1);
}

async function cmdAudit(opts: ParsedArgs) {
  const root = opts.root || process.cwd();
  const repair = opts.repair ? repairJournalWithEcc(root) : null;
  const journal = auditJournal(root);
  const { auditMetrics } = await lazy.metrics();
  const metrics = auditMetrics(root);
  const learning = auditLearning(root);
  const ok = journal.ok && metrics.ok && learning.ok;
  const entries = journalEntries(root);
  const last = entries.length ? entries[entries.length - 1] : null;
  const lastTxn = last
    ? {
      txn: String(last.txn ?? ''),
      actor: String(last.actor ?? 'unknown'),
      request: last.request == null ? null : String(last.request),
      files: entries.filter((e) => e.txn === last.txn).length,
      at: String(last.at ?? ''),
    }
    : null;
  if (opts.json) {
    process.stdout.write(`${JSON.stringify({ ...journal, journal, metrics, learning, ok, lastTxn, ...(repair ? { repair } : {}) }, null, 2)}\n`);
  } else {
    if (repair) {
      process.stdout.write(`repair: ${repair.ok ? 'ok' : 'incomplete'} (${plural(repair.repaired, 'row')} restored in ${plural(repair.files.length, 'file')})${repair.errors.length ? ` — ${repair.errors.join('; ')}` : ''}\n`);
    }
    const readErrors = journal.errors?.length || 0;
    process.stdout.write(`journal: ${journal.ok
      ? `ok (${journal.entries} entries${journal.truncatedTail ? ', torn final line ignored' : ''})`
      : readErrors
        ? `UNREADABLE (${plural(readErrors, 'bad line')}, first at ${journal.errors?.[0]?.file}:${journal.errors?.[0]?.line})`
        : `BROKEN at entry ${journal.at}`}\n`);
    process.stdout.write(`metrics: ${metrics.ok ? `ok (${metrics.entries} entries)` : `BROKEN at entry ${metrics.at}`}\n`);
    process.stdout.write(`learning: ${learning.ok ? `ok (${learning.entries} entries)` : `BROKEN (${learning.error || 'corrupt learning store'})`}\n`);
    if (lastTxn) {
      const request = lastTxn.request ? ` for ${lastTxn.request}` : '';
      process.stdout.write(`last txn: ${lastTxn.txn} by ${lastTxn.actor}${request} (${plural(lastTxn.files, 'file')}, ${lastTxn.at})\n`);
    }
  }
  if (!ok) {
    process.stderr.write(`${statusLine('warn', '  Try: `thaum audit --root . --json` shows the first broken entry; inspect `.thaum/journal.jsonl`, `.thaum/metrics.jsonl` and `.thaum/learning.jsonl` before applying again.', process.stderr)}\n`);
    process.exit(1);
  }
}

function cmdReplay(opts: ParsedArgs) {
  const cfg = effectiveConfig(opts);
  const root = opts.root || cfg.root || process.cwd();
  const report = replayJournal(root);
  if (opts.json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
    if (!report.ok) process.exit(1);
    return;
  }
  for (const r of report.rows) {
    const status = r.note ? `skipped (${r.note})` : r.ok ? 'replayed' : 'MISMATCH';
    process.stdout.write(`  ${status} ${r.path} [${r.op}] in ${r.txn}\n`);
  }
  for (const d of report.drift) {
    process.stdout.write(`  drift ${d.path}: the journal says ${d.expected}, the file is ${d.actual ?? '(absent)'}\n`);
  }
  const chain = report.chain ? 'chain ok' : 'CHAIN BROKEN';
  process.stdout.write(
    `${chain}; ${plural(report.txns, 'transaction')}, ${report.checked} replayed, `
    + `${report.skipped} skipped, ${report.drift.length} drifted\n`,
  );
  if (!report.ok) {
    process.stderr.write(`${statusLine('warn', '  Try: compare the drifted files with their backups in `.thaum/`, then run `thaum recover --root .` or `--txn <id>` if you need to restore one.', process.stderr)}\n`);
    process.exit(1);
  }
}

async function cmdStats(opts: ParsedArgs) {
  const root = opts.root || process.cwd();
  const { summary: metricsSummary, auditMetrics } = await lazy.metrics();
  const summary = metricsSummary(root);
  const audit = auditMetrics(root);
  if (opts.json) {
    process.stdout.write(`${JSON.stringify({ summary, audit }, null, 2)}\n`);
    return;
  }
  process.stdout.write(`metrics: ${plural(summary.entries, 'row')} in .thaum/metrics.jsonl (chain ${audit.ok ? 'ok' : 'BROKEN'})\n`);
  for (const row of summary.counts) process.stdout.write(`  ${row.count}\t${row.key}\n`);
}

async function cmdPosterior(opts: ParsedArgs) {
  const root = opts.root || process.cwd();
  const p = await import('./posterior.js');
  const batch = p.verdictsFromMetricsFile(p.verdictsDefaultPath(root));
  const buckets = p.countsByBucket(batch.rows, (r) => p.repairBucket(r.kind, r.reason));
  const minTrials = Number.isFinite(opts.minTrials) && opts.minTrials >= 0
    ? opts.minTrials
    : p.DEFAULT_POLICY.minTrials;
  const policy = { ...p.DEFAULT_POLICY, minTrials };
  const rows = [...buckets.entries()]
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([bucket, counts]) => {
      const post = p.measureFromCounts(bucket, counts, { digest: batch.digest, badLines: batch.badLines });
      const d = p.decide(post, policy);
      return {
        bucket,
        successes: counts.successes.toString(),
        trials: counts.trials.toString(),
        status: post.status,
        p: post.status === 'measured' ? `${post.p.num}/${post.p.den}` : 'unknown',
        probability: post.status === 'measured' ? p.formatRational(post.p) : 'unknown',
        decision: d.action,
        why: d.why,
        header: p.posteriorHeader(post, d),
      };
    });
  if (opts.json) {
    process.stdout.write(`${JSON.stringify({
      file: batch.file,
      missing: batch.missing,
      digest: batch.digest,
      badLines: batch.badLines,
      buckets: rows,
    }, null, 2)}\n`);
    return;
  }
  if (batch.missing) {
    process.stdout.write(`no metrics ledger at ${batch.file} yet; no verdicts measured\n`);
    return;
  }
  if (batch.badLines > 0) {
    process.stderr.write(`${statusLine('warn', `  ${plural(batch.badLines, 'damaged metrics line')} were counted and skipped.`, process.stderr)}\n`);
  }
  if (!rows.length) {
    process.stdout.write(`no tool verdicts recorded in ${batch.file} yet\n`);
    return;
  }
  for (const row of rows) {
    process.stdout.write(`${row.bucket}  ${row.successes}/${row.trials}  ${row.probability}  ${row.decision}\n`);
  }
}

async function cmdState(opts: ParsedArgs) {
  const { buildStateSnapshot, describeState } = await lazy.state();
  const snapshot = buildStateSnapshot({
    ...config,
    sessionId: typeof opts.sessionId === 'string' && opts.sessionId ? opts.sessionId : 'default',
  });
  if (opts.json) {
    process.stdout.write(`${JSON.stringify(snapshot, null, 2)}\n`);
    return;
  }
  process.stdout.write(`${describeState(snapshot)}\n`);
}

async function cmdLearn(opts: ParsedArgs) {
  const root = opts.root || process.cwd();
  const minEvidence = Number.isFinite(opts.minEvidence) ? opts.minEvidence : undefined;
  const proposalWindow = Number.isFinite(opts.proposalWindow) ? opts.proposalWindow : undefined;
  const learnOpts = {
    ...(minEvidence !== undefined ? { minEvidence } : {}),
    ...(proposalWindow !== undefined ? { proposalWindow } : {}),
    ...(opts.mineHistory !== undefined ? { mineHistory: opts.mineHistory } : {}),
    ...(Number.isFinite(opts.maxCommits) ? { maxCommits: opts.maxCommits } : {}),
    ...(Number.isFinite(opts.minSources) ? { minSources: opts.minSources } : {}),
    ...(Number.isFinite(opts.maxCandidates) ? { maxCandidates: opts.maxCandidates } : {}),
  };
  if (opts.exportFile) {
    const { exportLearningBundle } = await import('./adaptation.js');
    try {
      const bundle = exportLearningBundle(root, learnOpts);
      writeFileSync(String(opts.exportFile), `${JSON.stringify(bundle, null, 2)}\n`);
      process.stdout.write(`exported ${plural(bundle.entries.length, 'signed lesson')} to ${opts.exportFile} (fingerprint ${bundle.fingerprint}, chain head ${bundle.chainHead || 'empty'})\n`);
    } catch (err) {
      fail(`I couldn't export the learning bundle (${(err as Error).message})`, 1, 'Run `thaum audit --root .` to check the learning store, then try again.');
    }
    return;
  }
  if (opts.importFile) {
    const { importLearningBundle } = await import('./adaptation.js');
    let bundle: unknown;
    try {
      bundle = JSON.parse(readFileSync(String(opts.importFile), 'utf8'));
    } catch (err) {
      fail(`I couldn't read the learning bundle ${opts.importFile} (${(err as Error).message})`, 1, 'Check the file path and that it contains a JSON lesson bundle.');
      return;
    }
    const imported = importLearningBundle(root, bundle, learnOpts);
    if (opts.json) process.stdout.write(`${JSON.stringify(imported, null, 2)}\n`);
    else if (!imported.ok) fail(`I couldn't import that lesson bundle: ${imported.errors.join('; ')}`, 1, 'Make sure the bundle was exported by `thaum learn --export` and was not modified.');
    else process.stdout.write(`imported ${plural(imported.accepted, 'lesson')}, skipped ${imported.skipped} already-present; signature verified (fingerprint ${imported.fingerprint})${imported.txn ? ` · transaction ${imported.txn}` : ''}\n`);
    if (!imported.ok) process.exitCode = 1;
    return;
  }
  if (opts.accept) {
    const { accept } = await lazy.learn();
    let signed: Awaited<ReturnType<typeof accept>>;
    try {
      signed = accept(root, opts.accept, learnOpts);
    } catch (err) {
      fail((err as Error).message, 1, 'Run `thaum learn` to inspect proposals and their proof checks; only proven proposals can be signed.');
      return;
    }
    if (opts.json) {
      process.stdout.write(`${JSON.stringify(signed, null, 2)}\n`);
      return;
    }
    process.stdout.write(`accepted proposal ${signed.id}: ${signed.key}=${JSON.stringify(signed.value)} -> ${signed.file}\n`);
    if (signed.txn) {
      process.stdout.write(`transaction ${signed.txn} recorded by learn (${plural(signed.inverse?.length || 0, 'inverse op')}; \`thaum recover --root .\` can roll it back)\n`);
    }
    return;
  }
  const [{ propose, learnText }, { summary: metricsSummary }] = await Promise.all([lazy.learn(), lazy.metrics()]);
  const proposals = propose(root, learnOpts);
  const total = metricsSummary(root).entries;
  if (opts.json) {
    process.stdout.write(`${JSON.stringify({ proposals, total }, null, 2)}\n`);
    return;
  }
  process.stdout.write(`${learnText(proposals, total)}\n`);
}

async function cmdFeedback(opts: ParsedArgs) {
  const value = String(opts._[1] || '').toLowerCase();
  if (value !== 'ok' && value !== 'bad') fail("feedback needs 'ok' or 'bad'");
  const root = opts.root || process.cwd();
  const txn = opts.txn != null ? String(opts.txn) : '';
  const call = opts.call != null ? String(opts.call) : '';
  const reason = opts.reason != null ? String(opts.reason) : '';
  if (txn) {
    const { readJournal } = await import('./journal.js');
    const found = readJournal(root).entries.some((e) => String(e.txn ?? '') === txn);
    if (!found) {
      fail(`I couldn't find transaction ${txn} in this repository's journal`, 1, 'Run `thaum audit --root . --json` to see the recorded transactions.');
    }
  }
  const { recordFeedback } = await lazy.metrics();
  recordFeedback(value, 0, root, {}, {
    ...(txn ? { txn } : {}),
    ...(call ? { call } : {}),
    ...(reason ? { reason } : {}),
  });
  const attrs = [txn ? `txn=${txn}` : '', call ? `call=${call}` : '', reason ? `reason=${reason}` : ''].filter(Boolean).join(' ');
  try {
    const { recordBehaviorEvent } = await lazy.behavior();
    recordBehaviorEvent(root, {
      context: reason ? `feedback:${reason}` : 'feedback:general',
      response: 'manual',
      kind: value === 'ok' ? 'reinforcement' : 'punishment',
      magnitude: 1,
      reason: `manual feedback ${value}`,
      ...(txn ? { evidence: [txn] } : {}),
    });
  } catch { /* behavior conditioning is advisory; do not fail feedback recording */ }
  process.stdout.write(`recorded feedback: ${value}${attrs ? ` (${attrs})` : ''}\n`);
}

async function cmdBehavior(opts: ParsedArgs) {
  const root = opts.root || process.cwd();
  const { behaviorSummary, behaviorText, rebuildBehaviorFromMetrics, recommendBehavior, behaviorShapingAdvice } = await lazy.behavior();
  const action = String(opts._[1] || 'summary').toLowerCase();
  if (action === 'train' || action === 'rebuild') {
    const r = rebuildBehaviorFromMetrics(root);
    if (opts.json) {
      process.stdout.write(`${JSON.stringify(r, null, 2)}\n`);
    } else if (!r.ok) {
      process.stderr.write(`behavior train failed: ${r.error || 'unknown error'}\n`);
    } else {
      process.stdout.write(`behavior trained from ${plural(r.events, 'ledger event')}\n${r.summary ? behaviorText(r.summary) : ''}\n`);
    }
    if (!r.ok) process.exitCode = 1;
    return;
  }
  if (action === 'recommend') {
    const context = String(opts._[2] || '');
    const candidates = opts._.slice(3).map(String).filter(Boolean);
    if (!context || !candidates.length) fail('usage: thaum behavior recommend <context> <action...> [--root .] [--json]');
    const rec = recommendBehavior(root, { context, candidates });
    if (opts.json) process.stdout.write(`${JSON.stringify(rec, null, 2)}\n`);
    else if (!rec.ok) process.stderr.write(`behavior recommend failed: ${rec.error || 'unknown error'}\n`);
    else process.stdout.write(`behavior choice: ${rec.action} (${rec.context}, strength=${rec.strength}) — ${rec.reason}\n`);
    if (!rec.ok) process.exitCode = 1;
    return;
  }
  if (action === 'shape') {
    const context = String(opts._[2] || '');
    const chain = opts._.slice(3).map(String).filter(Boolean);
    if (!context || !chain.length) fail('usage: thaum behavior shape <context> <step...> [--root .] [--json]');
    const out = behaviorShapingAdvice(root, context, chain);
    if (opts.json) process.stdout.write(`${JSON.stringify(out, null, 2)}\n`);
    else if (!out.ok) process.stderr.write(`behavior shape failed: ${out.error || 'unknown error'}\n`);
    else process.stdout.write(`${out.plan?.explanation || ''}\n`);
    if (!out.ok) process.exitCode = 1;
    return;
  }
  const summary = behaviorSummary(root);
  if (opts.json) process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
  else process.stdout.write(`${behaviorText(summary)}\n`);
  if (!summary.ok) process.exitCode = 1;
}

async function cmdSecret(opts: ParsedArgs) {
  const {
    storeSecret, getSecret, listSecrets, deleteSecret, describeVault,
    secretOptionsFromConfig, resolveVaultPath,
  } = await lazy.secrets();
  const action = String(opts._[1] || '').toLowerCase();
  const name = String(opts._[2] || '');
  const scope = opts.scope === 'project' || opts.scope === 'user' ? opts.scope : undefined;
  const options = secretOptionsFromConfig(
    { ...config, root: opts.root || config.root || process.cwd() },
    { scope, kind: opts.kind as string | undefined, vaultFile: opts.vaultFile as string | undefined },
  );
  if (action === 'set' || action === 'put' || action === 'add') {
    if (!name) fail('usage: thaum secret set <name> [--kind ssh-password] [--value <value>|--stdin]');
    const fromValue = typeof opts.value === 'string' && !opts.stdin;
    const raw = fromValue ? String(opts.value) : readFileSync(0, 'utf8');
    const value = raw.replace(/\r?\n$/, '');
    const meta = storeSecret(name, value, { ...options, kind: opts.kind as string | undefined });
    const vault = resolveVaultPath(options);
    if (opts.json) {
      process.stdout.write(`${JSON.stringify({ ...meta, vault }, null, 2)}\n`);
    } else {
      process.stdout.write(`stored secret "${meta.name}" (${meta.kind}, ${meta.scope}) encrypted in ${vault}\n`);
    }
    return;
  }
  if (action === 'get') {
    if (!name) fail('usage: thaum secret get <name> [--reveal]');
    const value = getSecret(name, options);
    if (value === null) fail(`secret not found: ${name}`);
    if (opts.reveal) {
      if (opts.json) process.stdout.write(`${JSON.stringify({ name, value })}\n`);
      else process.stdout.write(`${value}\n`);
    } else {
      if (opts.json) process.stdout.write(`${JSON.stringify({ name, stored: true, masked: '*** (stored encrypted)' })}\n`);
      else process.stdout.write(`secret "${name}" is stored and decryptable; use --reveal to print it\n`);
    }
    return;
  }
  if (action === 'list' || action === 'ls') {
    const list = listSecrets(options);
    if (opts.json) {
      process.stdout.write(`${JSON.stringify({ vault: resolveVaultPath(options), secrets: list }, null, 2)}\n`);
    } else if (!list.length) {
      process.stdout.write('no secrets stored\n');
    } else {
      for (const item of list) {
        process.stdout.write(`${item.name}\t${item.kind}\t${item.scope}\t${item.updatedAt}\n`);
      }
    }
    return;
  }
  if (action === 'remove' || action === 'rm' || action === 'delete') {
    if (!name) fail('usage: thaum secret remove <name>');
    const removed = deleteSecret(name, options);
    if (!removed) fail(`secret not found: ${name}`);
    process.stdout.write(`removed secret "${name}"\n`);
    return;
  }
  if (action === 'describe' || action === 'status') {
    const description = describeVault(options);
    if (opts.json) {
      process.stdout.write(`${JSON.stringify(description, null, 2)}\n`);
    } else {
      process.stdout.write(
        `vault: ${description.path}\n`
        + `exists: ${description.exists}${description.mode ? ` (mode ${description.mode})` : ''}\n`
        + `key source: ${description.keySource}${description.kdf ? ` · kdf ${description.kdf}` : ''}\n`
        + `secrets: ${description.secretCount}\n`,
      );
      for (const item of description.secrets) {
        process.stdout.write(`  - ${item.name} (${item.kind}, ${item.scope}) updated ${item.updatedAt}\n`);
      }
      if ((description as any).error) {
        process.stdout.write(`${statusLine('error', `I couldn't read the vault: ${(description as any).error} — check the vault path and passphrase/key, then try again.`, process.stdout)}\n`);
      }
    }
    return;
  }
  fail('usage: thaum secret set|get|list|describe|remove <name> [--kind <kind>] [--scope user|project] [--vault <file>] [--reveal]');
}

function cmdNormalize(opts: ParsedArgs) {
  const file = opts._[1];
  if (!file) fail('normalize needs a file (or - for stdin)');
  const norm = normalizeText(readInput(file), effectiveConfig(opts));
  process.stdout.write(`${norm.text}\n`);
  if (opts.explain) process.stderr.write(`${JSON.stringify({ stats: norm.stats, warnings: norm.warnings }, null, 2)}\n`);
}

function cmdParse(opts: ParsedArgs) {
  const file = opts._[1];
  if (!file) fail('parse needs a file (or - for stdin)');
  const cfg = effectiveConfig(opts);
  const parsed = parseAny(normalizeText(readInput(file), cfg), { ...cfg, explain: opts.explain });
  const plan = planCalls(parsed.ops, DEFAULT_TOOLS, cfg);
  if (opts.json) {
    process.stdout.write(`${JSON.stringify({ format: parsed.format, ops: parsed.ops, plan, warnings: parsed.warnings, decisions: parsed.decisions, stats: parsed.stats }, null, 2)}\n`);
    return;
  }
  process.stdout.write(`${planLines(parsed, plan)}\n`);
  if (opts.explain) {
    process.stderr.write(`${JSON.stringify({ decisions: parsed.decisions, stats: parsed.stats }, null, 2)}\n`);
  }
}

async function cmdReviewChanges(opts: ParsedArgs): Promise<void> {
  const cfg = effectiveConfig(opts);
  const root = resolve(String(cfg.root || process.cwd()));
  const mod = await lazy.changeReview();
  const reviewed = mod.reviewWorkingChanges(root, cfg);
  if (opts.json) process.stdout.write(`${JSON.stringify(reviewed, null, 2)}\n`);
  else process.stdout.write(`${reviewed.text}\n`);
  if (!reviewed.ok) process.exitCode = 1;
}

function cmdReview(opts: ParsedArgs) {
  const file = opts._[1];
  if (!file) fail('review needs a file (or - for stdin)');
  const cfg = effectiveConfig(opts);
  const parsed = parseAny(normalizeText(readInput(file), cfg), cfg);
  const report = reviewOps(parsed.ops, cfg);
  if (opts.json) {
    process.stdout.write(`${JSON.stringify({ report, normalized: parsed.normalized }, null, 2)}\n`);
  } else {
    process.stdout.write(`${reviewText(report)}\n`);
    for (const w of parsed.warnings) process.stdout.write(`  note: ${w}\n`);
  }
  if (!report.ok) process.exitCode = 1;
}

/** Snapshot the touched files from disk for calculus/plan condition checks. */
function diskStateFor(ops: readonly Op[], root: string): CalculusState {
  const files: Record<string, string | null> = {};
  for (const op of ops) {
    for (const path of touchedPaths(op).paths) {
      const full = resolve(root, path);
      const rel = relative(root, full);
      if (!rel || rel.startsWith('..') || isAbsolute(rel)) continue;
      try {
        files[path] = existsSync(full) ? readFileSync(full, 'utf8') : null;
      } catch {
        // Unreadable content stays unknown (not recorded as absent).
      }
    }
  }
  return { files };
}

function cmdPlan(opts: ParsedArgs) {
  const file = opts._[1];
  if (!file) fail('plan needs a diff file (or - for stdin)');
  const cfg = effectiveConfig(opts);
  const root = resolve(String(cfg.root || process.cwd()));
  const parsed = parseAny(normalizeText(readInput(file), cfg), cfg);
  const state = diskStateFor(parsed.ops, root);
  const base = buildPlan(parsed.ops, { state });
  const optimized = opts.optimize ? optimizePlan(base, { state }) : null;
  const plan = optimized ? optimized.plan : base;
  if (opts.json) {
    process.stdout.write(`${JSON.stringify({
      format: parsed.format,
      plan,
      optimization: optimized ? optimized.optimization : null,
      warnings: parsed.warnings,
    }, null, 2)}\n`);
    return;
  }
  const lines = [
    `format: ${parsed.format}`,
    `ops: ${plan.ops.length}`,
    `preconditions: ${plan.preconditions.length}  postconditions: ${plan.postconditions.length}`,
    `dependencies: ${plan.dependencies.length}`,
    `expected hashes: ${Object.keys(plan.expectedHashes).length}`,
    `rollback: ${plan.rollbackStrategy.kind} (${plan.rollbackStrategy.claim.status})`,
    `certificates: ${plan.certificates?.length ?? 0}`,
    `digest: ${plan.digest}`,
  ];
  if (optimized) {
    lines.push(`optimize: ${optimized.optimization.changed ? 'changed' : 'unchanged'} (${optimized.optimization.status}, ${optimized.optimization.claim.status})`);
  }
  process.stdout.write(`${lines.join('\n')}\n`);
}

function cmdConflict(opts: ParsedArgs) {
  const files = opts._.slice(1);
  if (!files.length) fail('conflict needs at least one diff file');
  const cfg = effectiveConfig(opts);
  const root = resolve(String(cfg.root || process.cwd()));
  const patches: PatchSet[] = [];
  const allOps: Op[] = [];
  for (const f of files) {
    const parsed = parseAny(normalizeText(readInput(f), cfg), cfg);
    patches.push({ id: f, ops: parsed.ops });
    allOps.push(...parsed.ops);
  }
  const state = diskStateFor(allOps, root);
  const graph = buildDependencyGraph(patches, state);
  const composition = composePatches(patches, state);
  if (opts.json) {
    process.stdout.write(`${JSON.stringify({ graph, composition }, null, 2)}\n`);
  } else {
    const lines = [
      `patches: ${patches.map((p) => `${p.id} (${p.ops.length} op${p.ops.length === 1 ? '' : 's'})`).join(', ')}`,
      `conflicts: ${graph.conflicts.length}`,
      ...graph.conflicts.map((w) => `  - ${w.kind}: ${w.reason}${w.range ? ` [${w.range[0]}-${w.range[1]}]` : ''}`),
      `edges: ${graph.edges.length}`,
      ...graph.edges.map((e) => `  - ${e.from} -> ${e.to}: ${e.relation} (${e.reason})`),
      `composition: ${composition.status}`,
      `claim: ${composition.claim.status}${composition.claim.reason ? ` (${composition.claim.reason})` : ''}`,
    ];
    process.stdout.write(`${lines.join('\n')}\n`);
  }
  if (graph.conflicts.length || composition.status === 'conflict') process.exitCode = 1;
}

async function cmdRefactor(opts: ParsedArgs) {
  const sub = opts._[1];
  const fileArg = opts._[2];
  if (!sub || !fileArg) fail('usage: thaum refactor rename|extract|inline <file> ...');
  const cfg = effectiveConfig(opts);
  const root = resolve(String(cfg.root || process.cwd()));
  const full = resolve(root, fileArg);
  const relPath = relative(root, full).replace(/\\/g, '/');
  if (!relPath || relPath.startsWith('..') || isAbsolute(relPath)) {
    fail(`refactor target ${fileArg} is outside the root`);
  }
  let text: string;
  try {
    text = readFileSync(full, 'utf8');
  } catch (err) {
    fail(`cannot read ${fileArg}: ${(err as Error).message}`);
  }
  const files = { [relPath]: text };
  const refactor = await lazy.refactor();
  let result: RefactorResult;
  if (sub === 'rename') {
    const from = opts._[3];
    const to = opts._[4];
    if (!from || !to) fail('usage: thaum refactor rename <file> <from> <to>');
    result = refactor.renameSymbol({
      transform: 'rename', files, file: relPath, from, to,
      allowExported: opts.allowExported === true,
      allowWarnings: opts.allowWarnings === true,
    });
  } else if (sub === 'extract') {
    const start = Number(opts._[3]);
    const end = Number(opts._[4]);
    const name = opts._[5];
    if (!Number.isFinite(start) || !Number.isFinite(end) || !name) {
      fail('usage: thaum refactor extract <file> <startLine> <endLine> <name> [--params a,b]');
    }
    const params = String(opts.params || '').split(',').map((s) => s.trim()).filter(Boolean);
    result = refactor.extractFunction({
      transform: 'extract', files, file: relPath, startLine: start, endLine: end, name, params,
      allowWarnings: opts.allowWarnings === true,
    });
  } else if (sub === 'inline') {
    const name = opts._[3];
    if (!name) fail('usage: thaum refactor inline <file> <name>');
    result = refactor.inlineFunction({
      transform: 'inline', files, file: relPath, name,
      allowWarnings: opts.allowWarnings === true,
    });
  } else {
    return fail(`unknown refactor transform: ${sub}`);
  }
  let applied: unknown = null;
  if (opts.write) {
    if (result.status !== 'proven') {
      fail(`refusing to write: ${result.status} — ${result.reasons.join('; ')}`, 2);
    }
    const audit = auditOps(result.ops, cfg);
    if (audit.blocking.length) fail(`refusing to write: ${audit.blocking.join('; ')}`, 2);
    const writeResult = applyOpsToDisk(result.ops, { root });
    if (writeResult.errors.length || writeResult.blocked) {
      fail(`apply failed: ${writeResult.errors.join('; ') || 'blocked'}`);
    }
    applied = writeResult;
  }
  if (opts.json) {
    process.stdout.write(`${JSON.stringify({
      transform: result.transform,
      status: result.status,
      claim: result.claim,
      reasons: result.reasons,
      files: Object.fromEntries(result.files),
      ops: result.ops,
      inverse: result.inverse,
      inverseClaim: result.inverseClaim,
      certificate: result.certificate,
      applied,
    }, null, 2)}\n`);
    return;
  }
  const lines = [
    `transform: ${result.transform}`,
    `status: ${result.status}`,
    `claim: ${result.claim.status}${result.claim.reason ? ` (${result.claim.reason})` : ''}`,
    ...result.reasons.map((r) => `reason: ${r}`),
    `certificate: ${result.certificate.sha256}`,
    `inverse: ${result.inverseClaim.status}`,
    `ops: ${result.ops.length}`,
  ];
  if (applied) lines.push('applied: yes');
  process.stdout.write(`${lines.join('\n')}\n`);
}

async function cmdRelease(mode: 'bump' | 'ship', opts: ParsedArgs): Promise<void> {
  const parts = opts._.slice(1).map(String);
  const positional = parts.join(' ').trim();
  const baseCommand = mode === 'ship' ? 'ship it' : 'bump version';
  const parsed = parseReleaseRequest(positional ? `${baseCommand} ${positional}` : baseCommand);
  if (!parsed) fail(`unrecognized ${mode} command`, 2);
  if (parsed.error) fail(parsed.error, 2);
  const request = {
    ...parsed.request,
    mode,
    dryRun: opts.dryRun === true,
    force: opts.force === true,
    json: opts.json === true,
  };

  const requestedKind = typeof opts.bumpKind === 'string' ? opts.bumpKind : '';
  const toVersion = typeof opts.toVersion === 'string' ? opts.toVersion.trim() : '';
  const preId = typeof opts.preId === 'string' ? opts.preId.trim() : '';
  if (requestedKind && toVersion) fail('specify either a bump type (major/minor/patch) or --to <version>, not both', 2);
  if (request.kind && toVersion) fail('specify either a bump type (major/minor/patch) or --to <version>, not both', 2);
  if (requestedKind && request.version) fail('specify either a bump type (major/minor/patch) or an explicit version, not both', 2);
  if (toVersion) request.version = toVersion.replace(/^v/i, '');
  if (preId) request.prereleaseId = preId;
  if (opts.all === true) request.all = true;
  if (mode === 'ship') request.changelog = opts.noChangelog === true ? false : true;
  else if (opts.changelog === true) request.changelog = true;
  if (opts.noChangelog === true) request.changelog = false;

  const cfg = effectiveConfig(opts);
  const root = resolve(String(cfg.root || process.cwd()));
  const release = await lazy.release();
  if (requestedKind) {
    if (!(release.BUMP_KINDS as readonly string[]).includes(requestedKind)) {
      fail(`unknown bump type "${requestedKind}" (expected major, minor, patch, premajor, preminor, prepatch or prerelease)`, 2);
    }
    (request as { kind?: string }).kind = requestedKind;
  }

  const planOpts = { ...cfg, userText: parts.join(' ') };
  const plan = mode === 'ship'
    ? release.planShip(root, request, planOpts)
    : release.planBump(root, request, planOpts);
  if (!plan.ok) {
    if (opts.json) process.stdout.write(`${JSON.stringify(plan, null, 2)}\n`);
    else process.stderr.write(`${plan.reply}\n`);
    process.exitCode = 1;
    return;
  }
  if (opts.dryRun === true) {
    if (opts.json) process.stdout.write(`${JSON.stringify(plan, null, 2)}\n`);
    else process.stdout.write(`${plan.reply}\n`);
    return;
  }

  const result = applyOpsToDisk(plan.ops, {
    root,
    force: opts.force === true,
    actor: opts.actor == null ? 'cli' : String(opts.actor),
    request: mode === 'ship' ? 'ship it' : 'bump version',
  });
  if (opts.json) {
    process.stdout.write(`${JSON.stringify({ ...plan, applied: result }, null, 2)}\n`);
    return;
  }
  process.stdout.write(`${plan.reply}\n`);
  if (result.errors.length) {
    process.stderr.write(friendlyCliFailure(
      `the release files couldn't be written: ${result.errors.join('; ')}`,
      { hint: 'Check file permissions or resolve the conflict above, then run the command again. Nothing is pushed or published automatically.' },
    ));
    process.exitCode = 1;
    return;
  }
  process.stdout.write(`\nApplied ${result.applied} file update${result.applied === 1 ? '' : 's'}.\n`);
}

async function cmdCausal(opts: ParsedArgs): Promise<void> {
  const modelPath = opts._[1];
  if (!modelPath) fail('usage: thaum causal <model.json> [--kind observe|intervene|counterfactual|identify|do-calculus]');
  let raw: unknown;
  try {
    raw = JSON.parse(readFileSync(resolve(String(modelPath)), 'utf8'));
  } catch (err) {
    fail(`I couldn't read the SCM JSON ${modelPath}: ${(err as Error).message}`, 1, 'Pass a JSON object with variables, noises and equations.');
  }
  const parseJsonOption = (name: string, value: unknown): unknown => {
    if (value === undefined) return undefined;
    try { return JSON.parse(String(value)); } catch (err) {
      fail(`${name} must be valid JSON: ${(err as Error).message}`, 2);
    }
  };
  const body: Record<string, unknown> = { scm: raw, kind: opts.kind ?? 'identify' };
  for (const key of ['x', 'y', 'z', 'w', 'value', 'observed', 'x-set', 'y-set', 'z-set']) {
    const optKey = key === 'x-set' ? 'xSet' : key === 'y-set' ? 'ySet' : key === 'z-set' ? 'zSet' : key;
    if (opts[optKey] !== undefined) body[key] = opts[optKey];
  }
  if (opts.y === undefined && opts.query !== undefined) body.y = opts.query;
  if (opts.evidence !== undefined) body.evidence = parseJsonOption('--evidence', opts.evidence);
  if (opts.do !== undefined) body.do = parseJsonOption('--do', opts.do);
  if (opts.rule !== undefined) body.rule = Number(opts.rule);
  if (opts.observed !== undefined) body.observed = String(opts.observed).split(',').map((s) => s.trim()).filter(Boolean);
  const { runCausalQuery } = await lazy.causal();
  const result = runCausalQuery(body);
  process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
}

async function cmdAsk(opts: ParsedArgs): Promise<void> {
  const question = opts._.slice(1).join(' ').trim();
  if (!question) fail('usage: thaum ask "<question>" [--root <dir>] [--file <path>] [--json]');
  const cfg = effectiveConfig(opts);
  const root = resolve(String(cfg.root || process.cwd()));
  const codeIntel = await lazy.codeIntel();
  const answer = codeIntel.answerCodeQuestion(question, {
    ...cfg,
    root,
    ...(typeof opts.file === 'string' && opts.file ? { file: opts.file } : {}),
  });
  if (!answer) {
    fail('that is not a recognized codebase fact question (try: where is <symbol> defined? · what is the value of <CONST>? · who calls <fn>? · what does <file> export?)');
  }
  if (opts.json) {
    process.stdout.write(`${JSON.stringify(codeIntel.codeAnswerJson(answer), null, 2)}\n`);
  } else {
    process.stdout.write(`${answer.text}\n`);
    if (answer.warnings.length) {
      process.stdout.write(`\nNotes:\n${answer.warnings.slice(0, 8).map((w) => `- ${w}`).join('\n')}\n`);
    }
  }
}

function cmdInit() {
  const cwd = process.cwd();
  const file = join(cwd, 'thaum.json');
  if (existsSync(file)) {
    process.stdout.write(`thaum.json already exists at ${file} — I kept it unchanged.\n`);
  } else {
    const scaffold = {
      prefer: 'auto',
      preflightRead: false,
      verify: false,
      root: '.',
      historyFile: '.thaum/history.json',
      scanSecrets: true,
    };
    writeFileSync(file, `${JSON.stringify(scaffold, null, 2)}\n`);
    process.stdout.write(`wrote ${file}\n`);
  }
  const gi = join(cwd, '.gitignore');
  const current = existsSync(gi) ? readFileSync(gi, 'utf8') : '';
  if (!/(^|\n)\.thaum\/(\n|$)/.test(current)) {
    writeFileSync(gi, `${current}${current && !current.endsWith('\n') ? '\n' : ''}.thaum/\n`);
    process.stdout.write(`added .thaum/ to ${gi}\n`);
  }
  process.stdout.write('next: run `thaum serve` to start the local endpoint, or point opencode at http://127.0.0.1:8787/v1\n');
}

async function cmdServe(opts: ParsedArgs): Promise<void> {
  const host = String(opts.host ?? config.host);
  // A --port is a promise: a collision there is a hard error, not a move. No
  // --port: honour SYMBOLIC_PORT / thaum.json first, then walk 44088, 8787 and a
  // random private draw. (The daemon path already passed the configured port;
  // direct `serve` silently ignored it.)
  const candidates = portCandidates(opts.port ?? undefined, config.port ?? undefined);
  const explicit = opts.port ? Number(opts.port) : null;
  const [{ createAppServer }, { recordRunning }] = await Promise.all([lazy.server(), lazy.daemon()]);
  const serveRoot = typeof opts.root === 'string' && opts.root ? resolve(opts.root) : undefined;
  const server = createAppServer({ ...config, ...(serveRoot ? { root: serveRoot } : {}), host });
  server.on('error', (err: NodeJS.ErrnoException) => {
    const detail = err.code === 'EADDRINUSE'
      ? `port ${String(explicit ?? opts.port ?? '')} is already in use under ${host}`
      : err.message;
    fail(`the server could not start: ${detail}`, 1, 'Close the program using that port, or choose another with `--port <N>` or `SYMBOLIC_PORT`.');
  });
  void (async (): Promise<void> => {
    const bound = explicit != null ? explicit : await pickFreePort(candidates, host);
    if (bound == null) {
      const list = explicit != null
        ? [String(explicit)]
        : candidates.map((c) => (c ?? 'a random private port')).join(', ');
      fail(`none of the candidate ports (${list}) is free under ${host}`, 1, 'Close the program using that port, choose another with `--port <N>`, or set `SYMBOLIC_PORT`.');
      return;
    }
    server.listen(bound, host, (): void => {
      recordRunning({ host, port: bound, root: String(config.root || process.cwd()) });
      process.stdout.write(`${logText('ok', `Thaum ${pkg.version} listening on http://${host}:${bound}/v1`, process.stdout)}\n`);
      process.stdout.write(`${statusLine('info', `  Ready — model ${config.modelId} · dashboard http://${host}:${bound}/ui · press Ctrl+C to stop`, process.stdout)}\n`);
    });
  })();
  const shutdown = (): void => { eraseEchoedInterrupt(); server.close(() => process.exit(0)); };
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}

async function main(): Promise<void> {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.version) {
    process.stdout.write(`${pkg.version}\n`);
    return;
  }
  if (opts.printConfig) {
    const shown = { ...config, ...(config.apiKey ? { apiKey: '***' } : {}) };
    process.stdout.write(`${JSON.stringify({ version: pkg.version, config: shown, models: MODELS }, null, 2)}\n`);
    return;
  }
  if (opts.help) {
    process.stdout.write(`${HELP}\n`);
    return;
  }
  const cmd = opts._[0];
  if (cmd !== 'serve') {
    process.once('SIGINT', () => { eraseEchoedInterrupt(); process.exit(130); });
  }
  switch (cmd) {
    case 'serve': return cmdServe(opts);
    case 'apply': return cmdApply(opts);
    case 'reverse': return cmdReverse(opts);
    case 'undo': return cmdUndo(opts);
    case 'recover': return cmdRecover(opts);
    case 'audit': return cmdAudit(opts);
    case 'replay': return cmdReplay(opts);
    case 'stats': return cmdStats(opts);
    case 'posterior': return cmdPosterior(opts);
    case 'state': return cmdState(opts);
    case 'learn': return cmdLearn(opts);
    case 'feedback': return cmdFeedback(opts);
    case 'behavior': return cmdBehavior(opts);
    case 'secret': return cmdSecret(opts);
    case 'normalize': return cmdNormalize(opts);
    case 'parse': return cmdParse(opts);
    case 'review': return cmdReview(opts);
    case 'review-changes': return cmdReviewChanges(opts);
    case 'plan': return cmdPlan(opts);
    case 'conflict': return cmdConflict(opts);
    case 'refactor': return cmdRefactor(opts);
    case 'ask': return cmdAsk(opts);
    case 'causal': return cmdCausal(opts);
    case 'bump': return cmdRelease('bump', opts);
    case 'ship': return cmdRelease('ship', opts);
    case 'init': return cmdInit();
    case undefined: {
      process.stdout.write(`${HELP}\n`);
      return;
    }
    default:
      return fail(`unknown command: ${cmd}\n\n${HELP}`);
  }
}

void main().catch(async (err: unknown) => {
  // Expected command failures exit through fail(); reaching here means an
  // unexpected throw. Turn the raw exception into plain language first, then
  // give the honest fallback (including switching models when that helps).
  const snag = friendlySnag(err);
  try {
    const { unexpectedReply } = await import('./unexpected.js');
    process.stderr.write(`${unexpectedReply({ detail: snag.detail, opts: { ...config } })}\n`);
    process.stderr.write(`${statusLine('info', `  Try: ${snag.hint}`, process.stderr)}\n`);
  } catch {
    const zh = /^(?:zh|cn)/i.test(String(config.i18n || ''));
    process.stderr.write(zh
      ? `额，我不知道具体发生了什么，但这肯定不正常。我掌握的信息是：${snag.detail}。你要不自己看看日志，或者用 \`/model\` 换个联结主义 AI（GPT、Claude、Gemini、DeepSeek、Qwen、GLM、Kimi 中可用的那个）来解决。\n`
      : `Uh, I don't know what just happened, but something is definitely off. What I know is: ${snag.detail}. Check the logs or your input, or use \`/model\` to switch to a connectionist AI (GPT, Claude, Gemini, DeepSeek, Qwen, GLM or Kimi, whichever your harness has).\n`);
  }
  process.exitCode = 1;
});
