// Immutable per-turn snapshot of the three local evidence stores.
//
// A repair turn reads the learning log, the metrics ledger and behavior state
// from several modules. Without a snapshot each module independently re-reads
// and re-parses them, and a concurrent append can make one module see a newer
// version than another. This view is created once at turn start and carried on
// `Opts.ledgerView`; readLearning/readMetrics/loadBehavior return the frozen
// view when they see it. Direct library calls without a view keep their existing
// per-file cache behavior.

import { foldLearning, readLearning, type LearningEntry, type LearningRow } from './learn-store.js';
import { readMetrics } from './metrics.js';
import { loadBehavior, type BehaviorState } from './behavior-store.js';
import { readJournal, type JournalRow } from './journal.js';
import type { Opts } from './types.js';

export interface LedgerView {
  root: string;
  now: number;
  learningRows: LearningRow[] | null;
  learningError?: string;
  metricsRows: Array<Record<string, unknown>> | null;
  metricsError?: string;
  behavior: BehaviorState | null;
  behaviorError?: string;
  signature: string;
}

/** Per-turn context: the three local evidence stores plus a bounded journal view. */
export interface TurnContext extends LedgerView {
  /** Newest bounded window of journal rows (at most 200), or null if unreadable. */
  journalRows: JournalRow[] | null;
  journalError?: string;
  /** Total journal rows in the snapshot (including omitted older rows). */
  journalTotal: number;
  /** Last journal row hash, or null for an empty journal. */
  journalHead: string | null;
}

export const JOURNAL_VIEW_LIMIT = 200;

/** Load one immutable snapshot, bypassing any view already on `opts`. */
export function loadLedgerView(root: string, opts: Opts = {}, now = Date.now()): TurnContext {
  const clean: Opts = { ...opts };
  delete clean.ledgerView;
  let learningRows: LearningRow[] | null = null;
  let learningError: string | undefined;
  try {
    learningRows = readLearning(root, clean);
  } catch (err) {
    learningError = (err as Error).message;
  }
  let metricsRows: Array<Record<string, unknown>> | null = null;
  let metricsError: string | undefined;
  try {
    metricsRows = readMetrics(root, clean) as Array<Record<string, unknown>>;
  } catch (err) {
    metricsError = (err as Error).message;
  }
  let behavior: BehaviorState | null = null;
  let behaviorError: string | undefined;
  try {
    behavior = loadBehavior(root, clean, now);
    if (behavior && behavior.ok === false && behavior.error) behaviorError = behavior.error;
  } catch (err) {
    behaviorError = (err as Error).message;
    behavior = null;
  }
  let journalRows: JournalRow[] | null = null;
  let journalError: string | undefined;
  let journalTotal = 0;
  let journalHead: string | null = null;
  try {
    const read = readJournal(root);
    journalTotal = read.entries.length;
    journalRows = read.entries.slice(-JOURNAL_VIEW_LIMIT);
    journalHead = read.entries.length ? String(read.entries[read.entries.length - 1]!.hash ?? '') || null : null;
    if (read.errors.length) journalError = `${read.errors.length} unreadable journal row(s)`;
  } catch (err) {
    journalError = (err as Error).message;
  }
  const learnHead = learningRows?.length ? learningRows[learningRows.length - 1]!.hash : 'empty';
  const metricsHead = metricsRows?.length
    ? String((metricsRows[metricsRows.length - 1] as Record<string, unknown>).hash ?? metricsRows.length)
    : 'empty';
  const behaviorTag = behavior?.loaded ? (behavior.expired ? 'expired' : 'loaded') : 'empty';
  const signature = `${root}|l:${learningRows?.length ?? 'err'}:${learnHead}|m:${metricsRows?.length ?? 'err'}:${metricsHead}|b:${behaviorTag}|j:${journalTotal}:${journalHead ?? 'empty'}`;
  return {
    root, now, learningRows, metricsRows, behavior,
    journalRows, journalTotal, journalHead,
    ...(learningError ? { learningError } : {}),
    ...(metricsError ? { metricsError } : {}),
    ...(behaviorError ? { behaviorError } : {}),
    ...(journalError ? { journalError } : {}),
    signature,
  };
}

/** Alias for callers that treat the snapshot as the whole turn context. */
export function loadTurnContext(root: string, opts: Opts = {}, now = Date.now()): TurnContext {
  return loadLedgerView(root, opts, now);
}

/** Return the active view for this root, or build one with `now`. */
export function ledgerViewFor(root: string | null | undefined, opts: Opts = {}, now = Date.now()): TurnContext | null {
  if (!root) return null;
  const existing = opts.ledgerView as LedgerView | undefined;
  if (existing && existing.root === root) return existing as TurnContext;
  return loadLedgerView(root, opts, now);
}

/** Folded active entries from a view, preserving corrupt-store errors. */
export function viewEntries(view: LedgerView, now?: number, collection?: string): LearningEntry[] {
  if (view.learningRows === null) {
    throw new Error(view.learningError || 'learning store unreadable');
  }
  const entries = foldLearning(view.learningRows, now ?? view.now);
  return collection
    ? entries.filter((e) => e.status === 'active' && e.collection === collection)
    : entries;
}

/** Active entries helper that accepts either a snapshot or a root/opts. */
export function learningEntriesFor(
  root: string | null | undefined,
  opts: Opts = {},
  now = Date.now(),
  collection?: string,
): LearningEntry[] {
  const view = ledgerViewFor(root, opts, now);
  if (!view) return [];
  return viewEntries(view, now, collection);
}
