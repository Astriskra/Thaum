// Harness feedback reasoning.
//
// A harness rejects an edit and says why. That message is the most specific
// ground truth the loop ever gets — usually more specific than anything the
// engine could infer on its own: "oldString applies 3 times", "File has been
// modified since read", "no such file or directory, did you mean src/a.ts".
// This module reads those words and decides what the engine can honestly do
// about them.
//
// The rules, in order:
//
//   1. The harness's own words are the evidence. Every diagnosis quotes the
//      message; nothing is inferred past it. If the message names nothing the
//      engine can act on, the action is `none` and the report says so.
//   2. A recovery is only chosen when the engine can carry it out: re-reading
//      needs a read tool, asking needs an ask tool, replace-all needs the user
//      to have asked for every occurrence. Otherwise the action falls back to
//      the one that can run and the rationale says why.
//   3. The rationale is what the thinking block repeats to the user. It is
//      written from the evidence, so it never claims a retry that did not
//      happen.
//   4. A retry that already failed is not repeated. When the engine already
//      re-read and re-emitted once (`attempted`), every recoverable action
//      collapses to `none` with a rationale that names the attempt.

/** What the engine can do about a rejected call. */
export type RecoveryAction =
  /** Read the failing file(s) again, re-anchor against the real bytes, retry. */
  | 'reread'
  /** Retry the edit with replace-all, because the user asked for every occurrence. */
  | 'replace-all'
  /** Re-read, rebuild, and ask the user which occurrence if it is still not unique. */
  | 'ask'
  /** The harness named an alternative path; retry the edit on that path. */
  | 'fix-path'
  /** The call changed nothing (identical old/new); there is no retry to make. */
  | 'skip'
  /** Nothing the engine can act on; report the harness's own words. */
  | 'none';

/** One rejected call, as the verdict reader recorded it. */
export interface FeedbackFailure {
  reason?: string;
  /** The harness's own message, already filtered to verdict-like text. */
  content?: string;
  path?: string | null;
}

/** What the engine knows about the turn around the failure. */
export interface FeedbackContext {
  /** Did the request ask for every occurrence ("replace all")? */
  replaceAll?: boolean;
  /** Is an ask tool (opencode `question`) available to put a choice to the user? */
  canAsk?: boolean;
  /** Is a read tool available? A recovery that re-reads needs one. */
  canRead?: boolean;
  /** Has the engine already retried this failure once and been rejected again? */
  attempted?: boolean;
  /** Optional persistent operant model for behaviorist action advice. */
  behaviorModel?: OperantConditioning;
  /** Stimulus context used to retrieve conditioned responses (defaults to reason). */
  behaviorContext?: string;
  /** Candidate recovery responses to rank behavioristically. */
  behaviorCandidates?: readonly string[];
}

import { diagnoseFailure, type FailureDiagnosis } from './diagnosis.js';
import { abcRecord, type AbcRecord, type OperantConditioning } from './behavior.js';

export interface FailureInsight {
  reason: string;
  /** The path the rejected call named, when it named one. */
  path: string | null;
  action: RecoveryAction;
  /** The harness's own words, trimmed, or null when it sent none. */
  guidance: string | null;
  /** The occurrence count the harness named, when it named one. */
  count: number | null;
  /** An alternative path the harness suggested ("did you mean ..."), if any. */
  suggestedPath: string | null;
  /** True when a first recovery already ran and the harness rejected the retry. */
  tried: boolean;
  /**
   * One sentence saying why the action (or no action) follows from the
   * evidence. Truthful: it describes the decision, not a retry that did not run.
   */
  rationale: string;
  /** Exact probabilistic cause posterior and best active diagnostic question. */
  probabilistic?: FailureDiagnosis;
  /** Antecedent-behavior-consequence functional analysis record. */
  abc?: AbcRecord;
  /** Deterministic operant behaviourist advice (never overrides the symbolic action). */
  behavioral?: {
    context: string;
    suggestedAction: string;
    strength: string;
    reason: string;
    source: 'operant-behaviorist';
    alternatives: Array<{ response: string; strength: string; responses: number }>;
  };
}

const trim = (text: unknown, max = 300): string => {
  const s = String(text ?? '').replace(/\s+/g, ' ').trim();
  return s.length > max ? `${s.slice(0, max - 3)}…` : s;
};

/** "3 matches" in whatever plural form the harness used. */
function occurrenceCount(said: string): number | null {
  const m = /(\d+)\s+(?:matches?|times|regions?|places?|occurrences?|instances?|results?)/i.exec(said)
    || /appears?\s+(\d+)\s+times?/i.exec(said)
    || /matches\s+(\d+)/i.exec(said);
  if (!m) return null;
  const n = Number(m[1]);
  return Number.isFinite(n) && n > 0 ? n : null;
}

/** A path the harness offers as the one it meant. */
function suggestedPathOf(said: string): string | null {
  const m = /did you mean(?:\s+(?:file|path))?\s*[:]?\s*['"`]?([A-Za-z0-9_@./\\-]+(?:\.[A-Za-z0-9]+)?)['"`]?/i.exec(said)
    || /(?:use|try)\s+['"`]([^'"`]+)['"`]\s+instead/i.exec(said);
  if (!m) return null;
  const p = m[1].replace(/[.,;:]+$/, '');
  return p || null;
}

const AMBIGUOUS_RE = /\b(?:not unique|non-unique|ambiguous|multiple matches|matches multiple|more than one match|several matches|multiple occurrences|found \d+ matches|appears? \d+\s*times?|matches \d+\s*(?:regions?|times|places?|occurrences?))\b/i;
const IDENTICAL_RE = /\b(?:identical|no changes?|nothing to (?:change|replace|edit)|edit is a no-?op|old\s*(?:string|String)?\s*(?:and|equals?|===?)\s*new\s*(?:string|String)?\s*(?:are\s+)?(?:the\s+)?(?:same|identical))\b/i;
const READ_FIRST_RE = /\b(?:must|need(?:s)?|have to|has to|should)\s+(?:to\s+)?read\b|\bread\s+(?:the\s+|it\s+)?(?:file\s+)?(?:first|before)\b|\b(?:has not|hasn't|was not|wasn't)\s+been\s+read\b|\bnot read(?: yet| before)?\b|\bunread\b/i;
const MODIFIED_RE = /\b(?:modified since|has been modified|changed since|out of date|stale|file (?:was|has been) changed|concurrent(?:ly)? (?:modified|changed)|read it again before)\b/i;
const PERMISSION_RE = /\b(?:permission denied|EACCES|EPERM|read-only file system|operation not permitted|access denied|EROFS)\b/i;
const DIRECTORY_RE = /\b(?:is a directory|EISDIR)\b/i;
const MISSING_FILE_RE = /\b(?:no such file|does not exist|ENOENT|file not found|path not found)\b/i;
const NOT_FOUND_RE = /\b(?:not found|no match|could not find|cannot find|does not contain|failed to find|string to replace|search text)\b/i;
const INVALID_RE = /\b(?:invalid|malformed|bad request|schema|missing (?:required )?(?:parameter|argument|property|field)|unknown (?:tool|parameter|argument)|unexpected (?:parameter|argument)|required (?:property|parameter|argument))\b/i;

function ambiguityTail(ctx: FeedbackContext, count: number | null): { action: RecoveryAction; rationale: string } {
  const scale = count
    ? `the same text occurs ${count} times`
    : 'the same text matches more than once';
  if (ctx.replaceAll) {
    return {
      action: 'replace-all',
      rationale: `${scale}, and the request asked for every occurrence, so I retry with replace-all instead of asking.`,
    };
  }
  if (ctx.canAsk) {
    return {
      action: 'ask',
      rationale: `${scale}, so a single edit cannot pick one by itself; I re-read the file, widen the context around the hunk, and ask which occurrence if it is still not unique.`,
    };
  }
  return {
    action: 'reread',
    rationale: `${scale}, so a single edit cannot pick one by itself; I re-read the file and widen the context around the hunk to make the match unique.`,
  };
}

export type FeedbackSignal =
  | 'silent' | 'identical' | 'permission' | 'directory' | 'read-first'
  | 'modified' | 'ambiguous' | 'missing-file' | 'invalid' | 'not-found' | 'other';

export interface SignalDecision {
  action: RecoveryAction;
  rationale: string;
  count?: number | null;
  suggestedPath?: string | null;
}

export interface SignalRule {
  signal: FeedbackSignal;
  matches: (said: string) => boolean;
  decide: (said: string, ctx: FeedbackContext) => SignalDecision;
}

/** Ordered signal classification table; first match wins. */
export const SIGNAL_RULES: readonly SignalRule[] = [
  {
    signal: 'identical',
    matches: (said) => IDENTICAL_RE.test(said),
    decide: () => ({
      action: 'skip',
      rationale: 'the old and new text are the same, so there is nothing to write and resending the edit would be rejected the same way.',
    }),
  },
  {
    signal: 'permission',
    matches: (said) => PERMISSION_RE.test(said),
    decide: () => ({
      action: 'none',
      rationale: 'that is the filesystem refusing the write, not a problem with the hunk, so resending the edit would fail the same way.',
    }),
  },
  {
    signal: 'directory',
    matches: (said) => DIRECTORY_RE.test(said),
    decide: () => ({
      action: 'none',
      rationale: 'the path is a directory, and an edit tool can only change a file.',
    }),
  },
  {
    signal: 'read-first',
    matches: (said) => READ_FIRST_RE.test(said),
    decide: () => ({
      action: 'reread',
      rationale: 'the harness wants a fresh read of the file before the edit, so I read it again and re-anchor the hunk against the current bytes.',
    }),
  },
  {
    signal: 'modified',
    matches: (said) => MODIFIED_RE.test(said),
    decide: () => ({
      action: 'reread',
      rationale: 'the harness says the file changed since it was read, so I re-read it and re-anchor the hunk against what is there now.',
    }),
  },
  {
    signal: 'ambiguous',
    matches: (said) => AMBIGUOUS_RE.test(said),
    decide: (said, ctx) => {
      const count = occurrenceCount(said);
      const picked = ambiguityTail(ctx, count);
      return { action: picked.action, rationale: picked.rationale, count };
    },
  },
  {
    signal: 'missing-file',
    matches: (said) => MISSING_FILE_RE.test(said),
    decide: (said) => {
      const suggestedPath = suggestedPathOf(said);
      if (suggestedPath) {
        return {
          action: 'fix-path',
          rationale: `the harness named ${suggestedPath} as the file it meant, so I read that path and retry the edit there.`,
          suggestedPath,
        };
      }
      return {
        action: 'none',
        rationale: 'the path does not exist and the error names no alternative, so retrying would hit the same missing path.',
        suggestedPath: null,
      };
    },
  },
  {
    signal: 'invalid',
    matches: (said) => INVALID_RE.test(said),
    decide: () => ({
      action: 'none',
      rationale: 'the harness rejected the call\'s own arguments or shape, and resending the same arguments would be rejected the same way.',
    }),
  },
  {
    signal: 'not-found',
    matches: (said) => NOT_FOUND_RE.test(said),
    decide: () => ({
      action: 'reread',
      rationale: 'the removed lines are not in the file as that call presented them, so I re-read the file and re-anchor the edit against its real bytes.',
    }),
  },
];

/** Ordered capability/attempt gates applied after signal classification. */
export const FEEDBACK_GATES = ['attempted', 'canRead', 'canAsk'] as const;

export type FeedbackGate = (typeof FEEDBACK_GATES)[number];

export type RecoveryPhase = 'classified' | 'ready' | 'blocked';

export interface RecoveryState {
  phase: RecoveryPhase;
  reason: string;
  action: RecoveryAction;
  rationale: string;
  count: number | null;
  suggestedPath: string | null;
  tried: boolean;
  blockedBy?: FeedbackGate;
}

const ACTION_NEEDS_READ = new Set<RecoveryAction>(['reread', 'fix-path']);

const FEEDBACK_GATE_STEPS: Record<FeedbackGate, (state: RecoveryState, ctx: FeedbackContext) => RecoveryState> = {
  attempted: (state, ctx) => {
    if (state.phase !== 'classified') return state;
    if (ctx.attempted && state.action !== 'none' && state.action !== 'skip') {
      const retried = state.action === 'fix-path'
        ? 'I already tried the path the harness named and the harness rejected the edit there too'
        : 'I already re-read the file and re-emitted the edit from its current bytes, and the harness rejected it again';
      return {
        ...state,
        phase: 'blocked',
        action: 'none',
        tried: true,
        blockedBy: 'attempted',
        rationale: `${retried}, so I report it instead of looping.`,
      };
    }
    return state;
  },
  canRead: (state, ctx) => {
    if (state.phase !== 'classified') return state;
    if (!ACTION_NEEDS_READ.has(state.action)) return state;
    // Capability is tri-state: only an explicit true permits a read recovery.
    if (ctx.canRead === true) return state;
    const knownFalse = ctx.canRead === false;
    return {
      ...state,
      phase: 'blocked',
      action: 'none',
      tried: Boolean(ctx.attempted || state.tried),
      blockedBy: 'canRead',
      rationale: knownFalse
        ? 'there is no read tool exposed by the harness, so I cannot re-read the file to repair this; re-send the change with more context or read the file yourself.'
        : 'the harness did not declare a usable read capability, so I will not claim a re-read recovery; re-send the change with more context or read the file yourself.',
    };
  },
  canAsk: (state, ctx) => {
    if (state.phase !== 'classified') return state;
    if (state.action !== 'ask') return state;
    if (ctx.canAsk === true) return state;
    const knownFalse = ctx.canAsk === false;
    return {
      ...state,
      phase: 'blocked',
      action: 'none',
      tried: Boolean(ctx.attempted || state.tried),
      blockedBy: 'canAsk',
      rationale: knownFalse
        ? 'there is no ask tool available to put a choice to the user, so I cannot ask which occurrence to use; widen the context instead.'
        : 'the harness did not declare an ask capability, so I cannot ask which occurrence to use; widen the context instead.',
    };
  },
};

/**
 * Run the declared capability/attempt gates in order over a classified signal.
 * Returned state is always either `ready` or `blocked` (never an implicit
 * combination of capability booleans).
 */
export function transitionRecovery(
  classified: Omit<RecoveryState, 'phase'> & { phase?: 'classified' },
  ctx: FeedbackContext = {},
): RecoveryState {
  let state: RecoveryState = { ...classified, phase: 'classified' };
  for (const gate of FEEDBACK_GATES) {
    const step = FEEDBACK_GATE_STEPS[gate];
    const next = step(state, ctx);
    if (next !== state) return next;
  }
  if (state.phase === 'classified') state = { ...state, phase: 'ready' };
  return state;
}

/**
 * Reason about one harness rejection.
 *
 * Specific guidance in the harness's message always beats the generic reason
 * the verdict reader assigned: "oldString and newString are identical" is a
 * no-op even though the message contains "oldString".
 */
export function analyzeFailure(failure: FeedbackFailure, ctx: FeedbackContext = {}): FailureInsight {
  const said = trim(failure.content);
  const guidance = said || null;
  const base: FailureInsight = {
    reason: String(failure.reason ?? 'unknown'),
    path: failure.path ? String(failure.path) : null,
    action: 'none',
    guidance,
    count: null,
    suggestedPath: null,
    tried: false,
    rationale: '',
  };

  let action: RecoveryAction = 'none';
  let rationale: string;
  let count: number | null = null;
  let suggestedPath: string | null = null;
  const finish = (out: FailureInsight): FailureInsight => {
    const abc = abcRecord(
      `${out.reason}${out.guidance ? `: ${out.guidance}` : ''}`,
      out.action,
      out.rationale,
      out.action === 'none' || out.action === 'skip' ? 'extinction' : 'reinforcement',
    );
    let behavioral: FailureInsight['behavioral'];
    if (ctx.behaviorModel) {
      const context = ctx.behaviorContext || out.reason || 'failure';
      const candidates = ctx.behaviorCandidates && ctx.behaviorCandidates.length
        ? ctx.behaviorCandidates
        : ['reread', 'ask', 'replace-all', 'fix-path', 'skip', 'none'];
      const choice = ctx.behaviorModel.choose(context, candidates);
      behavioral = {
        context,
        suggestedAction: choice.action,
        strength: `${choice.strength.num}/${choice.strength.den}`,
        reason: choice.reason,
        source: 'operant-behaviorist',
        alternatives: choice.alternatives,
      };
    }
    return {
      ...out,
      abc,
      ...(behavioral ? { behavioral } : {}),
      probabilistic: diagnoseFailure({
        reason: out.reason,
        guidance: out.guidance,
        count: out.count,
        suggestedPath: out.suggestedPath,
        tried: out.tried,
        action: out.action,
        canRead: ctx.canRead,
        canAsk: ctx.canAsk,
        replaceAll: ctx.replaceAll,
      }),
    };
  };

  if (!said) {
    rationale = 'the harness rejected the call without saying why, so there is nothing specific to act on; I report it rather than retrying blindly.';
  } else {
    const rule = SIGNAL_RULES.find((candidate) => candidate.matches(said));
    if (rule) {
      const picked = rule.decide(said, ctx);
      action = picked.action;
      rationale = picked.rationale;
      count = picked.count ?? null;
      suggestedPath = picked.suggestedPath ?? null;
    } else {
      rationale = 'the message does not name anything specific the engine can act on, so I report it rather than retrying blindly.';
    }
  }

  const reason = base.reason;
  const decision = transitionRecovery({
    reason,
    action,
    rationale,
    count,
    suggestedPath,
    tried: base.tried,
  }, ctx);
  return finish({
    ...base,
    reason,
    action: decision.action,
    count: decision.count,
    suggestedPath: decision.suggestedPath,
    tried: decision.tried,
    rationale: decision.rationale,
  });
}

/** Reason about every rejected call in the turn, in order. */
export function analyzeFailures(
  failures: readonly FeedbackFailure[] | null | undefined,
  ctx: FeedbackContext = {},
): FailureInsight[] {
  return (failures || []).map((f) => analyzeFailure(f, ctx));
}

/** Trim a harness message for quoting in a thinking sentence. */
export function quoteGuidance(insight: FailureInsight, max = 200): string {
  if (!insight.guidance) return 'without a message';
  return `"${trim(insight.guidance, max)}"`;
}
