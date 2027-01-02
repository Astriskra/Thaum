// Event-sourced typed Dialogue State.
//
// Memory (src/memory.ts) is a bounded drawer of typed facts; it is not the
// dialogue. This module keeps the conversation's explicit state separately:
// which intent was last carried out, which files it touched, what question is
// open, and how many turns this session has seen.
//
// The state is never mutated directly. Every turn appends an immutable event to
// a bounded per-session log and the current state is a pure fold over that log:
//
//   S_{t+1} = delta(S_t, U_t, O_t)
//
// That makes undo, truncation and replay deterministic: folding the same log
// produces the same state, and dropping old events simply forgets old turns.

import type { SemanticFrame } from './semantic.js';
import { requestPhaseOf } from './turn-phase.js';
import { incrementOwn, setOwn } from './records.js';
import {
  hmmForward, hmmSmooth, hmmViterbi, hmmPredictNext,
  type HmmModel, type DistributionEntry,
} from './hmm.js';

export type DialoguePhase = 'idle' | 'clarifying' | 'editing' | 'done' | 'blocked';

export type DialogueOutcome = 'ok' | 'ask' | 'blocked' | 'error' | 'unknown';

/** Every folded dialogue phase, in the order the dashboard renders them. */
export const DIALOGUE_STATES: readonly DialoguePhase[] = ['idle', 'clarifying', 'editing', 'done', 'blocked'];

/**
 * Explicit transition table for the folded dialogue phase. Every turn folds
 * the newest decision through the same rules; `*` means the rule applies
 * regardless of the previous phase (the event describes the new decision).
 */
export const DIALOGUE_TRANSITIONS = [
  { from: '*', event: 'outcome=ask', to: 'clarifying' },
  { from: '*', event: 'outcome=blocked', to: 'blocked' },
  { from: '*', event: 'outcome=error', to: 'idle' },
  { from: '*', event: 'mode=tools|ops>0|outcome=ok', to: 'done' },
  { from: '*', event: 'otherwise', to: 'editing' },
] as const;

export interface DialogueDecisionFacts {
  mode: 'text' | 'tools';
  ops: number;
  outcome: DialogueOutcome;
}

/** Pure transition function for one decision; kept table-shaped and testable. */
export function dialoguePhaseOf(decision: DialogueDecisionFacts): DialoguePhase {
  if (decision.outcome === 'ask') return 'clarifying';
  if (decision.outcome === 'blocked') return 'blocked';
  if (decision.outcome === 'error') return 'idle';
  if (decision.mode === 'tools' || decision.ops > 0 || decision.outcome === 'ok') return 'done';
  return 'editing';
}

/** Validate that the declarative transition table still matches dialoguePhaseOf. */
export function validateDialogueTransitions(): boolean {
  const samples: DialogueDecisionFacts[] = [
    { mode: 'text', ops: 0, outcome: 'ask' },
    { mode: 'text', ops: 0, outcome: 'blocked' },
    { mode: 'text', ops: 0, outcome: 'error' },
    { mode: 'text', ops: 0, outcome: 'ok' },
    { mode: 'tools', ops: 0, outcome: 'unknown' },
    { mode: 'text', ops: 0, outcome: 'unknown' },
  ];
  const tableTo = (d: DialogueDecisionFacts): DialoguePhase => {
    for (const rule of DIALOGUE_TRANSITIONS) {
      const ev = rule.event;
      if (ev === 'outcome=ask' && d.outcome === 'ask') return rule.to;
      if (ev === 'outcome=blocked' && d.outcome === 'blocked') return rule.to;
      if (ev === 'outcome=error' && d.outcome === 'error') return rule.to;
      if (ev === 'mode=tools|ops>0|outcome=ok' && (d.mode === 'tools' || d.ops > 0 || d.outcome === 'ok')) return rule.to;
      if (ev === 'otherwise') return rule.to;
    }
    return 'idle';
  };
  return samples.every((sample) => dialoguePhaseOf(sample) === tableTo(sample));
}

/** One immutable turn recorded in the dialogue log. */
export interface DialogueEvent {
  seq: number;
  at: number;
  session: string;
  input: string;
  frame: SemanticFrame;
  /** Cumulative intent counts through this event (prefix-independent fold). */
  cumulativeCounts?: Record<string, number>;
  decision: {
    mode: 'text' | 'tools';
    format: string;
    intent: string;
    ops: number;
    targets: string[];
    outcome: DialogueOutcome;
    /** Request lifecycle phase (see requestPhaseOf); absent on older events. */
    phase?: string;
    question?: { headers: string[]; options: string[] };
  };
}

/** The folded, read-only state of a session. */
export interface DialogueState {
  session: string;
  turn: number;
  phase: DialoguePhase;
  lastIntent: string;
  lastFormat: string;
  lastOutcome: DialogueOutcome;
  /** Last request phase (compaction/review/ask/verify/…/plan), or 'unknown'. */
  lastPhase: string;
  lastTargets: string[];
  lastInput: string;
  lastFrame: SemanticFrame | null;
  lastQuestion: { headers: string[]; options: string[] } | null;
  counts: Record<string, number>;
}

const MAX_EVENTS_PER_SESSION = 64;
const MAX_SESSIONS = 64;
const LOGS = new Map<string, DialogueEvent[]>();
const SEQ = new Map<string, number>();
const BELIEF_CACHE = new Map<string, { seq: number; value: DialogueBelief }>();

/** Test hook: forget every session's event log. */
export function resetDialogue(): void {
  LOGS.clear();
  SEQ.clear();
  BELIEF_CACHE.clear();
}

function touch(session: string): DialogueEvent[] {
  const existing = LOGS.get(session);
  if (existing) {
    // Re-insert to mark recent use (Map preserves insertion order).
    LOGS.delete(session);
    LOGS.set(session, existing);
    return existing;
  }
  const created: DialogueEvent[] = [];
  LOGS.set(session, created);
  while (LOGS.size > MAX_SESSIONS) {
    const oldest = LOGS.keys().next().value as string | undefined;
    if (oldest === undefined) break;
    LOGS.delete(oldest);
    BELIEF_CACHE.delete(oldest);
  }
  return created;
}

export function dialogueEvents(session: string): readonly DialogueEvent[] {
  return LOGS.get(session) || [];
}

/** Append one turn to the session log and return the recorded event. */
export function appendDialogueEvent(
  session: string,
  event: Omit<DialogueEvent, 'seq' | 'at' | 'session'> & { at?: number },
): DialogueEvent {
  const key = session || 'default';
  const log = touch(key);
  const seq = (SEQ.get(key) || 0) + 1;
  SEQ.set(key, seq);
  const previous = log.length ? log[log.length - 1] : null;
  const cumulativeCounts: Record<string, number> = previous?.cumulativeCounts
    ? { ...previous.cumulativeCounts }
    : log.reduce((acc, item) => {
      incrementOwn(acc, item.decision.intent);
      return acc;
    }, {} as Record<string, number>);
  incrementOwn(cumulativeCounts, event.decision.intent);
  const recorded: DialogueEvent = {
    ...event,
    seq,
    at: event.at ?? Date.now(),
    session: key,
    cumulativeCounts,
  };
  log.push(recorded);
  while (log.length > MAX_EVENTS_PER_SESSION) log.shift();
  BELIEF_CACHE.delete(key);
  return recorded;
}

/** Fold an event log into the typed state. Pure: never mutates the log. */
export function foldDialogueState(events: readonly DialogueEvent[], session = 'default'): DialogueState {
  const last: DialogueEvent | null = events.length ? events[events.length - 1]! : null;
  if (!last) {
    return {
      session,
      turn: 0,
      phase: 'idle',
      lastIntent: 'none',
      lastFormat: 'none',
      lastOutcome: 'unknown',
      lastPhase: 'unknown',
      lastTargets: [],
      lastInput: '',
      lastFrame: null,
      lastQuestion: null,
      counts: {},
    };
  }
  let finalCounts: Record<string, number>;
  if (last.cumulativeCounts) {
    finalCounts = { ...last.cumulativeCounts };
  } else {
    const counts: Record<string, number> = {};
    for (const event of events) incrementOwn(counts, event.decision.intent);
    finalCounts = counts;
  }
  const decision = last.decision;
  const phase: DialoguePhase = dialoguePhaseOf(decision);
  const turn = Number.isFinite(last.seq) && last.seq > 0 ? last.seq : events.length;
  return {
    session,
    turn,
    phase,
    lastIntent: decision.intent,
    lastFormat: decision.format,
    lastOutcome: decision.outcome,
    lastPhase: decision.phase ?? requestPhaseOf(decision.format, decision.mode),
    lastTargets: [...decision.targets],
    lastInput: last.input,
    lastFrame: last.frame,
    lastQuestion: decision.question ? { ...decision.question } : null,
    counts: finalCounts,
  };
}

/** Current folded state for a session (empty state when the session is new). */
export function dialogueState(session = 'default'): DialogueState {
  return foldDialogueState(dialogueEvents(session || 'default'), session || 'default');
}

/** The discourse context the semantic layer consumes. */
export function discourseContext(session = 'default'): {
  sessionId: string;
  turn: number;
  lastIntent: string;
  lastTargets: string[];
  lastQuestion?: { headers: string[]; options: string[] };
  /** Advisory HMM belief over the latent conversational mode. */
  belief?: DialogueBelief;
} {
  const key = session || 'default';
  const state = dialogueState(key);
  const belief = dialogueBelief(key);
  return {
    sessionId: key,
    turn: state.turn,
    lastIntent: state.lastIntent,
    lastTargets: state.lastTargets,
    ...(state.lastQuestion ? { lastQuestion: state.lastQuestion } : {}),
    ...(belief.ok ? { belief } : {}),
  };
}

/** Event log size, for diagnostics and tests. */
export function dialogueEventCount(session = 'default'): number {
  return dialogueEvents(session || 'default').length;
}

/** Fixed rational HMM over latent user conversational mode. */
export const DIALOGUE_HMM: HmmModel = {
  name: 'dialogue-intent-hmm-v1',
  states: ['edit', 'clarify', 'question', 'chat'],
  observations: ['edit', 'ask', 'question', 'chat'],
  initial: { edit: '1/4', clarify: '1/4', question: '1/4', chat: '1/4' },
  transition: {
    edit: { edit: '7/10', clarify: '1/10', question: '3/20', chat: '1/20' },
    clarify: { clarify: '3/5', edit: '1/5', question: '1/10', chat: '1/10' },
    question: { edit: '3/20', clarify: '1/20', question: '7/10', chat: '1/10' },
    chat: { edit: '3/20', clarify: '1/20', question: '1/5', chat: '3/5' },
  },
  emission: {
    edit: { edit: '4/5', ask: '1/10', question: '1/20', chat: '1/20' },
    clarify: { edit: '1/20', ask: '7/10', question: '1/5', chat: '1/20' },
    question: { edit: '1/20', ask: '1/10', question: '4/5', chat: '1/20' },
    chat: { edit: '1/20', ask: '1/20', question: '1/10', chat: '4/5' },
  },
};

/** Map a recorded decision to the HMM observation vocabulary. */
export function dialogueObservation(event: DialogueEvent): string {
  const d = event.decision;
  const format = String(d.format || '');
  if (d.outcome === 'ask' || d.question || /(?:^|[^a-z])ask(?:[^a-z]|$)/i.test(format)) return 'ask';
  if (d.mode === 'tools' || Number(d.ops) > 0) return 'edit';
  if (['reaction', 'greeting', 'unknown', 'chat', 'smalltalk'].includes(String(d.intent || '').toLowerCase())) return 'chat';
  return 'question';
}

export interface JsonDistributionEntry {
  /** Exact probability as `num/den` (JSON-safe). */
  p: string;
  probability: number;
}

function jsonDistribution(dist: Record<string, DistributionEntry> | undefined): Record<string, JsonDistributionEntry> | undefined {
  if (!dist) return undefined;
  const out: Record<string, JsonDistributionEntry> = {};
  for (const [state, entry] of Object.entries(dist)) {
    setOwn(out, state, { p: `${entry.p.num}/${entry.p.den}`, probability: entry.probability });
  }
  return out;
}

export interface DialogueBelief {
  ok: boolean;
  session: string;
  model: string;
  observations: string[];
  /** Current filtering posterior P(state_t | observations). */
  distribution?: Record<string, JsonDistributionEntry>;
  smoothed?: Array<{ t: number; observation: string; distribution: Record<string, JsonDistributionEntry> }>;
  viterbiPath?: string[];
  nextState?: string;
  nextStateDistribution?: Record<string, JsonDistributionEntry>;
  nextObservation?: Record<string, JsonDistributionEntry>;
  topState?: string;
  confidence?: string;
  entropyBits?: number;
  reason?: string;
  explanation: string;
}

/**
 * Exact probabilistic belief over the session's latent conversational mode.
 * It is advisory evidence about what the user is likely doing next; symbolic
 * routing and proofs are unchanged.
 */
export function dialogueBelief(session = 'default'): DialogueBelief {
  const key = session || 'default';
  const events = dialogueEvents(key);
  const lastSeq = events.length ? events[events.length - 1]!.seq : 0;
  const cached = BELIEF_CACHE.get(key);
  if (cached && cached.seq === lastSeq) return cached.value;
  const observations = events.slice(-32).map(dialogueObservation);
  const forward = hmmForward(DIALOGUE_HMM, observations);
  if (!forward.ok) {
    return {
      ok: false, session: key, model: DIALOGUE_HMM.name || 'dialogue-intent-hmm-v1',
      observations, reason: forward.reason || 'forward filtering failed',
      explanation: `dialogue belief unavailable: ${forward.reason || 'forward filtering failed'}`,
    };
  }
  const smooth = hmmSmooth(DIALOGUE_HMM, observations);
  const vit = hmmViterbi(DIALOGUE_HMM, observations);
  const predict = hmmPredictNext(DIALOGUE_HMM, observations);
  const top = forward.state || 'unknown';
  const confidence = forward.confidence ? `${forward.confidence.num}/${forward.confidence.den}` : '0/1';
  const jsonDist = jsonDistribution(forward.distribution);
  const result: DialogueBelief = {
    ok: true,
    session: key,
    model: DIALOGUE_HMM.name || 'dialogue-intent-hmm-v1',
    observations,
    ...(jsonDist ? { distribution: jsonDist } : {}),
    ...(smooth.smoothed ? {
      smoothed: smooth.smoothed.map((step) => ({
        t: step.t, observation: step.observation, distribution: jsonDistribution(step.distribution)!,
      })),
    } : {}),
    ...(vit.ok && vit.path ? { viterbiPath: vit.path } : {}),
    ...(predict.ok ? {
      ...(predict.nextState ? { nextState: predict.nextState } : {}),
      ...(predict.stateDistribution ? { nextStateDistribution: jsonDistribution(predict.stateDistribution) } : {}),
      ...(predict.nextObservation ? { nextObservation: jsonDistribution(predict.nextObservation) } : {}),
      ...(predict.entropyBits != null ? { entropyBits: predict.entropyBits } : {}),
    } : {}),
    topState: top,
    confidence,
    explanation: `HMM ${DIALOGUE_HMM.name}: top state ${top} (${confidence}) over ${observations.length} observation${observations.length === 1 ? '' : 's'}; next likely state ${predict.nextState || 'unknown'}`,
  };
  BELIEF_CACHE.set(key, { seq: lastSeq, value: result });
  return result;
}
