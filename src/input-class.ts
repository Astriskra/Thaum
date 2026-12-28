// Early input-class claim: classify the last user turn before any expensive
// pipeline runs. Greetings and no-ops must never pay for history analysis,
// token counting, normalization or semantic framing.

import { proven, isPass, type Claim, type EvidenceRef } from './claim.js';
import { isGreeting } from './intents.js';
import { stripHarnessRef } from './normalize.js';
import { parseReaction } from './reactions.js';

export type InputClass = 'greeting' | 'noop' | 'reaction' | 'patch' | 'question' | 'command';

export interface InputClassValue {
  kind: InputClass;
  text: string;
  reason: string;
}

const PATCH_MARKER_RE = /(?:^|\n)[ \t]*(?:diff --git[ \t]|---[ \t]|\+\+\+[ \t]|@@[ \t@]|\*\*\* (?:Begin Patch|Update File|Add File|Delete File|End Patch))/;
const QUESTION_START_RE = /^(?:who|what|where|when|why|which|how|is|are|was|were|do|does|did|can|could|should|would|will|has|have|may)\b/i;
const QUESTION_TAIL_RE = /(?:[?？]\s*$|(?:吗|呢|什么|哪个|哪里|为什么|怎么|是否)[?？]?\s*$)/u;

function claimOf(kind: InputClass, raw: string, id: string, reason: string, note: string): Claim<InputClassValue> {
  const evidence: EvidenceRef[] = [{ kind: 'input-class', id, note }];
  return proven({ kind, text: raw, reason }, evidence, { about: ['input:last-user'] });
}

/**
 * Classify the last user input into one of five classes. The returned claim
 * carries the pattern evidence used to choose the class; a null/absent input is
 * a `noop` rather than an error.
 */
export function classifyInput(input: unknown): Claim<InputClassValue> {
  const raw = String(input ?? '');
  const text = stripHarnessRef(raw).trim();
  if (!text) return claimOf('noop', raw, 'empty', 'empty or whitespace-only input', 'nothing remains after stripping harness refs and whitespace');
  if (PATCH_MARKER_RE.test(text)) return claimOf('patch', raw, 'diff-syntax', 'diff or patch syntax', 'line begins with unified/git/patch markers');
  if (isGreeting(text)) return claimOf('greeting', raw, 'greeting-grammar', 'greeting form', 'whole message matches the greeting grammar');
  const reaction = parseReaction(text);
  if (reaction) {
    return claimOf('reaction', raw, `reaction-${reaction.kind}`, `standalone ${reaction.kind} reaction`,
      `whole message is a ${reaction.kind} reaction (${reaction.script}, intensity ${reaction.intensity})`);
  }
  if (!/[\p{L}\p{N}]/u.test(text)) return claimOf('noop', raw, 'punctuation-only', 'punctuation-only input', 'input has no letters or digits and is not a question-mark reaction');
  if (QUESTION_START_RE.test(text) || QUESTION_TAIL_RE.test(text)) {
    return claimOf('question', raw, 'question-form', 'question form', 'interrogative opener or question punctuation');
  }
  return claimOf('command', raw, 'command-form', 'command or instruction', 'not a greeting, no-op, diff, reaction or question');
}

/** The usable class of a claim, or null when the claim is not established. */
export function inputClassOf(claim: Claim<InputClassValue> | null | undefined): InputClass | null {
  if (!claim || !isPass(claim) || !claim.value) return null;
  return claim.value.kind;
}
