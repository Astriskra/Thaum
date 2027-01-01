// Standalone phatic reactions ("oh", "WOW", "草", "嗯", "?").
//
// A reaction is a whole-message closed-class token, never an embedded
// instruction, a code snippet or a file name. Parsing is deterministic: it
// keeps case, repeated letters/characters and punctuation so the reply can
// mirror the user's intensity, and it uses only fixed-vocabulary category tags.
//
// Replies are state-aware through the session's folded dialogue log plus a
// light message-history scan for callers that have no event log yet.

import { dialogueEvents } from './dialogue.js';
import { stripHarnessRef } from './normalize.js';

export type ReactionKind =
  | 'surprise'
  | 'alarm'
  | 'confusion'
  | 'acknowledgement'
  | 'amusement'
  | 'approval'
  | 'interrupt'
  | 'skepticism'
  | 'apology'
  | 'mash';

export type ReactionScript = 'latin' | 'han' | 'punctuation';
export type ReactionPunctuation = 'none' | 'question' | 'exclamation' | 'ellipsis' | 'period' | 'mixed';
export type ReactionCase = 'upper' | 'title' | 'lower' | 'none';

export interface ReactionValue {
  /** The user's exact trimmed message. */
  text: string;
  /** Fixed-vocabulary dialogue-act category. */
  kind: ReactionKind;
  /** Dictionary phrase after repeat-collapsing (lowercase for Latin). */
  base: string;
  /** Coarse expressive strength: 1 calm, 2 marked, 3 strong. */
  intensity: 1 | 2 | 3;
  case: ReactionCase;
  /** Maximum extra repeated characters in one run (0 when none). */
  repeats: number;
  punctuation: ReactionPunctuation;
  script: ReactionScript;
  locale: 'en' | 'zhcn';
}

export type PreviousAct =
  | 'help'
  | 'fallback'
  | 'explanation'
  | 'question'
  | 'edit-success'
  | 'edit-failure'
  | 'reaction'
  | 'greeting'
  | 'unknown';

export interface ReactionContext {
  previousAct: PreviousAct;
  previousOutcome?: string;
  consecutiveReactions: number;
  lastAssistantText?: string;
}

const HAN_RE = /[\u3400-\u4dbf\u4e00-\u9fff]/u;
const FULLWIDTH_PUNCT_RE = /[？！。，、；：]/;
const DIFF_OR_CODE_RE = /```|(?:^|\n)\s*(?:diff --git[ \t]|---[ \t]|\+\+\+[ \t]|@@[ \t@]|\*\*\* (?:Begin Patch|Update File|Add File|Delete File))|[{}\[\];=<>`]/;
const ALLOWED_BODY_RE = /^[\p{L}\p{N}\s'’-]+$/u;
const PUNCT_TAIL_RE = /^(.*?)([!！?？.。…~～,，]*)$/u;
const PUNCT_ONLY_CONFUSION_RE = /^(?:\?+|？+|(?:\?!|\?！|!\?|！？)+)$/u;

const EN_KINDS: Record<string, ReactionKind> = {
  // surprise / realization
  'oh': 'surprise', 'ooh': 'surprise', 'ah': 'surprise', 'aha': 'surprise',
  'wow': 'surprise', 'whoa': 'surprise', 'woah': 'surprise', 'woo': 'surprise',
  'no way': 'surprise', 'oh wow': 'surprise', 'omg': 'surprise', 'oh my god': 'surprise',
  'oh my': 'surprise', 'gosh': 'surprise', 'geez': 'surprise', 'jeez': 'surprise',
  // alarm
  'oh no': 'alarm', 'uh oh': 'alarm', 'uh-oh': 'alarm', 'yikes': 'alarm',
  'oops': 'alarm', 'whoops': 'alarm', 'oh dear': 'alarm', 'oh crap': 'alarm',
  'oh god': 'alarm', 'oh shoot': 'alarm',
  // confusion
  'huh': 'confusion', 'hm': 'confusion', 'hmm': 'confusion', 'eh': 'confusion',
  'what': 'confusion', 'say what': 'confusion', 'wait what': 'confusion',
  'uh': 'confusion', 'uhh': 'confusion', 'um': 'confusion', 'umm': 'confusion',
  'er': 'confusion', 'erm': 'confusion',
  // apology / social repair
  'sorry': 'apology', 'so sorry': 'apology', 'very sorry': 'apology',
  'sorry about that': 'apology', 'sorry for that': 'apology',
  'sorry for the trouble': 'apology', 'sorry to bother you': 'apology',
  'my bad': 'apology', 'my apologies': 'apology', 'apologies': 'apology',
  'pardon': 'apology', 'excuse me': 'apology',
  // acknowledgement
  'ok': 'acknowledgement', 'okay': 'acknowledgement', 'k': 'acknowledgement',
  'kk': 'acknowledgement', 'got it': 'acknowledgement', 'gotcha': 'acknowledgement',
  'sure': 'acknowledgement', 'alright': 'acknowledgement', 'all right': 'acknowledgement',
  'right': 'acknowledgement', 'fine': 'acknowledgement', 'yes': 'acknowledgement',
  'yeah': 'acknowledgement', 'yep': 'acknowledgement', 'yup': 'acknowledgement',
  'i see': 'acknowledgement', 'understood': 'acknowledgement', 'noted': 'acknowledgement',
  'uh huh': 'acknowledgement', 'mm': 'acknowledgement', 'mhm': 'acknowledgement',
  // amusement
  'lol': 'amusement', 'lmao': 'amusement', 'lmfao': 'amusement', 'rofl': 'amusement',
  'roflmao': 'amusement', 'haha': 'amusement', 'hahaha': 'amusement',
  'hahahaha': 'amusement', 'hahahahaha': 'amusement', 'heh': 'amusement',
  'hehe': 'amusement', 'hehehe': 'amusement', 'pfft': 'amusement', 'xd': 'amusement',
  '233': 'amusement',
  // approval
  'nice': 'approval', 'cool': 'approval', 'awesome': 'approval', 'great': 'approval',
  'good': 'approval', 'sweet': 'approval', 'neat': 'approval', 'perfect': 'approval',
  'niiice': 'approval', 'fire': 'approval', '666': 'approval',
  // interrupt
  'wait': 'interrupt', 'hold on': 'interrupt', 'hold up': 'interrupt', 'stop': 'interrupt',
  'wait a sec': 'interrupt', 'wait a second': 'interrupt', 'pause': 'interrupt',
  // skepticism
  'really': 'skepticism', 'seriously': 'skepticism', 'for real': 'skepticism',
  'no kidding': 'skepticism', 'are you sure': 'skepticism', 'you sure': 'skepticism',
  'huh really': 'skepticism', 'doubt': 'skepticism',
};

const ZH_KINDS: Record<string, ReactionKind> = {
  // surprise / realization
  '啊': 'surprise', '哇': 'surprise', '哇塞': 'surprise', '卧槽': 'surprise',
  '我靠': 'surprise', '天哪': 'surprise', '天啊': 'surprise', '哎呀': 'surprise',
  '诶': 'surprise', '欸': 'surprise', '哦唷': 'surprise',
  // alarm
  '完了': 'alarm', '坏了': 'alarm', '哎哟': 'alarm', '糟糕': 'alarm', '糟了': 'alarm',
  // confusion
  '啥': 'confusion', '什么': 'confusion', '什么意思': 'confusion', '啥意思': 'confusion',
  '怎么': 'confusion',
  // acknowledgement
  '哦': 'acknowledgement', '嗯': 'acknowledgement', '好': 'acknowledgement',
  '好的': 'acknowledgement', '行': 'acknowledgement', '可以': 'acknowledgement',
  '收到': 'acknowledgement', '明白': 'acknowledgement', '懂了': 'acknowledgement',
  '好嘞': 'acknowledgement', '中': 'acknowledgement',
  // apology / social repair
  '抱歉': 'apology', '对不起': 'apology', '不好意思': 'apology', '我的错': 'apology',
  '抱歉啊': 'apology', '不好意思啊': 'apology',
  // amusement
  '草': 'amusement', '哈': 'amusement', '笑死': 'amusement', '乐': 'amusement',
  // approval
  '牛': 'approval', '牛逼': 'approval', '厉害': 'approval', '赞': 'approval',
  '棒': 'approval', '不错': 'approval', '好耶': 'approval', '太棒了': 'approval',
  // interrupt
  '等等': 'interrupt', '等一下': 'interrupt', '停': 'interrupt', '慢着': 'interrupt',
  '且慢': 'interrupt', '先别': 'interrupt',
  // skepticism
  '真的': 'skepticism', '真的假的': 'skepticism', '是吗': 'skepticism',
  '不会吧': 'skepticism', '当真': 'skepticism',
};

function punctuationKind(punct: string): ReactionPunctuation {
  if (!punct) return 'none';
  const hasQ = /[?？]/.test(punct);
  const hasBang = /[!！]/.test(punct);
  if (hasQ && hasBang) return 'mixed';
  if (hasQ) return 'question';
  if (hasBang) return 'exclamation';
  if (/^(?:\.{2,}|…+)$/.test(punct)) return 'ellipsis';
  if (/^[.。]+$/.test(punct)) return 'period';
  return 'mixed';
}

function maxRepeat(body: string): number {
  let max = 0;
  for (const m of body.matchAll(/([\p{L}\p{N}])\1+/gu)) {
    max = Math.max(max, m[0].length - 1);
  }
  return max;
}

/** Read-only view of the closed-class reaction lexicons for conformance tests. */
export const REACTION_LEXICONS: Readonly<{ en: Readonly<Record<string, ReactionKind>>; zh: Readonly<Record<string, ReactionKind>> }> = {
  en: EN_KINDS,
  zh: ZH_KINDS,
};

/** Deterministic collision report: keys present in both scripts with conflicting kinds. */
export function reactionLexiconCollisions(): Array<{ key: string; en: ReactionKind; zh: ReactionKind }> {
  const out: Array<{ key: string; en: ReactionKind; zh: ReactionKind }> = [];
  for (const key of Object.keys(EN_KINDS).sort()) {
    if (Object.prototype.hasOwnProperty.call(ZH_KINDS, key) && ZH_KINDS[key] !== EN_KINDS[key]) {
      out.push({ key, en: EN_KINDS[key]!, zh: ZH_KINDS[key]! });
    }
  }
  return out;
}

function collapseLatinRepeats(body: string): string {
  return body.toLowerCase().replace(/([a-z])\1+/g, '$1');
}

/** Dictionary aliases for words whose normal spelling has repeated letters (sorry → sory). */
const EN_COLLAPSED_KINDS: Record<string, ReactionKind> = {};
for (const [phrase, kind] of Object.entries(EN_KINDS)) {
  EN_COLLAPSED_KINDS[collapseLatinRepeats(phrase)] = kind;
}

function collapseHanRepeats(body: string): string {
  return body.replace(/\s+/g, '').replace(/([\u3400-\u4dbf\u4e00-\u9fff])\1+/gu, '$1');
}

const KEYBOARD_ROWS = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm'];

/**
 * Deterministic keyboard-mash detector: a whole-message single token of
 * adjacent keys (e.g. asdfghjkl, qwerty, zxcv) or a long same-key run.
 * Ordinary words are protected by requiring a contiguous four-key row run and
 * by only treating the message as a reaction when it is the whole message.
 */
export function isKeyboardMash(input: unknown): boolean {
  const body = String(input ?? '').trim();
  if (!/^[A-Za-z]{4,24}$/.test(body)) return false;
  const lower = body.toLowerCase();
  if (EN_KINDS[collapseLatinRepeats(lower)]) return false;
  if (/([a-z])\1{3,}/.test(lower)) return true;
  for (const row of KEYBOARD_ROWS) {
    const reverse = [...row].reverse().join('');
    for (const seq of [row, reverse]) {
      for (let i = 0; i + 4 <= seq.length; i += 1) {
        if (lower.includes(seq.slice(i, i + 4))) return true;
      }
    }
  }
  return false;
}

/**
 * Parse a whole-message standalone reaction, or return null.
 *
 * Anything with more words, code/diff shape, quotes, paths, operators or an
 * instruction is deliberately rejected so normal task/code paths keep it.
 */
export function parseReaction(input: unknown): ReactionValue | null {
  const raw = stripHarnessRef(String(input ?? '')).trim();
  if (!raw || raw.includes('\n') || DIFF_OR_CODE_RE.test(raw)) return null;
  if (raw.length > 40) return null;

  // Punctuation-only messages: only question marks are reactions; "..." stays a no-op.
  if (!/[\p{L}\p{N}]/u.test(raw)) {
    if (!PUNCT_ONLY_CONFUSION_RE.test(raw)) return null;
    const punct = punctuationKind(raw);
    const zhcn = FULLWIDTH_PUNCT_RE.test(raw);
    return {
      text: raw,
      kind: 'confusion',
      base: '?',
      intensity: raw.length > 1 ? 2 : 1,
      case: 'none',
      repeats: Math.max(0, raw.length - 1),
      punctuation: punct,
      script: 'punctuation',
      locale: zhcn ? 'zhcn' : 'en',
    };
  }

  const m = PUNCT_TAIL_RE.exec(raw);
  if (!m) return null;
  const body = String(m[1] ?? '').replace(/\s+/g, ' ').trim();
  const punctRaw = String(m[2] ?? '');
  if (!body || !ALLOWED_BODY_RE.test(body)) return null;
  const punctuation = punctuationKind(punctRaw);

  if (HAN_RE.test(body)) {
    const rawHan = body.replace(/\s+/g, '');
    if ([...rawHan].length > 10) return null;
    const collapsed = collapseHanRepeats(rawHan);
    const base = ZH_KINDS[rawHan] !== undefined ? rawHan : collapsed;
    let kind = ZH_KINDS[rawHan] ?? ZH_KINDS[collapsed];
    // "啊？" / "嗯？" read as confusion; bare "啊" is surprise, bare "嗯" acknowledgement.
    if (!kind && base === '哦' && punctuation === 'question') kind = 'confusion';
    if (!kind) return null;
    if ((base === '啊' || base === '嗯') && punctuation === 'question') kind = 'confusion';
    const repeats = maxRepeat(rawHan);
    let intensity = 1;
    if (repeats >= 1) intensity += 1;
    if (repeats >= 3) intensity += 1;
    if (punctuation === 'exclamation' || punctuation === 'mixed' && /[!！]/.test(punctRaw)) intensity += 1;
    return {
      text: raw, kind, base, intensity: Math.min(3, intensity) as 1 | 2 | 3,
      case: 'none', repeats, punctuation, script: 'han', locale: 'zhcn',
    };
  }

  if (!/^[A-Za-z0-9\s'’-]+$/.test(body)) return null;
  if (body.split(/\s+/).length > 4) return null;
  const letters = body.replace(/[^A-Za-z]/g, '');
  if (letters.length > 24) return null;
  let c: ReactionCase = 'none';
  if (letters.length) {
    if (letters.length >= 2 && letters === letters.toUpperCase()) c = 'upper';
    else if (/^[A-Z][a-z]+$/.test(body)) c = 'title';
    else c = 'lower';
  }
  const rawBase = body.toLowerCase().replace(/\s+/g, ' ').trim();
  const collapsed = collapseLatinRepeats(body).replace(/\s+/g, ' ').trim();
  const base = EN_KINDS[rawBase] ? rawBase : collapsed;
  let kind = EN_KINDS[rawBase] ?? EN_KINDS[collapsed] ?? EN_COLLAPSED_KINDS[collapsed];
  if (!kind && isKeyboardMash(body)) kind = 'mash';
  if (!kind) return null;
  if (kind === 'mash') {
    const repeats = Math.max(0, maxRepeat(body) - maxRepeat(base));
    let intensity = 1;
    if (c === 'upper') intensity += 1;
    if (repeats >= 1) intensity += 1;
    if (punctuation === 'exclamation' || (punctuation === 'mixed' && /[!！]/.test(punctRaw))) intensity += 1;
    return {
      text: raw, kind, base: body.toLowerCase(), intensity: Math.min(3, intensity) as 1 | 2 | 3,
      case: c, repeats, punctuation, script: 'latin', locale: 'en',
    };
  }
  const repeats = Math.max(0, maxRepeat(body) - maxRepeat(base));
  let intensity = 1;
  if (c === 'upper') intensity += 1;
  if (repeats >= 1) intensity += 1;
  if (punctuation === 'exclamation' || (punctuation === 'mixed' && /[!！]/.test(punctRaw))) intensity += 1;
  return {
    text: raw, kind, base, intensity: Math.min(3, intensity) as 1 | 2 | 3,
    case: c, repeats, punctuation, script: 'latin', locale: 'en',
  };
}

/* ----------------------------- previous turn facts ----------------------- */

const HELP_MARKER_RE = /Paste a diff and I turn it into edits|Accepted: unified diff|undo the last 3 edits|replace all "old" with "new"/;
const EDIT_TOOL_RE = /^(?:edit|write|patch|multiedit|multi_edit|str_replace|str_replace_editor|apply_patch|create_file|replace|replace_in_file)$/i;
const FAILURE_TEXT_RE = /\b(?:nothing was applied|failed|failure|rejected|refused|couldn't|could not|not applied|not found|not unique|permission denied|no such file|error|did not apply|couldn't verify)\b/i;

function messageText(m: Record<string, any>): string {
  const c = m?.content;
  if (typeof c === 'string') return c;
  if (Array.isArray(c)) return c.map((p) => (typeof p === 'string' ? p : String(p?.text ?? p?.content ?? ''))).filter(Boolean).join('\n');
  if (c && typeof c === 'object') return String((c as any).text ?? (c as any).content ?? '');
  return '';
}

export function looksLikeHelpText(text: unknown): boolean {
  const t = String(text ?? '');
  return t.length > 80 && HELP_MARKER_RE.test(t);
}

interface MessageContext {
  act: PreviousAct;
  outcome?: string;
  lastAssistantText?: string;
}

function inferMessageContext(messages: readonly Record<string, any>[], lastUserIdx: number): MessageContext | null {
  if (lastUserIdx <= 0) return null;
  let prevUser = -1;
  for (let i = lastUserIdx - 1; i >= 0; i -= 1) {
    if (messages[i]?.role === 'user') { prevUser = i; break; }
  }
  const start = prevUser + 1;
  let lastAssistant = '';
  let hadEditCall = false;
  let failedEdit = false;
  let assistantSaidFailure = false;
  for (let i = start; i < lastUserIdx; i += 1) {
    const m = messages[i];
    if (!m) continue;
    if (m.role === 'assistant') {
      const t = messageText(m);
      if (t.trim()) lastAssistant = t;
      if (Array.isArray(m.tool_calls)) {
        for (const tc of m.tool_calls) {
          const name = String(tc?.function?.name ?? tc?.name ?? '');
          if (EDIT_TOOL_RE.test(name)) hadEditCall = true;
        }
      }
    } else if (m.role === 'tool') {
      const t = messageText(m);
      if (m.isError === true || FAILURE_TEXT_RE.test(t)) failedEdit = true;
    }
  }
  if (lastAssistant) {
    if (looksLikeHelpText(lastAssistant)) return { act: 'help', outcome: 'ok', lastAssistantText: lastAssistant };
    if (FAILURE_TEXT_RE.test(lastAssistant)) assistantSaidFailure = true;
  }
  if (hadEditCall) {
    const failed = failedEdit || assistantSaidFailure;
    const outcome = failed ? 'failed' : 'ok';
    return { act: failed ? 'edit-failure' : 'edit-success', outcome, ...(lastAssistant ? { lastAssistantText: lastAssistant } : {}) };
  }
  if (assistantSaidFailure) return { act: 'edit-failure', outcome: 'failed', lastAssistantText: lastAssistant };
  if (lastAssistant) {
    if (/\?\s*$/.test(lastAssistant.trim())) return { act: 'question', outcome: 'ask', lastAssistantText: lastAssistant };
    return { act: 'explanation', outcome: 'ok', lastAssistantText: lastAssistant };
  }
  return null;
}

function classifyDialogueDecision(decision: { mode?: string; format?: string; intent?: string; ops?: number; outcome?: string }): PreviousAct {
  const intent = String(decision.intent ?? 'unknown');
  const format = String(decision.format ?? 'unknown');
  const outcome = String(decision.outcome ?? 'unknown');
  if (intent === 'reaction') return 'reaction';
  if (intent === 'help') return 'help';
  if (intent === 'ping') return 'greeting';
  if (outcome === 'ask' || ['ask', 'ask-text', 'ask-clarify', 'repair-ask', 'api-sync', 'confirm'].includes(format)) return 'question';
  if (outcome === 'error' || outcome === 'blocked' || /fail|blocked|truncated-read|unresolved|repair-stale|verify-failed|no-project/.test(format)) return 'edit-failure';
  if (intent === 'apply' || Number(decision.ops) > 0 || ['terminal', 'repair', 'verified', 'verify-read', 'verify-repair', 'test-result', 'test-run', 'test-after-edit'].includes(format)) return 'edit-success';
  if (intent === 'unknown' || format === 'unknown' || format === 'nl:unknown') return 'fallback';
  if (format === 'nl:reaction') return 'reaction';
  if (intent === 'question' || intent === 'out-of-scope' || intent === 'identity' || intent === 'capabilities' || intent === 'compaction' || intent === 'auth-guide' || intent === 'network-help' || format.startsWith('nl:')) return 'explanation';
  return 'unknown';
}

/** Infer what the assistant did on the turn before this user message. */
export function inferReactionContext(
  messages: readonly Record<string, any>[],
  session = 'default',
  lastUserIdx?: number,
  currentValue?: ReactionValue,
): ReactionContext {
  const msgs = Array.isArray(messages) ? messages : [];
  let idx = lastUserIdx;
  if (idx === undefined || idx < 0) {
    for (let i = msgs.length - 1; i >= 0; i -= 1) {
      if (msgs[i]?.role === 'user') { idx = i; break; }
    }
  }
  const currentIdx = idx ?? msgs.length;
  const msgCtx = currentIdx > 0 ? inferMessageContext(msgs, currentIdx) : null;

  const events = dialogueEvents(session);
  let consecutive = 0;
  for (let i = events.length - 1; i >= 0 && events[i]?.decision?.intent === 'reaction'; i -= 1) consecutive += 1;
  if (consecutive === 0) {
    // Message-only callers have no event log: count prior user reaction turns.
    let i = currentIdx - 1;
    while (i >= 0) {
      while (i >= 0 && msgs[i]?.role !== 'user') i -= 1;
      if (i < 0) break;
      if (!parseReaction(messageText(msgs[i]))) break;
      consecutive += 1;
      i -= 1;
      if (consecutive >= 5) break;
    }
  }

  const prev = events.length ? events[events.length - 1]! : null;
  let previousAct: PreviousAct = 'unknown';
  let previousOutcome: string | undefined;
  if (prev) {
    previousAct = classifyDialogueDecision(prev.decision);
    previousOutcome = String(prev.decision.outcome ?? '');
  }
  // The assistant's actual text is the ground truth for help vs short fallback.
  if (msgCtx?.lastAssistantText && looksLikeHelpText(msgCtx.lastAssistantText)) {
    previousAct = 'help';
    if (!previousOutcome) previousOutcome = 'ok';
  } else if (previousAct === 'fallback' && msgCtx?.lastAssistantText) {
    previousAct = 'fallback';
  }
  // If no dialogue event exists (or it only knows an unknown fallback), prefer
  // the message scan's description of the last assistant turn.
  if (!prev && msgCtx) {
    previousAct = msgCtx.act;
    previousOutcome = msgCtx.outcome;
  } else if (msgCtx && (previousAct === 'fallback' || previousAct === 'unknown') && msgCtx.act !== 'explanation') {
    previousAct = msgCtx.act;
    if (msgCtx.outcome) previousOutcome = msgCtx.outcome;
  }
  void currentValue;
  return {
    previousAct,
    ...(previousOutcome ? { previousOutcome } : {}),
    consecutiveReactions: consecutive,
    ...(msgCtx?.lastAssistantText ? { lastAssistantText: msgCtx.lastAssistantText } : {}),
  };
}

/* --------------------------------- replies -------------------------------- */

function pickIntensity(intensity: number, low: string, mid: string, high: string): string {
  return intensity >= 3 ? high : intensity >= 2 ? mid : low;
}

function applyPunctuation(text: string, value: ReactionValue): string {
  if (value.locale === 'zhcn') return text;
  if (value.punctuation === 'ellipsis') {
    if (text.endsWith('?')) return `${text.slice(0, -1)}...`;
    return `${text.replace(/[.!]+$/, '')}...`;
  }
  if (value.punctuation === 'question') {
    if (text === 'Oh?') return 'Oh? What is it?';
    if (text.endsWith('.')) return `${text.slice(0, -1)}?`;
    if (text.endsWith('!')) return `${text.slice(0, -1)}?`;
  }
  return text;
}

function englishReply(value: ReactionValue, ctx: ReactionContext): string {
  const consecutive = ctx.consecutiveReactions;
  const tier = value.intensity;
  if (consecutive >= 2 && value.kind !== 'interrupt') {
    return pickIntensity(tier, 'Still here.', 'Still here — go on.', 'Still here. Take your time.');
  }
  switch (value.kind) {
    case 'surprise': {
      if (ctx.previousAct === 'help') {
        return pickIntensity(tier,
          'Yeah. I dumped the whole manual on you.',
          'Yeah — that was the whole manual.',
          'Yeah. I dumped the whole manual on you. Sorry about that.');
      }
      if (ctx.previousAct === 'fallback') {
        return pickIntensity(tier,
          'Yeah. That was a miss on my side.',
          'Yeah — I missed that one.',
          'Yeah. I really missed that one — sorry.');
      }
      if (ctx.previousAct === 'edit-success') {
        if (value.base === 'wow' || value.base === 'whoa' || value.base === 'woah') {
          return pickIntensity(tier, 'Wow indeed.', 'Wow indeed!', 'Wow indeed. Clean apply.');
        }
        return pickIntensity(tier,
          'Oh? Clean apply, or suspiciously clean?',
          'Oh! Clean apply, or suspiciously clean?',
          'Wow indeed. Clean apply.');
      }
      if (ctx.previousAct === 'edit-failure') {
        return pickIntensity(tier,
          'Yeah. Want me to unpack the failure?',
          'Yeah, that one failed. Want me to unpack it?',
          'Yeah. That failed hard — want me to unpack the failure?');
      }
      if (ctx.previousAct === 'question') {
        return pickIntensity(tier, 'Oh? What is your answer?', 'Oh! Go ahead.', 'Whoa — go ahead, what is it?');
      }
      if (ctx.previousAct === 'explanation') {
        return pickIntensity(tier, 'Oh? Which part?', 'Oh — which part?', 'Whoa — which part?');
      }
      if (ctx.previousAct === 'reaction') {
        return pickIntensity(tier, 'Mm-hm.', 'Mm-hm!', 'Mm-hm. I hear you.');
      }
      return pickIntensity(tier, 'Oh?', 'Oh!', 'Whoa!');
    }
    case 'alarm': {
      if (ctx.previousAct === 'edit-failure') {
        return pickIntensity(tier, 'Yeah. Want the failure unpacked?', 'Yeah — that went sideways. Want the failure unpacked?', 'Yeah. That really went sideways. Want me to unpack it?');
      }
      if (ctx.previousAct === 'edit-success') {
        return pickIntensity(tier, 'It landed — want me to double-check it?', 'It did land — want me to verify it?', 'It landed. Want me to look again?');
      }
      if (ctx.previousAct === 'help') return pickIntensity(tier, 'Yeah, that was a lot. Want the short version?', 'Yeah — that was a wall of text. Want the short version?', 'Yeah, sorry. That was the whole manual — want the short version?');
      return pickIntensity(tier, 'Yeah. Want me to look at what went wrong?', 'Yikes. Want me to look at what went wrong?', 'Yikes — let me look at what went wrong.');
    }
    case 'confusion': {
      if (ctx.previousAct === 'edit-success') return pickIntensity(tier, 'The change landed. Want me to explain what changed?', 'Which part is unclear — the edit or the result?', 'Okay — what part lost you? I can unpack the change.');
      if (ctx.previousAct === 'edit-failure') return pickIntensity(tier, 'The edit did not land. Want me to unpack why?', 'Which part lost you — the failure or the fix?', 'Okay, let me slow down: the edit failed. Want the why?');
      if (ctx.previousAct === 'help') return pickIntensity(tier, 'Fair. Name the command you want.', 'Fair — that was a lot. Which command do you need?', 'Which part of that manual do you need?');
      if (ctx.previousAct === 'question') return pickIntensity(tier, 'Which option is unclear?', 'Which choice lost you?', 'Which part of the question lost you?');
      return pickIntensity(tier, 'Which part lost you?', 'Which part? I can say it shorter.', 'Which part lost you? I will say it shorter.');
    }
    case 'acknowledgement': {
      if (ctx.previousAct === 'question') return pickIntensity(tier, 'Got it.', 'Got it — I will go with that.', 'Got it. Thanks.');
      if (ctx.previousAct === 'edit-failure') return pickIntensity(tier, 'Got it.', 'Got it. Say the word if you want the failure unpacked.', 'Got it. I will leave it there unless you want the failure unpacked.');
      return pickIntensity(tier, 'Got it.', 'Got it!', 'Got it — thanks.');
    }
    case 'amusement': {
      return pickIntensity(tier, 'lol', 'lol!', 'lol lol');
    }
    case 'approval': {
      if (ctx.previousAct === 'edit-success') return pickIntensity(tier, 'Nice.', 'Nice!', 'Nice — glad it landed.');
      return pickIntensity(tier, 'Nice.', 'Cool!', 'Awesome!');
    }
    case 'interrupt': {
      if (ctx.previousAct === 'edit-success') return pickIntensity(tier, 'Pausing. Go ahead.', 'Paused — go ahead.', 'Paused. I am listening.');
      return pickIntensity(tier, 'Pausing. Go ahead.', 'Paused. Go ahead.', 'Paused — I am listening.');
    }
    case 'apology': {
      if (ctx.previousAct === 'help') return pickIntensity(tier, 'No worries — that was a lot.', 'No worries. That was a wall of text.', 'No need to apologize — that was a lot to read.');
      if (ctx.previousAct === 'fallback') return pickIntensity(tier, 'All good.', 'All good — I missed that one.', 'All good — that miss was on me.');
      if (ctx.previousAct === 'edit-failure') return pickIntensity(tier, 'No need to apologize. Want me to retry?', 'All good — want me to retry or unpack the failure?', 'Please don\'t apologize — want me to retry or unpack it?');
      if (ctx.previousAct === 'edit-success') return pickIntensity(tier, 'No need — it landed fine.', 'All good — it landed fine.', 'No need to apologize — the edit landed fine.');
      if (ctx.previousAct === 'question') return pickIntensity(tier, 'No worries — take your time.', 'No worries. Your call.', 'All good — take your time.');
      if (ctx.previousAct === 'explanation') return pickIntensity(tier, 'No need — what do you need?', 'No need to apologize — what do you need?', 'No need to apologize — what can I help with?');
      return pickIntensity(tier, 'Sorry for what?', 'Sorry for what — did something go wrong?', 'Sorry for what? Tell me what happened and I will look.');
    }
    case 'mash': {
      if (ctx.previousAct === 'help') return pickIntensity(tier, 'Looks like a keyboard slip. Name one command and I will keep it short.', 'Keyboard slip? Name one command and I will keep it short.', 'Looks like a keyboard slip — tell me the one command you want.');
      if (ctx.previousAct === 'fallback') return pickIntensity(tier, 'Looks like a keyboard slip — what did you mean?', 'Keyboard slip? Tell me what you meant.', 'Keyboard slip — say what you meant and I will try again.');
      if (ctx.previousAct === 'edit-failure') return pickIntensity(tier, 'Looks like a keyboard slip — want the failure unpacked?', 'Keyboard slip? Want me to unpack the failure?', 'Looks like a keyboard slip — want me to explain what failed?');
      return pickIntensity(tier, 'Looks like a keyboard slip — what did you mean?', 'Keyboard slip? What did you mean?', 'Looks like a keyboard slip — tell me what you meant.');
    }
    case 'skepticism': {
      if (ctx.previousAct === 'help') return pickIntensity(tier, 'Fair — I did dump the manual. Ask for a specific command.', 'Fair. That was a manual — ask for a specific command.', 'Fair enough. Name the command and I will keep it short.');
      if (ctx.previousAct === 'edit-success') return pickIntensity(tier, 'Yes, it landed. Want the diff or the proof?', 'It really landed. Want the proof?', 'Seriously, it landed — want the certificate?');
      if (ctx.previousAct === 'edit-failure') return pickIntensity(tier, 'No, it failed. I can show why.', 'It really did fail. Want the reason?', 'Seriously — it failed. Want me to show why?');
      if (ctx.previousAct === 'explanation') return pickIntensity(tier, 'Which claim do you doubt?', 'Which part sounds off?', 'Which claim do you doubt? I can back it with evidence.');
      return pickIntensity(tier, 'Fair enough — what part?', 'Seriously — what part?', 'Okay, seriously — what part?');
    }
  }
}

function chineseReply(value: ReactionValue, ctx: ReactionContext): string {
  const consecutive = ctx.consecutiveReactions;
  const tier = value.intensity;
  if (consecutive >= 2 && value.kind !== 'interrupt') {
    return pickIntensity(tier, '还在。', '还在，你继续说。', '还在，慢慢来。');
  }
  switch (value.kind) {
    case 'surprise': {
      if (ctx.previousAct === 'help') return pickIntensity(tier, '嗯，刚才把整份手册都倒给你了。', '是，刚才那就是整份手册。', '嗯，确实把整份手册都倒给你了，抱歉。');
      if (ctx.previousAct === 'fallback') return pickIntensity(tier, '嗯，刚才没接住。', '是，刚才我没认出来。', '嗯，刚才确实是我没接住，抱歉。');
      if (ctx.previousAct === 'edit-success') return pickIntensity(tier, '嗯？改得挺干净，还是太干净了？', '哦？这次应用得很干净。', '哇，这次真的很顺。');
      if (ctx.previousAct === 'edit-failure') return pickIntensity(tier, '嗯，失败了。要我拆开说原因吗？', '是，这次没改成。要我讲讲失败原因吗？', '唉，这次失败得挺彻底。要我拆开说吗？');
      if (ctx.previousAct === 'explanation') return pickIntensity(tier, '哦？哪部分？', '哦——哪部分没懂？', '哇——哪部分？');
      if (ctx.previousAct === 'question') return pickIntensity(tier, '哦？你的答案是什么？', '哦，你说。', '哇，你说。');
      if (value.base === '卧槽' || value.base === '我靠') return pickIntensity(tier, '卧槽？', '卧槽！', '卧槽？？');
      if (value.base === '哇' || value.base === '哇塞') return pickIntensity(tier, '哇？', '哇！', '哇塞！');
      return pickIntensity(tier, '哦？', '哦！', '哇！');
    }
    case 'alarm': {
      if (ctx.previousAct === 'edit-failure') return pickIntensity(tier, '嗯，要我拆开说失败原因吗？', '嗯，这次不太顺。要我拆开说吗？', '嗯，这次真不太顺。要我拆开说吗？');
      if (ctx.previousAct === 'help') return pickIntensity(tier, '嗯，刚才是一大段。要短版吗？', '是，刚才太长了。要短版吗？', '嗯，抱歉，刚才把整份手册都倒出来了。要短版吗？');
      return pickIntensity(tier, '哎呀。要我看看哪里出问题吗？', '哎呀，要我看看吗？', '哎呀——我来看看哪里不对。');
    }
    case 'confusion': {
      if (ctx.previousAct === 'edit-success') return pickIntensity(tier, '改动落地了。要我解释改了什么吗？', '哪部分没懂——改动还是结果？', '好，我慢一点：改动已经落地。要我拆开说吗？');
      if (ctx.previousAct === 'edit-failure') return pickIntensity(tier, '改动没落地。要我说明原因吗？', '哪部分没懂——失败原因还是修法？', '好，我慢一点：这次没改成。要我细说吗？');
      if (ctx.previousAct === 'help') return pickIntensity(tier, '嗯，刚才太长了。你想用哪个命令？', '哪部分手册没懂？说个命令名就行。', '哪部分没懂？只说你想做什么也行。');
      if (ctx.previousAct === 'question') return pickIntensity(tier, '哪个选项没懂？', '哪个选择没懂？', '哪部分问题没懂？');
      if (value.base === '啊' || value.base === '?') return pickIntensity(tier, '啊？怎么了', '啊？哪部分没懂？', '啊？？怎么了，慢点说。');
      return pickIntensity(tier, '哪部分没懂？', '哪部分没懂？我可以说短一点。', '哪部分没懂？我尽量说简单点。');
    }
    case 'acknowledgement': {
      const base = value.base;
      if (base === '哦') return pickIntensity(tier, '哦。', '哦，知道了。', '哦——明白了。');
      if (base === '好的' || base === '好') return pickIntensity(tier, '好。', '好的。', '好嘞。');
      if (base === '明白' || base === '懂了') return pickIntensity(tier, '明白。', '明白。', '明白了。');
      if (ctx.previousAct === 'question') return pickIntensity(tier, '嗯。', '嗯，就按这个来。', '好，听你的。');
      return pickIntensity(tier, '嗯。', '嗯，好。', '嗯，知道了。');
    }
    case 'amusement': {
      return pickIntensity(tier, '草', '草！', '草草草');
    }
    case 'approval': {
      if (ctx.previousAct === 'edit-success') return pickIntensity(tier, '不错。', '不错！', '漂亮，顺利落地了。');
      return pickIntensity(tier, '不错。', '牛！', '太棒了！');
    }
    case 'interrupt': {
      return pickIntensity(tier, '停。你说。', '等等，你说。', '先停一下，我听着。');
    }
    case 'apology': {
      if (ctx.previousAct === 'help') return pickIntensity(tier, '没事，刚才确实太长了。', '没关系，刚才是一大段。', '不用道歉，刚才确实太长了。');
      if (ctx.previousAct === 'fallback') return pickIntensity(tier, '没事。', '没关系，刚才没接住。', '没事，刚才是我没认出。');
      if (ctx.previousAct === 'edit-failure') return pickIntensity(tier, '不用道歉。要我重试吗？', '没事，要我重试还是拆开说失败原因？', '别道歉，要我重试还是讲清楚哪里失败？');
      if (ctx.previousAct === 'edit-success') return pickIntensity(tier, '不用，顺利改好了。', '没事，改动已经落地了。', '不用道歉，这次改得很顺。');
      if (ctx.previousAct === 'question') return pickIntensity(tier, '没关系，慢慢来。', '没事，你慢慢说。', '不用道歉，慢慢来。');
      if (ctx.previousAct === 'explanation') return pickIntensity(tier, '不用，需要我做什么？', '不用道歉，你想让我做什么？', '不用道歉，需要我帮什么？');
      return pickIntensity(tier, '怎么突然道歉？', '为什么道歉——出什么事了吗？', '怎么突然道歉？告诉我发生了什么，我看看。');
    }
    case 'mash': {
      if (ctx.previousAct === 'help') return pickIntensity(tier, '看起来是键盘滑了一下。说一个命令，我简短讲。', '乱敲了？说一个命令名，我简短说。', '像是键盘乱敲——说你想用的那个命令就行。');
      if (ctx.previousAct === 'fallback') return pickIntensity(tier, '像是键盘乱敲——你想说什么？', '乱敲了？你想表达什么？', '看起来是键盘乱敲——说下你的意思，我再试。');
      if (ctx.previousAct === 'edit-failure') return pickIntensity(tier, '像是键盘乱敲——要我展开失败原因吗？', '乱敲了？要我拆开说失败原因吗？', '看起来是键盘乱敲——要我解释哪里失败吗？');
      return pickIntensity(tier, '像是键盘乱敲——你想说什么？', '乱敲了？你想表达什么？', '看起来是键盘乱敲——说一下你的意思。');
    }
    case 'skepticism': {
      if (ctx.previousAct === 'help') return pickIntensity(tier, '确实，刚才把手册倒出来了。说个命令名，我简短说。', '确实是一大段。你想看哪个命令？', '好吧，刚才确实太长了。说具体命令，我简短回答。');
      if (ctx.previousAct === 'edit-success') return pickIntensity(tier, '真的，改动已经落地。要看 diff 或证明吗？', '真落地了。要看证明吗？', '真的——落地了。要看证书吗？');
      if (ctx.previousAct === 'edit-failure') return pickIntensity(tier, '没有，失败了。我可以说明原因。', '真的失败了。要看原因吗？', '真的——失败了。要我拆开说吗？');
      return pickIntensity(tier, '真的。哪里觉得不对？', '真的，哪里可疑？', '真的——哪里觉得不对？');
    }
  }
}

/** Build a short, proportional, state-aware reply for a parsed reaction. */
export function reactionReply(value: ReactionValue, ctx: ReactionContext = { previousAct: 'unknown', consecutiveReactions: 0 }): string {
  const text = value.locale === 'zhcn' ? chineseReply(value, ctx) : englishReply(value, ctx);
  return applyPunctuation(text, value);
}

/**
 * Reply for a short unknown message after help/fallback. Used by the intent
 * fallback so a reaction loop never repeats the full manual.
 */
export function fallbackClarification(previousAct: PreviousAct, locale: 'en' | 'zhcn'): string {
  if (locale === 'zhcn') {
    if (previousAct === 'help' || previousAct === 'fallback') return '刚才已经给过提示了——你到底想做什么？直接说，或说 `help` 看命令列表。';
    return '没太听懂。你想做什么？可以贴 diff、说个短命令，或说 `help` 看命令列表。';
  }
  if (previousAct === 'help' || previousAct === 'fallback') {
    return 'I already gave the long list — what are you trying to do? Tell me directly, or say `help` for the command list.';
  }
  return 'I did not catch that — what are you trying to do? Paste a diff, give a short command, or say `help` for the command list.';
}
