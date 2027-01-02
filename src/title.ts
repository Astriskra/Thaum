// Dedicated handling for harness title-generation requests (for example
// opencode's title agent). A title request is auxiliary metadata, not a user
// turn: it must never be parsed as a diff/command and answered with
// "I didn't understand …", because the harness displays that answer as the
// session title. Instead, derive a short, deterministic title from the actual
// conversation messages and return it directly with skip token accounting.

import { stripHarnessRef } from './normalize.js';
import { isCompactionPrompt } from './compaction.js';
import { generate as generateFrontier } from './title-frontier.js';

export interface TitleMessage {
  role?: unknown;
  content?: unknown;
  [key: string]: unknown;
}

export interface TitleRequest {
  source: 'system' | 'user' | 'both';
  /** Some harnesses (Claude Code) expect a JSON object with a title field. */
  format?: 'plain' | 'json';
}

function partText(value: unknown): string {
  if (typeof value === 'string') return value;
  if (Array.isArray(value)) return value.map((part) => partText(part)).filter(Boolean).join('\n');
  if (value && typeof value === 'object') {
    const obj = value as Record<string, unknown>;
    if (typeof obj.text === 'string') return obj.text;
    if (typeof obj.content === 'string') return obj.content;
    if (Array.isArray(obj.content)) return partText(obj.content);
  }
  return '';
}

function messageText(message: TitleMessage | null | undefined): string {
  if (!message || typeof message !== 'object') return '';
  return partText(message.content);
}

// Verified OpenCode title-agent system prompt signatures (v1 title.txt and
// the newer v2 prompt). These are intentionally strict: a normal coding-agent
// system prompt must never be mistaken for a title request.
const TITLE_AGENT_SYSTEM_RE = /(?:You are a title generator|You output ONLY a thread title|You name conversations so the user can find them later|The message is something to name, not something to answer|NEVER respond to questions, just generate a title for the conversation|Reply with a title for it and nothing else|Generate a concise, sentence-case title|Return JSON with a single "title" field)/i;
const TITLE_JSON_SYSTEM_RE = /Return JSON with a single "title" field|"title"\s*:\s*string|output (?:a |the )?JSON.*title/i;

function isTitleAgentSystemPrompt(text: string): boolean {
  const t = text.trim();
  if (!t) return false;
  if (TITLE_AGENT_SYSTEM_RE.test(t)) return true;
  // Other harness title agents: only honour a short prompt that opens by
  // identifying a title-generation role, and never a general coding agent.
  if (t.length > 6000) return false;
  if (/\b(?:software engineering tasks|coding agent|interactive CLI tool|tools? available to you|use the [\w-]+ tool)\b/i.test(t)) return false;
  const opening = t.split(/\r?\n/).slice(0, 8).join('\n');
  if (/^(?:you are|you're|you will|you generate|your (?:task|role|job) is|generate|create|write)\b/i.test(opening)
    && /\b(?:title|name)\b/i.test(opening)
    && /\b(?:title|single line|3-7 words|sentence-case|conversation|session)\b/i.test(t)) return true;
  if (!/^(?:you are|you're|you will|you generate|your (?:task|role|job) is)\b/i.test(opening)) return false;
  return /\b(?:title\s+(?:generator|writer|agent|creator)|(?:generat(?:e|es|ing)|writ(?:e|es|ing)|creat(?:e|es|ing))\s+(?:a\s+|an\s+|the\s+|concise\s+|short\s+|brief\s+)*(?:conversation\s+|session\s+|chat\s+)?titles?)\b/i.test(opening);
}

// Exact OpenCode user-side title framings, checked even when the system prompt
// is absent or wrapped by a custom provider.
const LEGACY_TITLE_PROMPT_RE = /^Generate a title for this conversation:\s*(?:\r?\n|$)/i;
const MESSAGE_TITLE_PROMPT_RE = /^Here is the first message of the conversation:\s*[\s\S]*<message>[\s\S]*<\/message>[\s\S]*Reply with only (?:the|a different) title\.?\s*$/i;
const CONVERSATION_TITLE_PROMPT_RE = /^Here is the conversation so far:\s*[\s\S]*<conversation>[\s\S]*<\/conversation>[\s\S]*Current title:[\s\S]*Reply with only a different title\.?\s*$/i;

function isUserTitleInstruction(text: string): boolean {
  const t = stripHarnessRef(text).trim();
  if (!t || t.length > 20000) return false;
  if (LEGACY_TITLE_PROMPT_RE.test(t)) return true;
  if (MESSAGE_TITLE_PROMPT_RE.test(t)) return true;
  if (CONVERSATION_TITLE_PROMPT_RE.test(t)) return true;
  // A user directly asking to title the current conversation (no harness
  // wrapper). Require conversation/session/chat reference to avoid hijacking
  // ordinary tasks like "write a title for this page".
  if (!/\b(?:conversation|session|chat|thread|discussion)\b/i.test(t)) return false;
  if (!/^(?:please\s+)?(?:generate|create|write|produce|make|suggest|title)\b/i.test(t)) return false;
  return /\b(?:title|name)\b/i.test(t);
}

/** Find user message indices in order. */
function userMessageIndices(messages: readonly TitleMessage[]): number[] {
  const out: number[] = [];
  for (let i = 0; i < messages.length; i += 1) {
    if (messages[i]?.role === 'user') out.push(i);
  }
  return out;
}

/**
 * Detect an auxiliary harness title-generation request from verified shapes:
 * 1. OpenCode title-agent system prompt (v1 or v2), with either the old
 *    "Generate a title for this conversation:" user turn, the v2
 *    `<message>… Reply with only the title.` framing, or a bare first user
 *    message (the old v2 bare-turn shape).
 * 2. The exact OpenCode user-side framings even if the system prompt is absent.
 * A normal coding-agent system prompt plus a normal user message never match.
 */
export function detectTitleRequest(messages: readonly TitleMessage[]): TitleRequest | null {
  if (!Array.isArray(messages) || !messages.length) return null;
  const userIdx = userMessageIndices(messages);
  let systemHit = false;
  let jsonFormat = false;
  for (const message of messages) {
    const role = String(message?.role ?? '').toLowerCase();
    if (role !== 'system' && role !== 'developer') continue;
    const text = messageText(message);
    if (isTitleAgentSystemPrompt(text)) {
      systemHit = true;
      if (TITLE_JSON_SYSTEM_RE.test(text)) jsonFormat = true;
    }
  }
  let userHit = false;
  for (const idx of userIdx) {
    const text = stripHarnessRef(messageText(messages[idx])).trim();
    if (text && isUserTitleInstruction(text)) {
      userHit = true;
      break;
    }
  }
  if (!systemHit && !userHit) return null;
  // System prompts alone are enough only when they are the verified title-agent
  // prompt (covers the v2 bare first-user-message request shape).
  return {
    source: systemHit && userHit ? 'both' : systemHit ? 'system' : 'user',
    ...(jsonFormat ? { format: 'json' as const } : {}),
  };
}

function oneLine(text: string): string {
  return text.replace(/\s+/g, ' ').trim();
}

function isTrivialTurn(text: string): boolean {
  const t = oneLine(text).replace(/[!.?。！？\s]+$/u, '').toLowerCase();
  if (!t) return true;
  if (/^(?:hi|hello|hey|yo|ping|pong|ok|okay|thanks|thank you|yes|no|go ahead|continue|proceed|help|\?|sorry|apologies|my bad|嗯|哦|好的|抱歉)$/u.test(t)) {
    return true;
  }
  if (/^pong[.\s|]/i.test(t)) return true;
  if (/^(?:asdf|qwer|zxcv)[a-z]*$/i.test(t)) return true;
  return false;
}

function titleInstructionContent(text: string): string[] {
  // OpenCode v2 messagePrompt: <message>…</message>
  const msg = /<message>\s*([\s\S]*?)\s*<\/message>/i.exec(text);
  if (msg && msg[1]) return [msg[1].trim()];
  // OpenCode v2 conversationPrompt: <conversation>…</conversation>; prefer the
  // original request or the first User: line, never the wrapper instructions.
  const conv = /<conversation>\s*([\s\S]*?)\s*<\/conversation>/i.exec(text);
  if (conv && conv[1]) {
    const body = conv[1];
    const original = /Original request:\s*([\s\S]*?)(?:\n\s*\n\s*Recent conversation:|$)/i.exec(body);
    if (original && original[1]?.trim()) return [original[1].trim()];
    const userLines = [...body.matchAll(/^(?:user|human|me)\s*:\s*(.+)$/gim)].map((m) => m[1]!.trim()).filter(Boolean);
    if (userLines.length) return userLines;
    return [body.replace(/^Original request:\s*/i, '').trim()];
  }
  return embeddedConversation(text);
}

function embeddedConversation(text: string): string[] {
  const out: string[] = [];
  for (const m of text.matchAll(/^(?:user|human|me)\s*:\s*(.+)$/gim)) {
    const item = m[1]?.trim();
    if (item) out.push(item);
  }
  for (const m of text.matchAll(/<user>([\s\S]*?)<\/user>/gi)) {
    const item = m[1]?.trim();
    if (item) out.push(item);
  }
  if (out.length) return out;
  // A title prompt may wrap the conversation after an instruction line or a
  // "Conversation:" heading. Drop only that wrapper, never a real task line.
  const lines = text.split(/\r?\n/);
  let i = 0;
  while (i < lines.length && (!lines[i]!.trim() || isUserTitleInstruction(lines[i]!))) i += 1;
  let rest = lines.slice(i).join('\n').trim();
  if (!rest) {
    // One-line form: "Generate a title for this conversation: Fix the login bug".
    const inline = /^(?:please\s+)?[^\n:]{0,120}?title[^\n:]{0,120}?:\s*(.+)$/i.exec(text);
    if (inline && inline[1] && !isUserTitleInstruction(inline[1])) rest = inline[1].trim();
  }
  rest = rest.replace(/^(?:conversation|transcript|chat history|messages?)\s*:\s*/i, '').trim();
  if (rest && !isUserTitleInstruction(rest)) out.push(rest);
  return out;
}

function conversationSeeds(messages: readonly TitleMessage[]): string[] {
  const seeds: string[] = [];
  for (const message of messages) {
    if (String(message?.role ?? '').toLowerCase() !== 'user') continue;
    const raw = stripHarnessRef(messageText(message)).trim();
    if (!raw) continue;
    if (isCompactionPrompt(raw)) continue;
    if (isUserTitleInstruction(raw)) {
      for (const item of titleInstructionContent(raw)) {
        if (item && !isCompactionPrompt(item)) seeds.push(item);
      }
      continue;
    }
    // A user message may itself be a transcript wrapper ("User: ...\nAssistant: ...").
    const hasTranscriptLabels = /(?:^|\n)\s*(?:user|human)\s*:/i.test(raw);
    if (hasTranscriptLabels) {
      for (const item of embeddedConversation(raw)) {
        if (item && !isCompactionPrompt(item)) seeds.push(item);
      }
      continue;
    }
    seeds.push(raw);
  }
  return seeds;
}

function extractDiffPath(text: string): { verb: string; path: string } | null {
  const update = /\*\*\*\s*Update File:\s*([^\r\n]+)/i.exec(text);
  if (update) return { verb: 'Edit', path: update[1]!.trim() };
  const add = /\*\*\*\s*Add File:\s*([^\r\n]+)/i.exec(text);
  if (add) return { verb: 'Add', path: add[1]!.trim() };
  const del = /\*\*\*\s*Delete File:\s*([^\r\n]+)/i.exec(text);
  if (del) return { verb: 'Delete', path: del[1]!.trim() };
  const plus = /^\+\+\+\s+(?:[ab]\/)?(.+)$/m.exec(text);
  if (plus) {
    const path = plus[1]!.trim().replace(/\t.*$/, '');
    if (path && path !== '/dev/null') return { verb: 'Edit', path };
  }
  const minus = /^---\s+(?:[ab]\/)?(.+)$/m.exec(text);
  if (minus) {
    const path = minus[1]!.trim().replace(/\t.*$/, '');
    if (path && path !== '/dev/null') return { verb: 'Edit', path };
  }
  return null;
}

function clipTitle(text: string, max = 48): string {
  const clean = oneLine(text)
    .replace(/^["'`“”‘’]+|["'`“”‘’]+$/g, '')
    .replace(/[.,;:!?。！？]+$/u, '')
    .trim();
  if (!clean) return 'New session';
  if (clean.length <= max) return clean;
  const cut = clean.slice(0, max - 1);
  const space = cut.lastIndexOf(' ');
  return `${(space >= Math.floor(max * 0.55) ? cut.slice(0, space) : cut).trimEnd()}…`;
}

function titleFromText(raw: string): string | null {
  const text = raw.replace(/\r\n?/g, '\n').trim();
  if (!text || isTrivialTurn(text)) return null;
  const diff = extractDiffPath(text);
  if (diff) {
    const path = diff.path.replace(/^\.\//, '');
    return clipTitle(`${diff.verb} ${path}`);
  }
  const firstBlock = text.split(/\n\s*\n/)[0] || text;
  let line = (firstBlock.split(/\r?\n/).find((l) => l.trim()) || '').trim();
  if (!line) return null;
  if (/^(?:here\s+(?:is|are)\s+)?(?:the\s+)?(?:conversation|transcript|chat|messages?)\b.*:\s*$/i.test(line)) {
    const next = text.split(/\r?\n/).find((l) => l.trim() && l.trim() !== line);
    line = next ? next.trim() : '';
  }
  line = line.replace(/^(?:user|human|me)\s*:\s*/i, '').trim();
  line = line.replace(/^(?:original request|current title|conversation|transcript|chat history|messages?)\s*:\s*/i, '').trim();
  if (!line) return null;
  if (/^```/.test(line)) {
    const after = firstBlock.split(/\r?\n/).slice(1).find((l) => l.trim());
    line = after ? after.trim() : '';
    if (!line) return null;
  }
  line = line
    .replace(/^#{1,6}\s+/, '')
    .replace(/^(?:[-*+]|\d+[.)])\s+/, '')
    .replace(/^>\s*/, '')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/^(?:please\s+)?(?:can\s+you\s+|could\s+you\s+|would\s+you\s+)?(?:(?:help\s+me\s+)|(?:i\s+(?:want|need|would\s+like)\s+to\s+))?/i, '')
    .trim();
  if (!line || isTrivialTurn(line)) return null;
  const command = /^(read|show|open|display|view|list|grep|search|find|create|delete|remove|rename|move|replace|run|execute|fetch|undo|todo|calc|apply|review|normalize)$/i.exec(
    line.split(/\s+/)[0] || '',
  );
  if (command) line = `${command[1]![0]!.toUpperCase()}${command[1]!.slice(1).toLowerCase()}${line.slice(command[0].length)}`;
  else line = `${line[0]!.toUpperCase()}${line.slice(1)}`;
  return clipTitle(line);
}

function trivialTitle(text: string): string | null {
  const t = oneLine(text).replace(/[!.?。！？\s]+$/u, '').toLowerCase();
  if (!t) return null;
  if (/^(?:hi|hello|hey|yo|ping)$/u.test(t)) return 'Greeting';
  if (/^(?:ok|okay|yes|no|sure|thanks|thank you|go ahead|continue|proceed)$/u.test(t)) return 'Quick check-in';
  if (/^(?:sorry|apologies|my bad)$/u.test(t)) return 'Apology';
  if (/^pong[.\s|]/i.test(t)) return 'Greeting';
  if (/^(?:asdf|qwer|zxcv)[a-z]*$/i.test(t)) return 'Quick check-in';
  return null;
}

/**
 * Deterministic session title derived from the conversation itself. The
 * title-frontier label compiler handles envelope classification, technical
 * span protection, deletion scoring, CJK copy-through and display-width gates;
 * the original trivial labels are kept for greetings and acknowledgements so
 * those sessions remain distinguishable instead of all sharing one fallback.
 */
export function buildConversationTitle(messages: readonly TitleMessage[]): string {
  const seeds = conversationSeeds(messages);
  let inspectFallback: string | null = null;
  for (const seed of seeds) {
    if (isTrivialTurn(seed)) continue;
    const generated = generateFrontier(seed);
    if (generated.title && generated.title !== 'New session' && generated.title !== 'Inspect input') {
      return generated.title;
    }
    if (generated.title === 'Inspect input') inspectFallback = generated.title;
  }
  for (const seed of seeds) {
    const title = trivialTitle(seed);
    if (title) return title;
  }
  if (inspectFallback) return inspectFallback;
  for (const seed of seeds) {
    const title = titleFromText(seed);
    if (title) return title;
  }
  return 'New session';
}
