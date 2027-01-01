// Dedicated handling for harness title-generation requests (for example
// opencode's title agent). A title request is auxiliary metadata, not a user
// turn: it must never be parsed as a diff/command and answered with
// "I didn't understand …", because the harness displays that answer as the
// session title. Instead, derive a short, deterministic title from the actual
// conversation messages and return it directly with skip token accounting.

import { stripHarnessRef } from './normalize.js';
import { isCompactionPrompt } from './compaction.js';

export interface TitleMessage {
  role?: unknown;
  content?: unknown;
  [key: string]: unknown;
}

export interface TitleRequest {
  source: 'system' | 'user' | 'both';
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

const TITLE_GENERATOR_RE = /\btitle\s+(?:generator|generation)\b|\b(?:generating|creating|writing|producing|making|summarizing)\s+(?:a\s+|an\s+|the\s+)?(?:short\s+|concise\s+|brief\s+)?titles?\b|\btitles?\s+for\s+(?:a\s+|the\s+)?(?:conversations?|sessions?|chats?)\b/i;

function isSystemTitleInstruction(text: string): boolean {
  if (TITLE_GENERATOR_RE.test(text)) return true;
  if (/\b(?:generate|generates|generating|create|creates|creating|write|writes|writing|produce|produces|producing|make|makes|making|suggest|suggests|suggesting|summarize|summarizes|summarizing|condense|condenses|condensing|return|returns|returning|output|outputs|outputting)\b[^\n]{0,120}\b(?:titles?|names?)\b/i.test(text)) {
    return true;
  }
  if (/\b(?:return|output|reply)\s+(?:only\s+)?(?:the\s+|a\s+)?(?:short\s+|concise\s+)?titles?\b/i.test(text)) return true;
  return /\b(?:conversation|session|chat|thread)\s+(?:titles?|names?)\b/i.test(text)
    && /\b(?:generate|create|write|produce|make|suggest|return|output|summarize|condense|you are|you will|your task)\b/i.test(text);
}

function isUserTitleInstruction(text: string): boolean {
  const t = stripHarnessRef(text).trim();
  if (!t || t.length > 8000) return false;
  if (TITLE_GENERATOR_RE.test(t)) return true;
  // A bare instruction line ("Generate a title:") followed by a transcript.
  if (/^(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?(?:generate|create|write|produce|make|suggest|give\s+me)\s+(?:a\s+|an\s+|the\s+)?(?:short\s+|concise\s+|brief\s+)?title\s*[:.]?\s*$/i.test(t)) {
    return true;
  }
  if (/^(?:please\s+)?title\s+(?:this|the)\s+(?:conversation|session|chat|thread)\b/i.test(t)) return true;
  // Require a conversation/session/chat reference so an ordinary task like
  // "write a title for this page" is never hijacked as title generation.
  if (!/\b(?:conversation|session|chat|thread|discussion|messages?|transcript|above|following)\b/i.test(t)) return false;
  if (!/\b(?:generate|generates|generating|create|creates|creating|write|writes|writing|produce|produces|producing|make|makes|making|suggest|suggests|suggesting|summarize|summarizes|summarizing|condense|condenses|condensing|return|returns|returning|output|outputs|outputting|give)\b/i.test(t)) return false;
  if (/\b(?:titles?|names?)\b/i.test(t)) return true;
  return false;
}

/** Find the last user message index, or -1 when there is none. */
function lastUserIndex(messages: readonly TitleMessage[]): number {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i]?.role === 'user') return i;
  }
  return -1;
}

/**
 * Detect an auxiliary title-generation request. System/developer prompts are
 * checked for title-agent instructions; the last user message is checked for a
 * direct request such as "Generate a title for this conversation:".
 */
export function detectTitleRequest(messages: readonly TitleMessage[]): TitleRequest | null {
  if (!Array.isArray(messages) || !messages.length) return null;
  let systemHit = false;
  for (const message of messages) {
    const role = String(message?.role ?? '').toLowerCase();
    if (role !== 'system' && role !== 'developer') continue;
    if (isSystemTitleInstruction(messageText(message))) {
      systemHit = true;
      break;
    }
  }
  const lastIdx = lastUserIndex(messages);
  const lastText = lastIdx >= 0 ? stripHarnessRef(messageText(messages[lastIdx])).trim() : '';
  const userHit = !!lastText && isUserTitleInstruction(lastText);
  if (!systemHit && !userHit) return null;
  return { source: systemHit && userHit ? 'both' : systemHit ? 'system' : 'user' };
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
    // A user message may itself be a transcript wrapper ("User: ...\nAssistant: ...").
    const hasTranscriptLabels = /(?:^|\n)\s*(?:user|human)\s*:/i.test(raw);
    if (hasTranscriptLabels && !isUserTitleInstruction(raw)) {
      for (const item of embeddedConversation(raw)) {
        if (!isCompactionPrompt(item)) seeds.push(item);
      }
      continue;
    }
    if (isUserTitleInstruction(raw)) {
      for (const item of embeddedConversation(raw)) {
        if (!isCompactionPrompt(item)) seeds.push(item);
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

/**
 * Deterministic session title derived from the conversation itself. The title
 * prompt/instruction text is never used as the title, and output is always a
 * single plain line capped at 48 characters.
 */
export function buildConversationTitle(messages: readonly TitleMessage[]): string {
  const seeds = conversationSeeds(messages);
  // Prefer the first substantive user turn; fall back to any non-trivial turn.
  for (const seed of seeds) {
    if (isTrivialTurn(seed)) continue;
    const title = titleFromText(seed);
    if (title) return title;
  }
  for (const seed of seeds) {
    const title = titleFromText(seed);
    if (title) return title;
  }
  return 'New session';
}
