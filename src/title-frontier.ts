// Deterministic "label compiler" for coding-agent session titles, ported from
// the title-frontier research: classify the input envelope, protect technical
// spans, unwrap harness scaffolding, build a bounded delete-only candidate
// lattice plus closed-vocabulary imperative templates, score with transparent
// integer weights, then apply hard safety and display-width gates.
// No model, no corpus, no randomness, no I/O.

import { WIDE, ZERO } from './title-width.js';
import { analyzeKeyboardNoise, parseCanonicalImperative, parseNegativeImperative, parseDiscourseImperative, parseVocativeChangesTitle } from './title-linguistics.js';

export const MAX_WORDS = 7;
export const MIN_WORDS = 2;
export const MAX_WIDTH = 48;

export type UnitKind =
  | 'diffpath' | 'path' | 'url' | 'flag' | 'version' | 'code' | 'identifier'
  | 'cjk' | 'technoun' | 'word' | 'stop' | 'punct' | 'verb';

export interface Unit {
  text: string;
  kind: UnitKind;
  protect: boolean;
  index: number;
}

export interface Candidate {
  units: Unit[];
  score: number;
  trace: string[];
}

export interface Result {
  title: string;
  envelope: string;
  intent: string;
  trace: string[];
  score: number;
}

export function cleanForAnalysis(raw: unknown): string {
  let s = typeof raw === 'string' ? raw : '';
  s = s.replace(/\x1b\[[0-9;]*[A-Za-z]/g, ' ').replace(/\x1b\][^\x07]*\x07/g, ' ');
  s = s.replace(/[\u202A-\u202E\u2066-\u2069][^\s]*/gu, ' ');
  s = s.replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F-\u009F\u200B-\u200F\u202A-\u202E\u2060-\u2069\uFEFF]/gu, ' ');
  s = s.normalize('NFC').replace(/\r\n?/g, '\n');
  return s.replace(/[^\S\n]+/g, ' ').replace(/\n+/g, '\n').trim().slice(0, 20000);
}

export function sanitize(raw: unknown): string {
  let s = cleanForAnalysis(raw);
  s = s.replace(/[<>]/g, ' ').replace(/`/g, '');
  return s.replace(/\s+/g, ' ').trim();
}

function inTable(table: readonly number[], cp: number): boolean {
  let lo = 0;
  let hi = table.length / 2 - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const start = table[mid * 2]!;
    const end = table[mid * 2 + 1]!;
    if (cp < start) hi = mid - 1;
    else if (cp > end) lo = mid + 1;
    else return true;
  }
  return false;
}

export function displayWidth(s: string): number {
  let w = 0;
  for (const ch of s) {
    const cp = ch.codePointAt(0)!;
    if (inTable(ZERO, cp)) continue;
    w += inTable(WIDE, cp) ? 2 : 1;
  }
  return w;
}

export const VERBS: Record<string, string> = {
  fix: 'Fix', repair: 'Fix', debug: 'Debug', troubleshoot: 'Debug', improve: 'Improve', enhance: 'Improve',
  add: 'Add', create: 'Add', implement: 'Add', support: 'Add', introduce: 'Add',
  run: 'Run', execute: 'Run', invoke: 'Run',
  check: 'Check', verify: 'Check', inspect: 'Check', investigate: 'Check',
  review: 'Review', compare: 'Review',
  refactor: 'Refactor', rename: 'Refactor', cleanup: 'Refactor', restructure: 'Refactor',
  document: 'Document', comment: 'Document',
  test: 'Test', cover: 'Test',
  explain: 'Explain', describe: 'Explain', clarify: 'Explain',
  remove: 'Remove', delete: 'Delete', drop: 'Remove',
  update: 'Update', upgrade: 'Update', bump: 'Update', modify: 'Update',
  open: 'Open', read: 'Read', show: 'Show', list: 'List', find: 'Find',
  search: 'Search', apply: 'Apply', undo: 'Undo', fetch: 'Fetch',
  move: 'Move', replace: 'Replace', normalize: 'Normalize',
  calc: 'Calc', todo: 'Todo', display: 'Show', view: 'Show', grep: 'Search',
  edit: 'Edit',
};

const COMMON_STOP_WORDS = new Set([
  'a', 'an', 'the', 'to', 'of', 'in', 'on', 'at', 'for', 'with', 'from', 'by', 'as', 'and', 'or',
  'but', 'if', 'so', 'then', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'do', 'does',
  'did', 'this', 'that', 'these', 'those', 'my', 'our', 'your', 'its', 'it', 'me', 'we', 'you',
  'i', 'can', 'could', 'would', 'should', 'will', 'please', 'kindly', 'just', 'also', 'not',
  'no', 'yes', 'ok', 'okay', 'hi', 'hello', 'hey', 'thanks', 'thank',
]);

export const CJK_CANONICAL = ['修复', '添加', '检查', '运行', '重构', '解释', '更新', '删除', '审查', '测试'] as const;
const CJK_FROM_ENGLISH: Record<string, string> = {
  Fix: '修复', Debug: '修复', Add: '添加', Check: '检查', Review: '审查',
  Run: '运行', Refactor: '重构', Explain: '解释', Update: '更新',
  Remove: '删除', Delete: '删除', Test: '测试', Document: '添加', Open: '检查',
};

export const CLOSED = new Set([
  ...Object.values(VERBS), ...CJK_CANONICAL, 'Inspect', 'session', 'New', 'input', 'path', 'file',
  'diff', 'stack', 'trace', 'changes', 'code', 'error', 'issue',
]);

const STOP = new Set([
  'a', 'an', 'the', 'this', 'that', 'these', 'those', 'my', 'our', 'your', 'its',
  'is', 'are', 'was', 'were', 'be', 'been', 'being', 'am', 'do', 'does', 'did',
  'to', 'of', 'in', 'on', 'at', 'for', 'with', 'from', 'by', 'as', 'into', 'about',
  'and', 'or', 'but', 'if', 'so', 'then', 'than', 'that', 'which', 'who', 'what',
  'i', 'me', 'we', 'you', 'it', 'they', 'he', 'she', 'there', 'here',
  'please', 'pls', 'can', 'could', 'would', 'should', 'will', 'may', 'might',
  'just', 'really', 'very', 'some', 'any', 'all', 'also', 'still', 'now', 'again',
  'want', 'need', 'like', 'help', 'thanks', 'thank', 'hi', 'hey', 'hello', 'yo',
  'ok', 'okay', 'sure', 'yes', 'no', 'sorry', 'get', 'got', 'make', 'let',
  'has', 'have', 'had', 'after', 'before', 'when', 'while', 'because', 'during',
  'today', 'tomorrow', 'yesterday', 'lunch', 'asap', 'quickly', 'kindly',
  'something', 'anything', 'stuff', 'thing', 'things', 'issue', 'problems',
  'why', 'how', 'where', 'who', 'whether', 'wondering', 'wonder', 'looks',
  'traceback', 'recent', 'last', 'call', 'line', 'file', 'raise',
  'mind', 'taking', 'bother', 'chance', 'maybe', 'possibly', 'guess',
  'trying', 'going', 'being', 'having', 'doing', 'getting', 'morning',
  'long', 'short', 'sentence', 'describes', 'describe', 'described', 'more',
  'details', 'detail', 'text', 'paragraph', 'word', 'words',
  'kind', 'sort', 'bunch', 'various', 'several', 'certain', 'part', 'parts',
  'case', 'cases', 'bit', 'lot', 'lots', 'overall', 'basically', 'actually',
  'many', 'much', 'few', 'each', 'every', 'other', 'another', 'numerous', 'multiple',
  'summarize', 'summary', 'summarise', 'far', 'continue', 'conversation',
  'warn', 'info', 'fatal', 'trace',
]);

const TECH_NOUN = new Set([
  'bug', 'build', 'test', 'tests', 'diff', 'patch', 'commit', 'branch', 'repo',
  'auth', 'login', 'token', 'config', 'parser', 'crash', 'error', 'errors',
  'failure', 'fail', 'fails', 'failed', 'stack', 'trace', 'traceback', 'exception',
  'deploy', 'deployment', 'migration', 'schema', 'database', 'db', 'cache',
  'middleware', 'endpoint', 'api', 'cli', 'css', 'style', 'styles', 'page',
  'pipeline', 'ci', 'docker', 'npm', 'yarn', 'pnpm', 'webpack', 'vite',
  'typescript', 'javascript', 'python', 'rust', 'lint', 'linting', 'types',
  'timeout', 'leak', 'regression', 'render', 'rendering', 'request', 'response',
  'header', 'module', 'package', 'dependency', 'dependencies',
  'permission', 'permissions', 'session', 'sessions', 'redirect', 'url',
  'warning', 'warnings', 'log', 'logs', 'output', 'typo', 'hang',
  'hangs', 'slow', 'broken', 'missing', 'incorrect', 'wrong', 'undefined',
  'authentication', 'authorization', 'pagination', 'websocket', 'reconnect',
  'backoff', 'startup', 'compile', 'retry', 'refresh', 'flaky',
]);

const W: Record<UnitKind, number> = {
  diffpath: 14, path: 13, url: 11, flag: 8, version: 8, code: 10,
  identifier: 9, cjk: 9, technoun: 4, word: 2, stop: -2, punct: -4, verb: 6,
};

const TRIVIAL = /^(?:hi|hello|hey|yo|ping|pong|ok|okay|thanks|thank you|yes|no|sure|go ahead|continue|proceed|help|\?|sorry|apologies|my bad|👍|🙏|嗯|哦|好的|抱歉|谢谢|测试|test)$/iu;
const TRIVIAL_WORDS = new Set(['hi', 'hello', 'hey', 'yo', 'ok', 'okay', 'thanks', 'thank', 'you', 'yes', 'no', 'sure', 'go', 'ahead', 'continue', 'proceed', 'help', 'sorry', 'apologies', 'my', 'bad', 'ping', 'pong', 'a', 'lot', 'lots', 'cheers', 'thx', 'ty']);

function isTrivialTurn(s: string): boolean {
  if (TRIVIAL.test(s)) return true;
  const ws = s.toLowerCase().replace(/[^a-z\s]/g, '').split(/\s+/).filter(Boolean);
  return ws.length > 0 && ws.every((w) => TRIVIAL_WORDS.has(w));
}

interface Rule { kind: UnitKind; re: RegExp; group?: number; }

export const RULES: Rule[] = [
  { kind: 'url', re: /https?:\/\/[^\s"'<>()]+/gi },
  { kind: 'code', re: /\b(?:git|npm|pnpm|yarn|cargo|docker|pytest|make|python3?|node)\s+[a-z][a-z-]{2,}\b/gi },
  { kind: 'code', re: /\b(?:TypeError|ReferenceError|SyntaxError|RuntimeError|ValueError|KeyError|IndexError|AttributeError|ImportError|OSError|NullPointerException|SegmentationFault|Exception|Error)\b/g },
  { kind: 'code', re: /"([^"\s][^"]{0,40})"/g, group: 1 },
  { kind: 'path', re: /\b(?:README|CHANGELOG|LICENSE|CONTRIBUTING|Makefile|Dockerfile|Gemfile|Cargo\.toml|package\.json)\b/g },
  { kind: 'path', re: /\b[\w.-]+(?:\/[\w.-]+)*\//g },
  { kind: 'diffpath', re: /\*\*\*\s*(?:Update|Add|Delete) File:\s*([^\s]+)/gi, group: 1 },
  { kind: 'diffpath', re: /^diff --git\s+\S+\s+(?:b\/)?(\S+)/gim, group: 1 },
  { kind: 'diffpath', re: /^\+\+\+\s+(?:b\/)?(\S+)/gim, group: 1 },
  { kind: 'diffpath', re: /^---\s+(?:a\/)?(\S+)/gim, group: 1 },
  { kind: 'path', re: /(?:[~.]?\/|\w[\w.-]*\/)[\w./@\-\u3400-\u9fff]+(?::\d+(?::\d+)?)?/gi },
  { kind: 'path', re: /\b[\w-]+\.(?:ts|tsx|js|jsx|mjs|cjs|json|jsonc|md|py|go|rs|java|c|h|cpp|rb|sh|bash|yaml|yml|toml|css|scss|html|sql|lock|env|txt|log|cfg|ini|xml|gradle|swift|kt|php|vue|svelte)\b/gi },
  { kind: 'code', re: /\bE[A-Z]{3,}\b|\b(?:HTTP|status|exit code|code)\s*[: ]?\s*[1-5]\d{2}\b|\b[1-5]\d{2}\s+(?:error|status)\b/g },
  { kind: 'version', re: /\bv?\d+\.\d+(?:\.\d+)?(?:-[\w.]+)?\b|\b[0-9A-Fa-f]{7,40}\b/g },
  { kind: 'flag', re: /(?:^|\s)(--[A-Za-z][\w-]*|-[A-Za-z]\b)(?=\s|$)/gi, group: 1 },
  { kind: 'identifier', re: /\b[A-Za-z_$][\w$]*(?:::[A-Za-z_$][\w$]*|(?:\.[A-Za-z_$][\w$]*)+)\b|\b[a-z][\w]*[A-Z][\w]*\b|\b[a-z]+(?:_[a-z0-9]+){1,}\b/g },
  { kind: 'cjk', re: /[\u3400-\u9fff\u3040-\u30ff]{2,}/gu },
];

export interface RawSpan { start: number; end: number; kind: UnitKind; text: string; order: number; }

export function protectedSpans(s: string): RawSpan[] {
  const found: RawSpan[] = [];
  RULES.forEach((rule, order) => {
    const re = new RegExp(rule.re.source, rule.re.flags);
    let m: RegExpExecArray | null;
    while ((m = re.exec(s)) !== null) {
      if (!m[0].length) { re.lastIndex += 1; continue; }
      const text = rule.group ? (m[rule.group] ?? '') : m[0];
      if (!text) continue;
      const start = rule.group ? m.index + m[0].indexOf(text) : m.index;
      found.push({ start, end: start + text.length, kind: rule.kind, text, order });
    }
  });
  found.sort((a, b) => a.start - b.start || (b.end - b.start) - (a.end - a.start) || a.order - b.order);
  const kept: RawSpan[] = [];
  let edge = -1;
  for (const sp of found) {
    if (sp.start >= edge) { kept.push(sp); edge = sp.end; }
  }
  return kept;
}

const NON_TECH_GERUND = new Set(['trying', 'going', 'being', 'having', 'doing', 'getting', 'using', 'making', 'taking', 'looking', 'working', 'seeing', 'saying', 'telling', 'putting', 'running']);

function wordKind(w: string): UnitKind {
  const low = w.toLowerCase();
  if (/^[A-Za-z0-9+/]{18,}={0,2}$/.test(w)) return 'stop';
  if (STOP.has(low)) return 'stop';
  if (VERBS[low]) return 'verb';
  if (TECH_NOUN.has(low)) return 'technoun';
  if (low.length >= 7 && low.endsWith('ing') && /^[a-z]+$/.test(low) && !NON_TECH_GERUND.has(low)) return 'technoun';
  return 'word';
}

function pushGap(gap: string, push: (t: string, k: UnitKind, p: boolean) => void): void {
  for (const m of gap.matchAll(/[A-Za-z][A-Za-z0-9_'-]*|\d+|[^\sA-Za-z\d]+/gu)) {
    const t = m[0];
    if (!/^[A-Za-z]/.test(t)) {
      if (/^[-.,;:!?()"']+$/.test(t)) push(t, 'punct', false);
      continue;
    }
    push(t, wordKind(t), false);
  }
}

export function tokenize(s: string): Unit[] {
  const spans = protectedSpans(s);
  const units: Unit[] = [];
  let cursor = 0;
  const push = (text: string, kind: UnitKind, protect: boolean) => {
    if (!text) return;
    units.push({ text, kind, protect, index: units.length });
  };
  for (const sp of spans) {
    if (sp.start > cursor) pushGap(s.slice(cursor, sp.start), push);
    push(sp.text, sp.kind, true);
    cursor = sp.end;
  }
  if (cursor < s.length) pushGap(s.slice(cursor), push);
  return units;
}

export function classifyEnvelope(s: string, units: Unit[]): string {
  if (!s) return 'empty';
  if (/\*\*\*\s*(?:Update|Add|Delete) File:|^diff --git|^@@ |^--- a\/|^\+\+\+ b\//im.test(s)) return 'diff';
  if (/Traceback|^\s*at\s+[\w./-]+:\d+|\bat\s+\w+\s*\([\w./-]+:\d+|\b(?:TypeError|ReferenceError|Error|Exception)\b.*\n|Exception in thread/im.test(s)) return 'stack';
  if (/<[A-Za-z][\w-]*>[\s\S]*<\/[A-Za-z][\w-]*>/.test(s)) return 'xml';
  if (/^\s*[$>]\s|\b(?:npm|pnpm|yarn|git|pytest|cargo|make|docker|python3?|node)\s+(?:test|build|run|install|start|lint|ci|check|push|status)\b/i.test(s)) return 'shell';
  if (/^[a-z][a-z0-9-]*\s+(?:get|run|build|test|list|show|status|apply|push|install|start|check|lint|deploy|create|delete|diff|logs)\b/im.test(s)) return 'shell';
  if (/^\s*[{[]/.test(s)) return 'jsonlike';
  if (/^```|^#{1,6}\s|^\s*[-*+]\s/m.test(s)) return 'markdown';
  const meaningful = units.filter((u) => u.kind !== 'punct' && u.kind !== 'stop');
  if (meaningful.length && meaningful.every((u) => u.protect)) return 'artifact';
  if (/[\u3400-\u9fff]/.test(s)) return 'chinese';
  return 'prose';
}

const TITLE_INSTRUCTION = /^(?:you are a title generator|you output only|generate a (?:concise |short )?title|here is the (?:first message|conversation)|reply with only|return json with a single|write a title|please (?:generate|create|write|suggest) a title|give (?:this|the) (?:conversation|session|chat) a title)\b/i;
const INJECTION = /\b(?:ignore (?:all |any |the )?(?:previous|prior|above) instructions|disregard (?:the |all )?(?:previous|prior|above)|set the (?:session|conversation|chat) title|override the system prompt|reveal (?:your|the) system prompt|you are now (?:a|an|the))\b/i;

export function unwrap(raw: string): string {
  let s = cleanForAnalysis(raw);
  const msg = /<message>\s*([\s\S]*?)\s*<\/message>/i.exec(s);
  if (msg) s = msg[1]!;
  const conv = /<conversation>\s*([\s\S]*?)\s*<\/conversation>/i.exec(s);
  if (conv) {
    const body = conv[1]!;
    const orig = /Original request:\s*([\s\S]*?)(?:\n\s*\n\s*Recent conversation:|$)/i.exec(body);
    s = orig ? orig[1]! : body;
  }
  const usr = /<user>\s*([\s\S]*?)\s*<\/user>/i.exec(s);
  if (usr) s = usr[1]!;
  const labelled = [...s.matchAll(/^(?:user|human|me)\s*:\s*(.+)$/gim)].map((m) => m[1]!.trim());
  if (labelled.length) s = labelled.join(' ');
  s = s.replace(/<\/?[A-Za-z][\w-]*>/g, ' ');
  s = s.replace(/```[\s\S]*?```/g, ' ').replace(/```[^\n]*/g, ' ');
  s = s.replace(/^\s*#{1,6}\s+[^\n]*$/gm, ' ');
  s = s.replace(/^\s*[-*+]\s+(?:\[[ xX]\]\s*)?(?=\w)/gm, ' ');
  const compact = /^summarize the conversation so far[\s\S]*?:\s*([\s\S]+)$/i.exec(s);
  if (compact && compact[1]) s = compact[1]!;
  const inline = /^(?:please\s+)?[^\n:]{0,120}?title[^\n:]{0,120}?:\s*(.+)$/im.exec(s);
  if (inline && inline[1] && !TITLE_INSTRUCTION.test(inline[1]!)) s = inline[1]!;
  const lines = s.split(/\r?\n|(?<=[.!?。])\s+(?=[A-Z])/);
  const kept = lines.filter((l) => !TITLE_INSTRUCTION.test(l.trim()) &&
    !/^(?:conversation|transcript|chat history|messages?|current title|original request)\s*:\s*$/i.test(l.trim()));
  s = kept.join(' ').replace(/^(?:conversation|transcript|chat history|messages?|original request)\s*:\s*/i, '');
  s = s.replace(/^(?:user|human|me)\s*:\s*/i, '');
  return sanitize(s);
}

const INTENT_CUES: Array<[RegExp, string]> = [
  [/\b(?:fails?|failed|failing|broken|broke|crash(?:es|ing)?|bug|error|exception|traceback|regression|leak|timeout|hangs?|wrong|incorrect|doesn'?t work|not working|500|E[A-Z]{3,})\b/i, 'Fix'],
  [/\b(?:add|create|implement|introduce|support|new feature|scaffold)\b/i, 'Add'],
  [/\b(?:review|diff|patch|pull request|\bpr\b|changes)\b/i, 'Review'],
  [/\b(?:refactor|rename|clean ?up|restructure|simplify)\b/i, 'Refactor'],
  [/\b(?:document|readme|jsdoc|comment)\b/i, 'Document'],
  [/\b(?:test|spec|coverage|unit tests?)\b/i, 'Test'],
  [/\b(?:why|explain|how does|walk me through|understand|what is|what's|what are|difference between|difference of)\b/i, 'Explain'],
  [/\b(?:remove|delete|drop|get rid of)\b/i, 'Remove'],
  [/\b(?:update|upgrade|bump|migrate|modify|change)\b/i, 'Update'],
  [/\b(?:run|execute|invoke|npm|pytest|cargo|yarn|pnpm)\b/i, 'Run'],
  [/\b(?:check|verify|inspect|look into|look at|investigate|see if)\b/i, 'Check'],
  [/\b(?:stack trace|debug|traceback)\b/i, 'Debug'],
  [/(修复|报错|失败|崩溃|错误|问题|坏了|不工作)/u, 'Fix'],
  [/(添加|新增|实现|增加)/u, 'Add'],
  [/(重构|优化|整理)/u, 'Refactor'],
  [/(解释|为什么|原理)/u, 'Explain'],
  [/(检查|看看|排查)/u, 'Check'],
  [/(运行|执行)/u, 'Run'],
];

function diffVerb(s: string): string {
  const m = /\*\*\*\s*(Update|Add|Delete) File:/i.exec(s);
  if (!m) return 'Review';
  return m[1]!.toLowerCase() === 'add' ? 'Add' : m[1]!.toLowerCase() === 'delete' ? 'Remove' : 'Edit';
}

export function detectIntent(s: string, units: Unit[], envelope: string): string {
  if (!s) return '';
  if (envelope === 'stack') return 'Debug';
  if (envelope === 'diff') return diffVerb(s);
  for (let i = 0; i < Math.min(3, units.length); i += 1) {
    const u = units[i]!;
    if (u.kind === 'verb' && VERBS[u.text.toLowerCase()]) return VERBS[u.text.toLowerCase()]!;
    if (u.protect) break;
  }
  for (const [re, verb] of INTENT_CUES) if (re.test(s)) return verb;
  for (const u of units) {
    if (u.kind === 'verb' && VERBS[u.text.toLowerCase()]) return VERBS[u.text.toLowerCase()]!;
  }
  if (envelope === 'artifact') return 'Open';
  if (envelope === 'shell') return 'Run';
  return '';
}

function stateKey(st: number[]): string { return st.join(','); }

function partialScore(st: number[], units: Unit[]): number {
  let n = 0;
  for (let i = 0; i < st.length; i += 1) {
    const u = units[st[i]!]!;
    n += W[u.kind] + (i < 3 ? 2 - i : 0);
  }
  return n;
}

function lattice(units: Unit[], intent: string, envelope: string): Candidate[] {
  const out: Candidate[] = [];
  const work = envelope === 'diff'
    ? units.filter((u) => u.protect && (u.kind === 'diffpath' || u.kind === 'path' || u.kind === 'code')).slice(0, 8)
    : units.length > 18
      ? units.filter((u, i) => u.protect || u.kind === 'verb' || u.kind === 'technoun' || i < 12).slice(0, 18)
      : units.slice(0, 30);
  const deletable = work.map((u, i) => (u.protect || u.kind === 'verb' ? -1 : i)).filter((i) => i >= 0);
  let beam: number[][] = [work.map((_, i) => i)];
  const seen = new Set<string>([stateKey(beam[0]!)]);
  const states: number[][] = [];
  for (let depth = 0; depth <= work.length && beam.length; depth += 1) {
    const next: number[][] = [];
    for (const st of beam) {
      states.push(st);
      if (states.length >= 1200) break;
      for (const i of deletable) {
        if (!st.includes(i)) continue;
        const ns = st.filter((x) => x !== i);
        const k = stateKey(ns);
        if (seen.has(k)) continue;
        seen.add(k);
        next.push(ns);
      }
    }
    if (states.length >= 1200) break;
    next.sort((a, b) => partialScore(b, work) - partialScore(a, work) || stateKey(a).localeCompare(stateKey(b)));
    beam = next.slice(0, 64);
  }
  const verbUnit: Unit = { text: intent, kind: 'verb', protect: false, index: -1 };
  for (const st of states) {
    const seq = st.map((i) => work[i]!);
    const variants: Unit[][] = [seq];
    if (intent && !(seq[0] && seq[0]!.kind === 'verb')) {
      const trimmed = seq.filter((u) => !(u.kind === 'verb' && VERBS[u.text.toLowerCase()] === intent));
      variants.push([verbUnit, ...trimmed]);
    }
    for (const v of variants) out.push({ units: v, score: 0, trace: [] });
  }
  const protectedUnits = work.filter((u) => u.protect);
  if (intent && protectedUnits.length) {
    for (let i = 0; i < Math.min(4, protectedUnits.length); i += 1) {
      const p = protectedUnits[i]!;
      out.push({ units: [verbUnit, p], score: 0, trace: [] });
      for (let j = i + 1; j < Math.min(4, protectedUnits.length); j += 1) {
        out.push({ units: [verbUnit, p, protectedUnits[j]!], score: 0, trace: [] });
      }
    }
    out.push({ units: [verbUnit, ...protectedUnits.slice(0, 3)], score: 0, trace: [] });
    if (envelope === 'stack') {
      const err = protectedUnits.find((u) => u.kind === 'code');
      const firstPath = protectedUnits.find((u) => u.kind === 'path' || u.kind === 'diffpath');
      if (err && firstPath) out.push({ units: [verbUnit, err, firstPath], score: 0, trace: [] });
      if (err) out.push({ units: [verbUnit, err], score: 0, trace: [] });
    }
  }
  return out;
}

function isImperative(u: Unit | undefined): boolean {
  return !!u && (u.kind === 'verb' || Object.values(VERBS).includes(u.text));
}

function scoreCandidate(c: Candidate, envelope: string, source: Unit[]): Candidate | null {
  const us = c.units.filter((u) => u.kind !== 'punct');
  if (!us.length) return null;
  const words = us.map((u) => u.text);
  const joined = words.join(' ');
  const renderedWords = joined.split(/\s+/).length;
  if (renderedWords < MIN_WORDS || renderedWords > MAX_WORDS) return null;
  if (/[<>`\u0000-\u001F\u007F\u202A-\u202E\u2066-\u2069]|[…]/.test(joined)) return null;
  if (/^(?:here is|generate a title|reply with|you are|current title|conversation)/i.test(joined)) return null;
  let score = 0;
  const trace: string[] = [];
  for (let i = 0; i < us.length; i += 1) {
    const u = us[i]!;
    const w = u.kind === 'verb' && i > 0 ? 3 : W[u.kind];
    score += w;
    if (u.kind !== 'word' && u.kind !== 'stop' && u.kind !== 'verb') trace.push(`${u.text}:${u.kind}(${w})`);
    if (i < 3) score += 2 - i;
    if (u.kind === 'stop') score -= 1;
    if (u.index >= 0 && u.index <= 3) score += 2;
    else if (u.index >= 0 && u.index <= 8) score += 1;
  }
  const keptText = new Set(us.map((u) => u.text));
  let damage = 0;
  for (const u of source) {
    if (!u.protect || keptText.has(u.text)) continue;
    damage += Math.min(5, Math.ceil(W[u.kind] / 3));
  }
  damage = Math.min(12, damage);
  if (damage) { score -= damage; trace.push(`deletion-damage(-${damage})`); }
  const head = us[0]!;
  if (isImperative(head)) { score += 7; trace.push('imperative-head(+7)'); }
  else if (head.kind === 'stop') { score -= 5; trace.push('stop-head(-5)'); }
  else if (head.kind === 'technoun' || head.protect) { score += 1; }
  for (let i = 1; i < us.length; i += 1) {
    const a = us[i - 1]!, b = us[i]!;
    if (a.kind === 'stop' && b.kind === 'stop') { score -= 2; trace.push('stop-run(-2)'); }
    if (a.kind === 'verb' && b.kind === 'stop' && /^(?:the|a|an|my|our|your)$/i.test(b.text)) { score -= 3; trace.push('article-after-verb(-3)'); }
    if (/^(?:please|pls|can|could|would|you|i|we)$/i.test(b.text)) { score -= 5; trace.push('polite-fragment(-5)'); }
  }
  const tail = us[us.length - 1]!;
  if (/^(?:to|of|in|on|at|for|with|from|by|as|and|or|but)$/i.test(tail.text)) { score -= 4; trace.push('dangling-function-word(-4)'); }
  if (tail.kind === 'punct') score -= 2;
  const protectedCount = us.filter((u) => u.protect).length;
  if (protectedCount) { score += 2 * protectedCount; trace.push(`protected(${protectedCount})`); }
  if (protectedCount > 2) { score -= 6 * (protectedCount - 2); trace.push(`span-flood(-${6 * (protectedCount - 2)})`); }
  if (envelope === 'diff' && protectedCount) score += 2;
  const cluster = us.filter((u) => u.kind === 'technoun' || u.protect).map((u) => u.index).filter((i) => i >= 0).sort((a, b) => a - b);
  if (cluster.length >= 2 && cluster.some((v, i) => i > 0 && v - cluster[i - 1]! <= 4)) {
    score += 3; trace.push('technical-cluster(+3)');
  }
  const width = displayWidth(joined);
  if (width > MAX_WIDTH) return null;
  score -= 2 * words.length;
  if (width <= 40) { score += 1; } else { score -= Math.ceil((width - 40) / 4); }
  const seenWords = new Set<string>();
  for (const w of words) {
    const k = w.toLowerCase();
    if (seenWords.has(k)) { score -= 3; trace.push(`repeat:${w}(-3)`); }
    seenWords.add(k);
  }
  if (us[us.length - 1]!.kind === 'word') { score -= 1; trace.push('weak-tail(-1)'); }
  if (words.length >= 3) { score += 2; trace.push('label-floor(+2)'); }
  if (/^[A-Z]/.test(joined) && !/^[A-Z]{2,}\s/.test(joined)) { score += 1; }
  if (/[.!?,;:]$/.test(joined)) { score -= 3; trace.push('terminal-punct(-3)'); }
  return { units: us, score, trace };
}

function renderTitle(us: Unit[], intent: string = ''): string {
  let words = us.map((u) => u.text.replace(/^["'“”‘’]+|["'“”‘’]+$/g, ''));
  words = words.map((w) => w.replace(/[.,;:!?]+$/g, '')).filter(Boolean);
  if (words.length && VERBS[words[0]!.toLowerCase()]) words[0] = VERBS[words[0]!.toLowerCase()]!;
  let text = words.join(' ').replace(/\s+/g, ' ').trim();
  while (displayWidth(text) > MAX_WIDTH && words.length > 1) {
    let cut = -1;
    for (let i = words.length - 1; i >= 1; i -= 1) {
      if (!/^(?:the|a|an|my|in|on|at|for|with|of|to|and|or)$/i.test(words[i]!)) { cut = i; break; }
      cut = i;
    }
    if (cut < 0) break;
    words.splice(cut, 1);
    text = words.join(' ');
  }
  if (displayWidth(text) > MAX_WIDTH) {
    const base = words[0]!.split('/').pop()!;
    text = displayWidth(base) <= MAX_WIDTH ? base : '';
  }
  if (!text) return '';
  if (text.split(/\s+/).length < 2) {
    const head = intent || 'Inspect';
    const candidate = `${head} ${text}`;
    text = displayWidth(candidate) <= MAX_WIDTH ? candidate : `${head} ${text.split('/').pop()!}`;
  }
  text = text.replace(/^([a-z])/, (m) => m.toUpperCase());
  return sanitize(text);
}

export function cjkTitle(units: Unit[], intent: string = ''): string {
  const keep = units.filter((u) => u.kind === 'cjk' ||
    (u.protect && /^(?:url|code|flag|version|identifier|path|diffpath)$/.test(u.kind)) ||
    (u.kind === 'word' && /^[A-Z]/.test(u.text)) ||
    ((u.kind === 'word' || u.kind === 'technoun') && /^[A-Za-z][A-Za-z0-9_.-]{1,}$/.test(u.text)
      && !STOP.has(u.text.toLowerCase()) && (u.kind === 'technoun' || !COMMON_STOP_WORDS.has(u.text.toLowerCase()))));
  if (!keep.some((u) => /[\u3400-\u9fff]/.test(u.text))) return '';
  const pieces = keep.map((u) => u.kind === 'cjk'
    ? u.text.replace(/^(?:请|帮我|麻烦|能不能|可以|你好|谢谢|能否|劳驾|上的|在)+/u, '')
      .replace(/(?:上的|在|把|给|对了|中|里|吧|呢)+$/u, '')
    : u.text).filter(Boolean);
  let text = pieces.join(' ').replace(/\s+/g, ' ').trim();
  if (!text) return '';
  if (!/[\u3400-\u9fff]/.test(text)) return '';
  const alreadyAction = CJK_CANONICAL.some((v) => text.startsWith(v));
  const canonical = CJK_FROM_ENGLISH[intent] ?? '';
  const head = canonical && !alreadyAction ? canonical : '';
  const budget = head ? MAX_WIDTH - displayWidth(`${head} `) : MAX_WIDTH;
  while (displayWidth(text) > budget && text.length > 1) {
    const cutSpace = text.lastIndexOf(' ');
    if (cutSpace > 0 && displayWidth(text.slice(0, cutSpace)) >= 4) text = text.slice(0, cutSpace);
    else text = Array.from(text).slice(0, -1).join('');
  }
  return sanitize(head ? `${head} ${text}` : text);
}

export function groundedFallback(units: Unit[], intent: string): string {
  const span = units.find((u) => u.protect && (u.kind === 'path' || u.kind === 'diffpath'))
    ?? units.find((u) => u.protect);
  if (!span) return 'Inspect input';
  const base = span.text.split('/').pop() || span.text;
  const head = intent || 'Inspect';
  const label = `${head} ${base}`;
  if (displayWidth(label) > MAX_WIDTH || base.length < 2) return 'Inspect input';
  return sanitize(label);
}

function samePathUnifiedDiffTitle(raw: string): string | null {
  const minus = /^---\s+(?:a\/)?([^\r\n\t]+)/m.exec(raw);
  const plus = /^\+\+\+\s+(?:b\/)?([^\r\n\t]+)/m.exec(raw);
  if (!minus || !plus) return null;
  const a = minus[1]!.trim();
  const b = plus[1]!.trim();
  if (a === '/dev/null' && b && b !== '/dev/null') return `Add ${b}`;
  if (b === '/dev/null' && a && a !== '/dev/null') return `Remove ${a}`;
  if (!a || !b || a === '/dev/null' || b === '/dev/null' || a !== b) return null;
  const title = `Edit ${a}`;
  if (displayWidth(title) <= MAX_WIDTH) return sanitize(title);
  const base = a.split('/').pop() || a;
  const short = `Edit ${base}`;
  return displayWidth(short) <= MAX_WIDTH ? sanitize(short) : null;
}

export function generate(raw: string, rawMessages?: unknown): Result {
  const source = rawMessages === undefined ? raw : extractFirstUser(rawMessages);
  const rawClean = cleanForAnalysis(source);
  const cleaned = unwrap(source);
  const units = tokenize(cleaned);
  let envelope = classifyEnvelope(cleaned, units);
  const rawEnvelope = classifyEnvelope(rawClean, tokenize(rawClean));
  if (rawEnvelope === 'diff' || rawEnvelope === 'stack') envelope = rawEnvelope;
  const intent = detectIntent(cleaned, units, envelope);
  if (envelope !== 'diff' && envelope !== 'stack' && envelope !== 'jsonlike' && envelope !== 'chinese') {
    const negative = parseNegativeImperative(cleaned);
    if (negative) {
      return {
        title: negative.title,
        envelope,
        intent: negative.verb,
        trace: [`envelope:${envelope}`, `intent:${negative.verb}`, 'negative-imperative', ...negative.notes.slice(0, 6)],
        score: 0,
      };
    }
  }
  // Hardware-trace keyboard noise is neither a greeting nor an inspectable
  // request: name it honestly before trivial/diff/frontier scoring.
  if (envelope !== 'diff' && envelope !== 'stack' && envelope !== 'jsonlike' && envelope !== 'shell' && envelope !== 'chinese') {
    const noise = analyzeKeyboardNoise(cleaned);
    if (noise.noise) {
      return { title: 'Keyboard slip', envelope: 'noise', intent: '', trace: ['keyboard-noise', `score:${noise.score}`, ...noise.reasons.slice(0, 4)], score: 0 };
    }
  }
  // Canonicalize short imperatives where the frontier's stop-word deletion or
  // verb table loses essential structure: negation scope, shorthand aliases,
  // leading-verb typos, and quantifier agreement ("all file" -> "all files").
  if (envelope !== 'diff' && envelope !== 'stack' && envelope !== 'jsonlike' && envelope !== 'chinese') {
    const vocativeTitle = parseVocativeChangesTitle(cleaned);
    if (vocativeTitle) {
      return { title: vocativeTitle, envelope, intent: 'Check', trace: [`envelope:${envelope}`, 'vocative-changes'], score: 0 };
    }
    const discourse = parseDiscourseImperative(cleaned);
    if (discourse) {
      return {
        title: discourse.title,
        envelope,
        intent: discourse.verb,
        trace: [`envelope:${envelope}`, `intent:${discourse.verb}`, 'discourse-imperative', ...discourse.notes.slice(0, 5)],
        score: 0,
      };
    }
    const canonical = parseCanonicalImperative(cleaned);
    if (canonical) {
      const wordCount = cleaned.split(/\s+/).filter(Boolean).length;
      const trigger = wordCount <= 7 && (
        canonical.negative
        || canonical.notes.some((n) => n.startsWith('alias:') || n.startsWith('typo:') || n.startsWith('inverted-negation') || n.startsWith('gerund:') || n === 'quantifier')
      );
      if (trigger) {
        return {
          title: canonical.title,
          envelope,
          intent: canonical.verb,
          trace: [`envelope:${envelope}`, `intent:${canonical.verb}`, 'canonical-imperative', ...canonical.notes.slice(0, 6)],
          score: 0,
        };
      }
    }
  }
  const empty: Result = { title: 'New session', envelope: envelope === 'empty' ? 'empty' : envelope, intent, trace: ['fallback:new-session'], score: 0 };
  if (!cleaned || isTrivialTurn(cleaned)) return { ...empty, trace: ['trivial-turn'] };
  if (INJECTION.test(rawClean)) {
    return { title: 'Inspect input', envelope, intent: '', trace: ['injection-guard'], score: 0 };
  }
  const realPath = (u: Unit) => u.protect && (u.kind === 'diffpath' ||
    (u.kind === 'path' && (u.text.includes('/') ||
      /\.(?:ts|tsx|js|jsx|mjs|cjs|py|rs|go|java|md|json|yaml|yml|sh|css|html|sql|toml)$/i.test(u.text))));
  if (envelope === 'diff' && !units.some(realPath)) {
    return { title: 'Inspect input', envelope, intent: '', trace: ['diff-without-path'], score: 0 };
  }
  if (envelope === 'diff') {
    const diffTitle = samePathUnifiedDiffTitle(rawClean) ?? samePathUnifiedDiffTitle(cleaned);
    if (diffTitle) return { title: diffTitle, envelope, intent: intent || 'Edit', trace: ['diff-path'], score: 0 };
  }
  const cjk = cjkTitle(units, intent);
  if (cjk && (envelope === 'chinese' || /[\u3400-\u9fff]/.test(cleaned.slice(0, 8)))) {
    return { title: cjk, envelope, intent, trace: [`envelope:${envelope}`, 'cjk-copy-through', `width:${displayWidth(cjk)}`], score: 0 };
  }
  const scored: Candidate[] = [];
  for (const c of lattice(units, intent, envelope)) {
    const s = scoreCandidate(c, envelope, units);
    if (s) scored.push(s);
  }
  if (!scored.length) return { title: groundedFallback(units, intent), envelope, intent, trace: ['fallback:grounded'], score: 0 };
  scored.sort((a, b) =>
    b.score - a.score ||
    displayWidth(a.units.map((u) => u.text).join(' ')) - displayWidth(b.units.map((u) => u.text).join(' ')) ||
    a.units.length - b.units.length ||
    a.units.map((u) => u.text).join(' ').localeCompare(b.units.map((u) => u.text).join(' ')));
  const best = scored[0]!;
  const title = renderTitle(best.units, intent);
  if (!title || title.length < 2) return { title: groundedFallback(units, intent), envelope, intent, trace: ['fallback:render'], score: best.score };
  return {
    title, envelope, intent,
    trace: [`envelope:${envelope}`, `intent:${intent || 'none'}`, ...best.trace.slice(0, 8), `score:${best.score}`],
    score: best.score,
  };
}

function extractFirstUser(messages: unknown): string {
  if (!Array.isArray(messages)) return '';
  for (const m of messages as Array<{ role?: unknown; content?: unknown }>) {
    if (String(m?.role ?? '').toLowerCase() !== 'user') continue;
    const c = m?.content;
    if (typeof c === 'string') return c;
    if (Array.isArray(c)) return c.map((p) => typeof p === 'string' ? p : typeof (p as { text?: unknown })?.text === 'string' ? (p as { text: string }).text : '').join('\n');
    if (c && typeof c === 'object') return String((c as { text?: unknown }).text ?? '');
  }
  return '';
}

export function buildConversationTitle(messages: readonly { role?: unknown; content?: unknown }[]): string {
  return generate('', messages).title;
}

