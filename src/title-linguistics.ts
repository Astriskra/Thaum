// Deterministic linguistic support for session titles.
//
// Methods are grounded in classic deterministic NLP / IR techniques:
// - bounded Damerau-Levenshtein spelling correction for imperative typos and
//   shorthand aliases (OSA distance, integer costs, deterministic tie-break);
// - keyboard-layout adjacency and character-structure noise detection for
//   keyboard mashing (inspired by hardware-trace models of keyboard noise);
// - explicit negation-cue detection and scope handling (NegEx / UCM style rule
//   scoping) so negative imperatives keep their polarity and word order;
// - light inflection and quantifier agreement for object nouns.
//
// No model, no randomness, no network, no I/O. All functions are pure.

import { WIDE, ZERO } from './title-width.js';

const VERBS: Record<string, string> = {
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
  edit: 'Edit', copy: 'Copy', revert: 'Revert', restore: 'Restore', reset: 'Reset',
  refresh: 'Refresh', build: 'Build', lint: 'Lint', format: 'Format', install: 'Install',
  touch: 'Edit', change: 'Update',
};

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

function displayWidth(s: string): number {
  let w = 0;
  for (const ch of s) {
    const cp = ch.codePointAt(0)!;
    if (inTable(ZERO, cp)) continue;
    w += inTable(WIDE, cp) ? 2 : 1;
  }
  return w;
}

function sanitize(raw: unknown): string {
  let s = typeof raw === 'string' ? raw : '';
  s = s.replace(/\x1b\[[0-9;]*[A-Za-z]/g, ' ').replace(/\x1b\][^\x07]*\x07/g, ' ');
  s = s.replace(/[\u202A-\u202E\u2066-\u2069][^\s]*/gu, ' ');
  s = s.replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F-\u009F\u200B-\u200F\u202A-\u202E\u2060-\u2069\uFEFF]/gu, ' ');
  s = s.normalize('NFC').replace(/\r\n?/g, '\n');
  s = s.replace(/[^\S\n]+/g, ' ').replace(/\n+/g, '\n').trim();
  s = s.replace(/[<>]/g, ' ').replace(/`/g, '');
  return s.replace(/\s+/g, ' ').trim();
}

const ASCII_LETTERS_RE = /^[A-Za-z]+$/;

/** Common English words that happen to contain keyboard-row letter runs. */
const COMMON_WORDS = new Set([
  'a', 'able', 'about', 'above', 'accept', 'access', 'account', 'across', 'action', 'active',
  'actual', 'add', 'added', 'adding', 'after', 'again', 'against', 'age', 'agent', 'all',
  'allow', 'already', 'also', 'always', 'among', 'amount', 'an', 'and', 'another', 'answer',
  'any', 'app', 'appear', 'apply', 'area', 'arg', 'args', 'argument', 'arguments', 'array',
  'as', 'ask', 'at', 'auto', 'avoid', 'back', 'bad', 'base', 'basic', 'be', 'because', 'become',
  'been', 'before', 'begin', 'behavior', 'behaviour', 'below', 'best', 'better', 'between',
  'big', 'bit', 'body', 'book', 'both', 'branch', 'break', 'bring', 'build', 'built', 'bug',
  'bugs', 'but', 'by', 'cache', 'call', 'called', 'can', 'cannot', 'case', 'cause', 'change',
  'changed', 'changes', 'check', 'child', 'choice', 'class', 'clean', 'clear', 'click', 'client',
  'close', 'code', 'come', 'command', 'comment', 'commit', 'common', 'company', 'compile',
  'component', 'config', 'configuration', 'confirm', 'connect', 'connection', 'console',
  'constant', 'contain', 'content', 'context', 'continue', 'control', 'copy', 'correct', 'could',
  'count', 'country', 'course', 'create', 'created', 'current', 'custom', 'cut', 'data',
  'database', 'date', 'day', 'debug', 'default', 'define', 'delete', 'deleted', 'deleting',
  'depend', 'dependency', 'deploy', 'deployment', 'describe', 'design', 'detail', 'details',
  'develop', 'development', 'device', 'did', 'different', 'directory', 'disable', 'display',
  'do', 'doc', 'docs', 'document', 'does', 'domain', 'done', 'down', 'download', 'drop', 'dry',
  'during', 'each', 'early', 'edit', 'edited', 'editing', 'effect', 'either', 'element', 'else',
  'empty', 'enable', 'end', 'endpoint', 'enter', 'entry', 'env', 'environment', 'error',
  'errors', 'even', 'event', 'ever', 'every', 'example', 'except', 'exist', 'exit', 'expect',
  'explicit', 'export', 'external', 'extra', 'fail', 'failed', 'failing', 'failure', 'false',
  'fast', 'feature', 'few', 'field', 'file', 'files', 'fill', 'filter', 'find', 'fine', 'finish',
  'first', 'fix', 'fixed', 'fixing', 'flag', 'flags', 'flow', 'folder', 'folders', 'follow',
  'for', 'force', 'form', 'format', 'found', 'from', 'front', 'full', 'function', 'functions',
  'further', 'future', 'general', 'generate', 'get', 'give', 'given', 'global', 'go', 'going',
  'good', 'great', 'group', 'grow', 'guard', 'handle', 'handler', 'has', 'have', 'header',
  'help', 'here', 'high', 'history', 'hold', 'home', 'hook', 'host', 'how', 'however', 'html',
  'http', 'id', 'idea', 'identifier', 'if', 'ignore', 'image', 'import', 'imports', 'in',
  'include', 'index', 'info', 'init', 'initial', 'input', 'inside', 'install', 'instance',
  'instead', 'interface', 'internal', 'into', 'invalid', 'is', 'issue', 'issues', 'it', 'item',
  'items', 'its', 'job', 'join', 'json', 'just', 'keep', 'key', 'keys', 'kind', 'know', 'known',
  'label', 'language', 'large', 'last', 'late', 'later', 'layout', 'lead', 'learn', 'leave',
  'left', 'length', 'less', 'let', 'level', 'library', 'life', 'light', 'like', 'limit', 'line',
  'lines', 'link', 'list', 'listen', 'little', 'live', 'load', 'local', 'lock', 'log', 'logic',
  'logs', 'long', 'look', 'loop', 'low', 'lower', 'mail', 'main', 'make', 'manage', 'manager',
  'many', 'map', 'match', 'max', 'maybe', 'mean', 'memory', 'menu', 'message', 'method',
  'middle', 'min', 'miss', 'missing', 'mode', 'model', 'modify', 'module', 'modules', 'more',
  'most', 'move', 'much', 'must', 'my', 'name', 'need', 'never', 'new', 'next', 'no', 'node',
  'none', 'normal', 'not', 'note', 'notes', 'nothing', 'now', 'null', 'number', 'object', 'of',
  'off', 'old', 'on', 'once', 'one', 'only', 'open', 'operation', 'or', 'order', 'other', 'our',
  'out', 'output', 'over', 'own', 'package', 'page', 'pair', 'param', 'params', 'parent',
  'parse', 'parser', 'part', 'patch', 'path', 'paths', 'pattern', 'payload', 'per', 'perform',
  'permission', 'pick', 'place', 'plan', 'platform', 'please', 'plugin', 'point', 'policy',
  'pool', 'port', 'position', 'possible', 'post', 'power', 'pre', 'press', 'prevent', 'previous',
  'print', 'private', 'problem', 'process', 'produce', 'product', 'profile', 'program',
  'project', 'property', 'protect', 'protocol', 'provide', 'public', 'pull', 'push', 'put',
  'query', 'question', 'queue', 'quick', 'quiet', 'quit', 'range', 'rate', 'read', 'ready',
  'real', 'reason', 'receive', 'record', 'redirect', 'refactor', 'reference', 'refresh',
  'region', 'register', 'regular', 'reject', 'related', 'release', 'reload', 'remain', 'remote',
  'remove', 'rename', 'render', 'repeat', 'replace', 'report', 'repo', 'repository', 'request',
  'require', 'reset', 'resolve', 'resource', 'response', 'restart', 'restore', 'result',
  'return', 'reuse', 'review', 'right', 'role', 'root', 'round', 'route', 'router', 'row',
  'rows', 'rule', 'rules', 'run', 'running', 'safe', 'same', 'sample', 'save', 'say', 'scale',
  'scan', 'schema', 'scope', 'score', 'script', 'search', 'second', 'secret', 'section',
  'security', 'see', 'select', 'send', 'server', 'service', 'session', 'set', 'setting',
  'settings', 'several', 'shape', 'share', 'shell', 'short', 'should', 'show', 'side', 'sign',
  'signal', 'simple', 'since', 'single', 'size', 'skip', 'slow', 'small', 'snapshot', 'so',
  'socket', 'some', 'sort', 'source', 'space', 'span', 'spec', 'split', 'stack', 'stage',
  'stale', 'start', 'state', 'statement', 'static', 'status', 'step', 'stop', 'storage',
  'store', 'strategy', 'stream', 'string', 'strip', 'style', 'styles', 'submit', 'substring',
  'success', 'such', 'summary', 'support', 'sure', 'switch', 'symbol', 'symbols', 'sync',
  'system', 'table', 'tag', 'tags', 'take', 'target', 'task', 'tasks', 'team', 'temp',
  'template', 'temporary', 'term', 'terminal', 'test', 'tested', 'testing', 'tests', 'text',
  'than', 'that', 'the', 'their', 'them', 'then', 'there', 'these', 'they', 'thing', 'things',
  'think', 'this', 'those', 'though', 'through', 'throw', 'time', 'timeout', 'title', 'to',
  'token', 'tokens', 'too', 'tool', 'tools', 'top', 'total', 'trace', 'track', 'trailing',
  'transform', 'transition', 'tree', 'trigger', 'trim', 'true', 'try', 'type', 'types',
  'typescript', 'ui', 'under', 'undo', 'unit', 'unknown', 'unless', 'unlock', 'until', 'up',
  'update', 'upgrade', 'upload', 'usage', 'use', 'used', 'user', 'users', 'using', 'valid',
  'validate', 'value', 'values', 'var', 'variable', 'variables', 'version', 'view', 'wait',
  'want', 'warn', 'warning', 'warnings', 'watch', 'way', 'we', 'web', 'week', 'well', 'were',
  'what', 'when', 'where', 'whether', 'which', 'while', 'who', 'whole', 'why', 'will', 'window',
  'with', 'without', 'word', 'words', 'work', 'worker', 'world', 'would', 'wrap', 'write',
  'wrong', 'yaml', 'yes', 'yet', 'you', 'your', 'zero',
]);

/** QWERTY rows (top to bottom) and reverse for deterministic adjacency. */
const ROWS = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm'];
const KEY_POS = new Map<string, { row: number; col: number }>();
for (let r = 0; r < ROWS.length; r += 1) {
  for (let c = 0; c < ROWS[r]!.length; c += 1) KEY_POS.set(ROWS[r]![c]!, { row: r, col: c });
}

/** True when two letters are physically adjacent on a QWERTY layout. */
export function keysAdjacent(a: string, b: string): boolean {
  if (a === b) return true;
  const pa = KEY_POS.get(a);
  const pb = KEY_POS.get(b);
  if (!pa || !pb) return false;
  if (pa.row === pb.row) return Math.abs(pa.col - pb.col) === 1;
  if (Math.abs(pa.row - pb.row) !== 1) return false;
  // Rows are staggered: a key above/below touches col, col-1, col+1.
  return Math.abs(pa.col - pb.col) <= 1;
}

/** Longest consecutive run of letters that are not vowels (y counts as vowel-ish). */
function maxConsonantRun(word: string): number {
  let best = 0;
  let run = 0;
  for (const ch of word.toLowerCase()) {
    if (/[aeiouy]/.test(ch)) run = 0;
    else if (/[a-z]/.test(ch)) { run += 1; if (run > best) best = run; }
    else run = 0;
  }
  return best;
}

export interface NoiseResult {
  noise: boolean;
  kind: 'mash' | 'random' | 'clean';
  score: number; // 0..100 integer
  reasons: string[];
  words: string[];
}

/**
 * Deterministic keyboard/gibberish detector. It flags whole short messages made
 * of keyboard walks or structurally impossible letter tokens, while protecting
 * dictionary words, identifiers, paths, URLs and code-shaped input.
 */
export function analyzeKeyboardNoise(input: string): NoiseResult {
  const s = input.trim().replace(/[.!?。！？]+$/u, '').trim();
  if (!s || s.length > 80) return { noise: false, kind: 'clean', score: 0, reasons: [], words: [] };
  if (/[\d/@\\{}[\]()=<>`"#$%^&*+~|;:]/.test(s)) {
    // URLs, paths, code, flags and mixed payloads are not keyboard mashing.
    return { noise: false, kind: 'clean', score: 0, reasons: [], words: [] };
  }
  const words = s.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length || words.length > 5) return { noise: false, kind: 'clean', score: 0, reasons: [], words };
  // A single real word / common greeting is never noise.
  const content = words.filter((w) => !/^(?:a|an|the|ok|okay|yes|no|hi|hello|hey|yo|thanks|thank|you|sure|please)$/.test(w));
  if (!content.length) return { noise: false, kind: 'clean', score: 0, reasons: [], words };
  if (content.every((w) => COMMON_WORDS.has(w) || VERBS[w])) {
    return { noise: false, kind: 'clean', score: 0, reasons: ['dictionary'], words };
  }
  const flags: string[] = [];
  let suspicious = 0;
  let considered = 0;
  let unknown = 0;
  for (const w of content) {
    if (!ASCII_LETTERS_RE.test(w) || COMMON_WORDS.has(w) || VERBS[w]) continue;
    if (w.length < 2) continue;
    considered += 1;
    unknown += 1;
    const lw = w.toLowerCase();
    // Repetition: four+ same letter is a held key, not language.
    if (/([a-z])\1{3,}/.test(lw)) { flags.push(`repeat:${w}`); suspicious += 90; continue; }
    let adjacent = 0;
    let pairs = 0;
    for (let i = 1; i < lw.length; i += 1) {
      if (!/[a-z]/.test(lw[i - 1]!) || !/[a-z]/.test(lw[i]!)) continue;
      pairs += 1;
      if (keysAdjacent(lw[i - 1]!, lw[i]!)) adjacent += 1;
    }
    const adjRatio = pairs ? adjacent / pairs : 0;
    const vowels = (lw.match(/[aeiouy]/g) || []).length;
    const vowelRatio = vowels / lw.length;
    const consonantRun = maxConsonantRun(lw);
    const distinct = new Set(lw).size;
    const entropyRatio = distinct / lw.length;
    let tokenScore = 0;
    if (pairs >= 2 && adjRatio >= 0.6) { tokenScore += 55; flags.push(`keyboard-walk:${w}(${Math.round(adjRatio * 100)}%)`); }
    if (lw.length >= 5 && vowelRatio <= 0.16) { tokenScore += 25; flags.push(`few-vowels:${w}`); }
    if (lw.length >= 5 && consonantRun >= 5) { tokenScore += 20; flags.push(`consonant-run:${w}`); }
    if (lw.length >= 6 && distinct <= 2) { tokenScore += 30; flags.push(`low-diversity:${w}`); }
    if (lw.length >= 5 && entropyRatio < 0.45) { tokenScore += 10; flags.push(`low-entropy:${w}`); }
    if (tokenScore >= 40) suspicious += 1;
  }
  if (!considered) return { noise: false, kind: 'clean', score: 0, reasons: ['protected'], words };
  const allUnknown = unknown === considered;
  const score = Math.min(100, Math.round((suspicious / considered) * 100));
  if (suspicious > 0 && (suspicious >= Math.ceil(considered * 0.5) || (allUnknown && suspicious === 1))) {
    return {
      noise: true,
      kind: flags.some((f) => f.startsWith('keyboard-walk')) ? 'mash' : 'random',
      score, reasons: flags, words,
    };
  }
  return { noise: false, kind: 'clean', score, reasons: flags, words };
}

/** Whole-message keyboard mash predicate (used by title generation). */
export function isTitleNoise(input: string): boolean {
  return analyzeKeyboardNoise(input).noise;
}

/** Optimal-string-alignment (Damerau-Levenshtein) distance with bounded rows. */
export function editDistance(a: string, b: string, max = Infinity): number {
  const s = [...a];
  const t = [...b];
  const n = s.length;
  const m = t.length;
  if (Math.abs(n - m) > max) return max + 1;
  if (!n) return m;
  if (!m) return n;
  let prev2: number[] = [];
  let prev: number[] = Array.from({ length: m + 1 }, (_, j) => j);
  for (let i = 1; i <= n; i += 1) {
    const row: number[] = [i];
    let rowMin = i;
    for (let j = 1; j <= m; j += 1) {
      const cost = s[i - 1] === t[j - 1] ? 0 : 1;
      let val = Math.min(prev[j]! + 1, row[j - 1]! + 1, prev[j - 1]! + cost);
      if (i > 1 && j > 1 && s[i - 1] === t[j - 2] && s[i - 2] === t[j - 1]) {
        val = Math.min(val, (prev2[j - 2] ?? max + 1) + 1);
      }
      row.push(val);
      if (val < rowMin) rowMin = val;
    }
    if (rowMin > max) return max + 1;
    prev2 = prev;
    prev = row;
  }
  return prev[m]!;
}

/** Shorthand imperative aliases (developer / shell slang). */
export const VERB_ALIASES: Record<string, string> = {
  del: 'Delete', rm: 'Remove', rmv: 'Remove', erase: 'Delete', destroy: 'Delete', purge: 'Delete',
  upd: 'Update', upd8: 'Update', chg: 'Update', mod: 'Update', change: 'Update',
  impl: 'Add', new: 'Add', mk: 'Add', make: 'Add', gen: 'Add',
  refac: 'Refactor', ren: 'Refactor', rn: 'Refactor',
  doc: 'Document', docs: 'Document', comment: 'Document',
  exec: 'Run', cmd: 'Run', invoke: 'Run',
  chk: 'Check', chk4: 'Check', verify: 'Check', inspect: 'Check',
  dbg: 'Debug', trace: 'Debug',
  expl: 'Explain', desc: 'Explain',
  ls: 'List', dir: 'List', cat: 'Show', print: 'Show', view: 'Show', display: 'Show',
  find: 'Find', search: 'Search', grep: 'Search',
  cp: 'Copy', copy: 'Copy', mv: 'Move', move: 'Move',
};

/** Irregular and regular count nouns that can be inflected in short titles. */
const COUNT_NOUNS = new Set([
  'file', 'folder', 'directory', 'dir', 'line', 'test', 'bug', 'error', 'issue', 'warning',
  'function', 'method', 'class', 'type', 'interface', 'variable', 'constant', 'module', 'package',
  'dependency', 'import', 'export', 'log', 'commit', 'branch', 'repo', 'repository', 'project',
  'config', 'endpoint', 'route', 'page', 'component', 'style', 'server', 'client', 'database',
  'table', 'user', 'setting', 'flag', 'option', 'change', 'edit', 'patch', 'hunk', 'message',
  'token', 'connection', 'request', 'response', 'document', 'doc', 'field', 'record', 'row',
  'entry', 'item', 'key', 'value', 'path', 'link', 'symbol', 'reference', 'call', 'site',
  'annotation', 'comment', 'string', 'number', 'array', 'object', 'property', 'parameter',
  'argument', 'event', 'handler', 'hook', 'rule', 'policy', 'step', 'task', 'plan', 'case',
  'sample', 'result', 'output', 'input', 'image', 'asset', 'resource', 'cache', 'queue',
]);

const IRREGULAR_PLURAL: Record<string, string> = {
  index: 'indices', status: 'statuses', class: 'classes', branch: 'branches', patch: 'patches',
  dependency: 'dependencies', directory: 'directories', query: 'queries', policy: 'policies',
  property: 'properties', entry: 'entries', category: 'categories', strategy: 'strategies',
  library: 'libraries', binary: 'binaries', body: 'bodies', copy: 'copies', bug: 'bugs',
};
const IRREGULAR_SINGULAR: Record<string, string> = {};
for (const [s, p] of Object.entries(IRREGULAR_PLURAL)) IRREGULAR_SINGULAR[p] = s;

export function pluralizeEnglish(word: string): string {
  const low = word.toLowerCase();
  if (IRREGULAR_PLURAL[low]) return preserveCase(word, IRREGULAR_PLURAL[low]!);
  if (!COUNT_NOUNS.has(low) && !/^[A-Za-z]+$/.test(low)) return word;
  const singular = singularizeEnglish(low).toLowerCase();
  if (singular !== low && (COUNT_NOUNS.has(singular) || Object.prototype.hasOwnProperty.call(IRREGULAR_SINGULAR, low))) {
    return word;
  }
  if (/(?:s|x|z|ch|sh)$/.test(low)) return `${word}es`;
  if (/[^aeiou]y$/.test(low)) return `${word.slice(0, -1)}ies`;
  return `${word}s`;
}

export function singularizeEnglish(word: string): string {
  const low = word.toLowerCase();
  if (IRREGULAR_SINGULAR[low]) return preserveCase(word, IRREGULAR_SINGULAR[low]!);
  if (low.endsWith('s') && COUNT_NOUNS.has(low.slice(0, -1))) return preserveCase(word, low.slice(0, -1));
  if (/[^aeiou]ies$/.test(low)) return `${word.slice(0, -3)}y`;
  if (/(?:ses|xes|zes|ches|shes)$/.test(low)) return word.slice(0, -2);
  if (/[^s]s$/.test(low)) return word.slice(0, -1);
  return word;
}

function preserveCase(original: string, replacement: string): string {
  if (!original) return replacement;
  if (original === original.toUpperCase() && original.length > 1) return replacement.toUpperCase();
  if (/^[A-Z]/.test(original)) return replacement[0]!.toUpperCase() + replacement.slice(1);
  return replacement;
}

/** True when a lower-case token is a known count noun or simple inflection. */
export function isCountNoun(word: string): boolean {
  const low = word.toLowerCase();
  return COUNT_NOUNS.has(low) || COUNT_NOUNS.has(singularizeEnglish(low).toLowerCase())
    || Object.prototype.hasOwnProperty.call(IRREGULAR_PLURAL, low)
    || Object.prototype.hasOwnProperty.call(IRREGULAR_SINGULAR, low);
}

const CANONICAL_VERB_WORDS = [...new Set([...Object.keys(VERBS), ...Object.keys(VERB_ALIASES)])];

/**
 * Canonicalize a leading imperative word: exact verb table, shorthand alias,
 * then bounded OSA spelling correction for pure-letter typos.
 */
const PROTECTED_COMMANDS = new Set([
  'pytest', 'npm', 'pnpm', 'yarn', 'bun', 'deno', 'git', 'cargo', 'docker', 'make', 'node',
  'python', 'python3', 'tsc', 'eslint', 'prettier', 'jest', 'vitest', 'mocha', 'webpack',
  'vite', 'rustc', 'kubectl', 'helm', 'terraform', 'ssh', 'curl', 'wget', 'grep', 'rg', 'sed',
  'awk', 'bash', 'sh', 'zsh', 'clang', 'gcc', 'go', 'java', 'mvn', 'gradle', 'dotnet',
]);

export function canonicalizeVerb(word: string): { verb: string; corrected: boolean; note: string } | null {
  const raw = word.trim();
  if (!ASCII_LETTERS_RE.test(raw)) return null;
  const low = raw.toLowerCase();
  if (PROTECTED_COMMANDS.has(low)) return null;
  if (VERBS[low]) return { verb: VERBS[low]!, corrected: low !== raw.toLowerCase(), note: 'exact-verb' };
  if (VERB_ALIASES[low]) return { verb: VERB_ALIASES[low]!, corrected: true, note: `alias:${low}` };
  if (low.length < 3 || COMMON_WORDS.has(low)) return null;
  const max = low.length <= 4 ? 1 : low.length <= 8 ? 2 : 2;
  let best: { verb: string; dist: number; key: string } | null = null;
  let tie = false;
  for (const key of CANONICAL_VERB_WORDS) {
    const d = editDistance(low, key, max);
    if (d > max) continue;
    const verb = VERBS[key] ?? VERB_ALIASES[key]!;
    if (!best || d < best.dist || (d === best.dist && verb < best.verb)) {
      best = { verb, dist: d, key };
      tie = false;
    } else if (d === best.dist && verb === best.verb && key !== best.key) {
      tie = true;
    }
  }
  if (!best || tie) return null;
  // Require >50% similarity for short typos; avoid rewriting real words.
  if (best.dist === 0) return { verb: best.verb, corrected: false, note: 'exact-verb' };
  return { verb: best.verb, corrected: true, note: `typo:${low}->${best.verb}` };
}

/** Inflect object nouns to agree with an explicit plural quantifier. */
export function agreeQuantifier(tokens: readonly string[]): string[] {
  const out = [...tokens];
  for (let i = 0; i < out.length - 1; i += 1) {
    const cur = out[i]!.toLowerCase();
    const next = out[i + 1]!;
    if (!ASCII_LETTERS_RE.test(next) || !isCountNoun(next)) continue;
    if (cur === 'all' || cur === 'both' || cur === 'these' || cur === 'those' || cur === 'many'
      || cur === 'several' || cur === 'multiple' || cur === 'few' || cur === 'various'
      || /^(?:[2-9]|\d{2,})$/.test(cur)) {
      out[i + 1] = pluralizeEnglish(next);
    } else if (cur === 'a' || cur === 'an' || cur === 'one' || cur === 'each' || cur === 'every' || cur === 'single') {
      out[i + 1] = singularizeEnglish(next);
    }
  }
  return out;
}

const NEGATION_PREFIX_RE = /^(?:(?:please|kindly)\s+)?(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)?(?:do\s+not|don['’]?t|dont|never|must\s+not|mustn['’]?t|should\s+not|shouldn['’]?t|can\s?not|can['’]?t|cannot|avoid|refrain\s+from|stop|no\s+need\s+to|without)\s+(.+)$/i;
const POLITE_PREFIX_RE = /^(?:(?:please|kindly)\s+)?(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)?(?:(?:help\s+me|i\s+(?:want|need|would\s+like|plan|intend)\s+to|i\s+will|i'll|let\s+us|let's|we\s+should|we\s+need\s+to|go\s+ahead\s+and|just)\s+)?/i;
const GERUND_VERB: Record<string, string> = {
  deleting: 'Delete', removing: 'Remove', fixing: 'Fix', adding: 'Add', creating: 'Add',
  updating: 'Update', refactoring: 'Refactor', renaming: 'Refactor', testing: 'Test',
  checking: 'Check', running: 'Run', editing: 'Edit', moving: 'Move', copying: 'Copy',
  documenting: 'Document', explaining: 'Explain', reviewing: 'Review', changing: 'Update',
  modifying: 'Update', reverting: 'Revert', restoring: 'Restore', resetting: 'Reset',
  refreshing: 'Refresh', building: 'Build', linting: 'Lint', formatting: 'Format',
  installing: 'Install', touching: 'Edit', erasing: 'Delete', dropping: 'Remove',
};

function wordTokens(s: string): string[] {
  return s.trim().split(/\s+/).filter(Boolean);
}

function trimVirtualWidth(words: string[], maxWidth = 48, maxWords = 7): string[] {
  let out = [...words];
  while (out.length > maxWords && out.length > 2) out.pop();
  while (out.length > 1 && displayWidth(out.join(' ')) > maxWidth) out.pop();
  return out;
}

export interface CanonicalImperative {
  title: string;
  negative: boolean;
  verb: string;
  object: string[];
  notes: string[];
}

/**
 * Parse a short English imperative into a canonical title. Handles negation,
 * polite/filler prefixes, aliases/typos, quantifier agreement and object
 * retention. Returns null when the input is not a simple imperative, so the
 * caller can keep the richer frontier pipeline for complex text/diffs/paths.
 */
export function parseCanonicalImperative(raw: string): CanonicalImperative | null {
  const cleaned = sanitize(raw).trim().replace(/[.!?。！？]+$/u, '').trim();
  if (!cleaned || cleaned.length > 120) return null;
  if (/[`<>|{}[\]\\=@#$%^&*+~;:"“”]/u.test(cleaned)) return null;
  if (/[\u3400-\u9fff]/u.test(cleaned)) return null;
  const words = wordTokens(cleaned);
  if (!words.length || words.length > 12) return null;
  if (!/^[A-Za-z][A-Za-z'’-]*$/.test(words[0]!)) return null;
  if (words.some((w) => !/^(?:[A-Za-z][A-Za-z'’-]*|[A-Za-z0-9_./:-]+|\d+)$/.test(w))) return null;

  const notes: string[] = [];
  let negative = false;
  let rest = cleaned;
  const neg = NEGATION_PREFIX_RE.exec(rest);
  if (neg && neg[1]) {
    negative = true;
    rest = neg[1].trim();
    notes.push('negation-cue');
  } else {
    const polite = POLITE_PREFIX_RE.exec(rest);
    if (polite && polite[0]) rest = rest.slice(polite[0].length).trim();
  }
  // Inverted negation ("delete not files") is repaired to the canonical order.
  const inverted = /^([A-Za-z][A-Za-z'’-]*)\s+not\s+(.+)$/i.exec(rest);
  if (inverted && inverted[1] && inverted[2]) {
    negative = true;
    rest = `${inverted[1]} ${inverted[2]}`;
    notes.push('inverted-negation');
  }
  let restWords = wordTokens(rest);
  if (!restWords.length) return null;
  // Strip polite/auxiliary filler from the front of the remaining phrase.
  while (restWords.length && /^(?:please|kindly|just|really|can|could|would|will|you|me|my|the\s+user)$/i.test(restWords[0]!)) {
    restWords.shift();
  }
  if (!restWords.length) return null;
  let verb = restWords[0]!;
  const lowerVerb = verb.toLowerCase();
  if (GERUND_VERB[lowerVerb] && negative) {
    verb = GERUND_VERB[lowerVerb]!;
    restWords = restWords.slice(1);
    notes.push(`gerund:${lowerVerb}`);
  } else {
    const canon = canonicalizeVerb(verb);
    if (!canon) return null;
    verb = canon.verb;
    restWords = restWords.slice(1);
    if (canon.corrected) notes.push(canon.note);
  }
  const QUANTIFIERS = new Set(['all', 'both', 'these', 'those', 'many', 'several', 'multiple', 'few', 'various', 'a', 'an', 'one', 'each', 'every', 'single']);
  let hadQuantifier = false;
  for (let i = 0; i < restWords.length - 1; i += 1) {
    const cur = restWords[i]!.toLowerCase();
    const next = restWords[i + 1]!;
    if (!ASCII_LETTERS_RE.test(next) || !isCountNoun(next)) continue;
    if (QUANTIFIERS.has(cur) || /^(?:[2-9]|\d{2,})$/.test(cur)) { hadQuantifier = true; break; }
  }
  restWords = agreeQuantifier(restWords);
  if (hadQuantifier) notes.push('quantifier');
  // Drop filler words that never add title meaning, unless they carry negation.
  const KEEP = new Set(['all', 'both', 'not', 'never', 'only', 'old', 'new', 'legacy', 'deprecated',
    'unused', 'duplicate', 'broken', 'failing', 'invalid', 'missing', 'stale', 'temporary', 'temp',
    'local', 'remote', 'empty', 'hidden', 'readonly', 'read-only', 'safe', 'unsafe', 'force']);
  const filtered = restWords.filter((w) => {
    const low = w.toLowerCase();
    if (/^\d+$/.test(w)) return true;
    if (KEEP.has(low)) return true;
    if (isCountNoun(low)) return true;
    if (/^[A-Z0-9]/.test(w)) return true;
    if (COMMON_WORDS.has(low) && !/^(?:a|an|the|me|my|some|any|please|kindly|just|really|very|to|of|for|in|on|at|with|from|by|and|or|but)$/i.test(low)) return true;
    return false;
  });
  if (!filtered.length && restWords.length) {
    // Keep at least one object token when one exists.
    filtered.push(restWords[restWords.length - 1]!);
  }
  const obj = filtered;
  const baseWords = negative
    ? ['Do', 'not', verb[0]!.toLowerCase() + verb.slice(1), ...obj]
    : [verb, ...obj];
  const title = sanitize(trimVirtualWidth(baseWords).join(' '));
  if (!title || title.split(/\s+/).length < 2) return null;
  return { title, negative, verb, object: obj, notes };
}

const NEGATION_RAW_RE = /^(?:(?:please|kindly)\s+)?(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)?(?:(?:i\s+(?:do\s+not|don['’]?t)\s+(?:want|need)\s+to)|(?:do\s+not|don['’]?t|dont|never|must\s+not|mustn['’]?t|should\s+not|shouldn['’]?t|can\s?not|can['’]?t|cannot|avoid|refrain\s+from|stop|no\s+need\s+to|without))\s+(.+)$/i;

const NEG_OBJECT_FILLER = new Set([
  'a', 'an', 'the', 'me', 'my', 'please', 'kindly', 'just', 'really', 'very',
  'also', 'still', 'now', 'again', 'want', 'need', 'like',
]);
const NEG_PREPOSITION = new Set(['in', 'on', 'at', 'from', 'to', 'for', 'with', 'by', 'into', 'onto']);

function stripTokenPunctuation(token: string): string {
  return token.replace(/^["'“”‘’]+|["'“”‘’]+$/g, '').replace(/[,;:!?]+$/u, '');
}

/**
 * Parse a negative imperative even when the object contains paths, flags,
 * commits or other technical spans. Negative polarity is a hard constraint:
 * the output is always "Do not <verb> <object>" and never reorders "not".
 */
export function parseNegativeImperative(raw: string): CanonicalImperative | null {
  const cleaned = sanitize(raw).trim().replace(/[.!?。！？]+$/u, '').trim();
  if (!cleaned || cleaned.length > 160) return null;
  if (/[\u3400-\u9fff]/u.test(cleaned)) return null;
  if (/^(?:diff --git|@@ |--- |\+\+\+ |\*\*\* )/m.test(raw)) return null;
  const notes: string[] = [];
  let rest = cleaned;
  const cue = NEGATION_RAW_RE.exec(cleaned);
  if (cue && cue[1]) {
    rest = cue[1].trim();
    notes.push('negation-cue');
  } else {
    const inverted = /^([A-Za-z][A-Za-z'’-]*)\s+not\s+(.+)$/i.exec(cleaned);
    if (!inverted || !inverted[2]) return null;
    rest = `${inverted[1]} ${inverted[2]}`;
    notes.push('inverted-negation');
  }
  let tokens = rest.split(/\s+/).filter(Boolean).map(stripTokenPunctuation).filter(Boolean);
  while (tokens.length && /^(?:please|kindly|just)$/i.test(tokens[0]!)) tokens.shift();
  if (tokens.length < 2) return null;
  let verb = tokens.shift()!;
  if (!ASCII_LETTERS_RE.test(verb)) return null;
  const lower = verb.toLowerCase();
  if (GERUND_VERB[lower]) {
    verb = GERUND_VERB[lower]!;
    notes.push(`gerund:${lower}`);
  } else {
    const canon = canonicalizeVerb(verb);
    if (canon) {
      verb = canon.verb;
      if (canon.corrected) notes.push(canon.note);
    } else {
      verb = lower[0]!.toUpperCase() + lower.slice(1);
    }
  }
  let objects = agreeQuantifier(tokens.map(stripTokenPunctuation).filter(Boolean));
  objects = objects.filter((tok, idx, arr) => {
    const low = tok.toLowerCase();
    if (/^\d+$/.test(tok)) return true;
    if (NEG_OBJECT_FILLER.has(low)) return false;
    if (NEG_PREPOSITION.has(low)) {
      const next = arr[idx + 1];
      return Boolean(next && /[\/.@:#\\]/.test(next));
    }
    if (low === 'and' || low === 'or') return idx > 0 && idx < arr.length - 1;
    return true;
  });
  if (!objects.length) return null;
  const base = ['Do', 'not', verb[0]!.toLowerCase() + verb.slice(1), ...objects];
  const out = trimVirtualWidth(base, 48, 7);
  if (out.length < 3) out.push(objects[0]!);
  const title = sanitize(out.join(' '));
  if (!title || title.split(/\s+/).length < 2) return null;
  return { title, negative: true, verb, object: objects, notes };
}

/**
 * Extract the actionable clause from a readiness/discourse statement:
 * "Now we can edit files" -> "Edit files"; "Let's delete all files" ->
 * "Delete all files". Returns null when no simple imperative follows.
 */
export function parseDiscourseImperative(raw: string): CanonicalImperative | null {
  const cleaned = sanitize(raw).trim().replace(/[.!?。！？]+$/u, '').trim();
  if (!cleaned || cleaned.length > 160 || /[\u3400-\u9fff]/u.test(cleaned)) return null;
  const lead = /^(?:now\s+)?(?:(?:we|you)\s+(?:can|could|should|will|are\s+(?:ready|able)\s+to|need\s+to|have\s+to)|let(?:'s|\s+us)|it(?:'s|\s+is)\s+time\s+to|time\s+to)\s+(.+)$/i.exec(cleaned);
  if (!lead || !lead[1]) return null;
  const inner = parseCanonicalImperative(lead[1]);
  if (!inner) return null;
  return { ...inner, notes: ['discourse-lead-in', ...inner.notes] };
}

/**
 * Drop a leading file vocative when the actual request is a working-tree
 * status check: "text.txt please check files changed?" -> "Check changed files".
 */
export function parseVocativeChangesTitle(raw: string): string | null {
  const cleaned = sanitize(raw).trim().replace(/[.!?。！？]+$/u, '').trim();
  if (!cleaned || cleaned.length > 160) return null;
  const lead = /^([`"']?)((?:[\w.@+-]+\/)*[\w.@+-]+\.[A-Za-z][\w+-]{0,7})\1\s*[,:;—-]?\s*(?:please\s+|kindly\s+)?(.+)$/i.exec(cleaned);
  if (!lead || !lead[3]) return null;
  const tail = lead[3].trim();
  if (/^(?:check|see|show|list|inspect|report|find|look\s+at)\s+(?:the\s+)?(?:files?\s+(?:that\s+)?(?:changed?|modified)|changed?\s+files?|which\s+files?\s+(?:changed?|modified)|what\s+files?\s+changed?)$/i.test(tail)
    || /^(?:what|which)\s+files?\s+(?:changed?|modified)$/i.test(tail)) {
    return 'Check changed files';
  }
  return null;
}
