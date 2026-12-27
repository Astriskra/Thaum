// Shared voice for every surface a person reads: harness replies, thinking
// blocks, CLI output, server logs and error text.
//
// The tone is consistent everywhere: plain language first, the concrete detail
// second, and one clear next step. Technical identifiers, paths and status
// tokens are never hidden because people need them to act; only raw stack
// traces and machine-ish noise are trimmed. Colour is additive and appears only
// on an interactive terminal (or when FORCE_COLOR asks), so pipes, tests and
// logs stay clean text.

export type LogTone = 'info' | 'ok' | 'note' | 'warn' | 'error';

export interface TerminalStream {
  isTTY?: boolean;
}

const ANSI = {
  reset: '\x1b[0m',
  bold: '\x1b[1m',
  dim: '\x1b[2m',
  red: '\x1b[31m',
  green: '\x1b[32m',
  yellow: '\x1b[33m',
  blue: '\x1b[34m',
  cyan: '\x1b[36m',
  gray: '\x1b[90m',
};

/** True when this stream should receive ANSI colour. */
export function colorEnabled(stream: TerminalStream | undefined = process.stdout): boolean {
  if (process.env.NO_COLOR !== undefined && process.env.NO_COLOR !== '') return false;
  const force = process.env.FORCE_COLOR;
  if (force !== undefined && force !== '' && force !== '0' && force.toLowerCase() !== 'false') return true;
  if (String(process.env.TERM || '').toLowerCase() === 'dumb') return false;
  return Boolean(stream && stream.isTTY);
}

/** Paint text only when colour is enabled for the stream. */
export function paint(text: string, ansi: keyof typeof ANSI, stream?: TerminalStream): string {
  if (!colorEnabled(stream)) return text;
  return `${ANSI[ansi]}${text}${ANSI.reset}`;
}

const TONE_COLOR: Record<LogTone, keyof typeof ANSI> = {
  info: 'cyan',
  ok: 'green',
  note: 'yellow',
  warn: 'yellow',
  error: 'red',
};

/**
 * One terminal log line with the stable `[symbolic]` prefix. The prefix stays
 * byte-identical in pipes and tests; only interactive terminals get colour and
 * a short human tone word. JSON log output never goes through this helper.
 */
export function logText(
  tone: LogTone,
  message: string,
  stream: TerminalStream | undefined = tone === 'error' || tone === 'warn' ? process.stderr : process.stdout,
): string {
  const body = String(message ?? '').replace(/\s+/g, ' ').trim();
  if (tone === 'info' || tone === 'ok') {
    return `[symbolic] ${paint(body, TONE_COLOR[tone], stream)}`;
  }
  const label = tone === 'note' ? 'note' : tone === 'warn' ? 'heads-up' : 'oops';
  return `[symbolic] ${paint(`${label}:`, TONE_COLOR[tone], stream)} ${body}`;
}

/** Write one log line through the shared voice. */
export function writeLog(
  tone: LogTone,
  message: string,
  stream: NodeJS.WriteStream | undefined = tone === 'error' || tone === 'warn' ? process.stderr : process.stdout,
): void {
  if (!stream) return;
  stream.write(`${logText(tone, message, stream)}\n`);
}

/** A concise, human-status line for CLI output (no `[symbolic]` prefix). */
export function statusLine(
  tone: LogTone,
  message: string,
  stream: TerminalStream | undefined = process.stdout,
): string {
  const text = String(message ?? '');
  if (!colorEnabled(stream)) return text;
  return paint(text, TONE_COLOR[tone], stream);
}

/** Strip stack frames, collapse whitespace and bound a raw failure detail. */
export function cleanDetail(value: unknown, max = 260): string {
  const raw = value instanceof Error ? (value.message || value.name) : String(value ?? '');
  const lines = raw.replace(/\r\n?/g, '\n').split('\n');
  const kept: string[] = [];
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    if (/^\s*at\s+\S+/.test(line) || /^Caused by:\s*$/i.test(trimmed)) continue;
    if (/^Node\.js v\d+/i.test(trimmed)) continue;
    kept.push(trimmed);
    if (kept.join(' ').length >= max) break;
  }
  const text = kept.join(' ').replace(/\s+/g, ' ').trim() || 'no further detail was provided';
  return text.length > max ? `${text.slice(0, Math.max(0, max - 1))}…` : text;
}

/** Friendly phrasing for a raw failure detail, with one next step. */
export interface FriendlySnag {
  detail: string;
  hint: string;
}

export function friendlySnag(err: unknown, what?: string): FriendlySnag {
  const code = (err as NodeJS.ErrnoException | undefined)?.code;
  const detail = cleanDetail(err);
  const lower = detail.toLowerCase();
  const isJson = err instanceof SyntaxError || /json|unexpected token|unexpected end/i.test(lower);
  const context = what ? ` while ${what}` : '';
  if (code === 'ENOENT' || /\bENOENT\b|no such file|not found/.test(detail)) {
    return {
      detail: `I looked for something that wasn't there${context} (${detail})`,
      hint: 'Check the path or filename, then try again. If you meant to read from stdin, pass `-`.',
    };
  }
  if (code === 'EACCES' || code === 'EPERM' || /permission denied|access denied|EPERM|EACCES/.test(lower)) {
    return {
      detail: `That file or folder wouldn't let me touch it${context} (${detail})`,
      hint: 'Check the file permissions or whether it is open in another program, then try again.',
    };
  }
  if (code === 'EISDIR' || /is a directory|EISDIR/.test(lower)) {
    return {
      detail: `I expected a file, but that path is a folder${context} (${detail})`,
      hint: 'Point me at a file inside that folder instead.',
    };
  }
  if (code === 'EADDRINUSE' || /address already in use|already in use/.test(lower)) {
    return {
      detail: `That address or port is already busy${context} (${detail})`,
      hint: 'Close the program using it, or pick another port with `--port` / `SYMBOLIC_PORT`.',
    };
  }
  if (isJson) {
    return {
      detail: `That input wasn't valid JSON${context} (${detail})`,
      hint: 'Check the JSON syntax (quotes, commas and brackets), then try again.',
    };
  }
  return {
    detail: `Something unexpected got in the way${context}: ${detail}`,
    hint: 'Try the command again; if it repeats, check the log above or switch to a connectionist model with `/model`.',
  };
}

const hintRules: Array<{ re: RegExp; hint: string }> = [
  {
    re: /\bunknown command\b/i,
    hint: 'Run `thaum --help` to see the commands I know.',
  },
  {
    re: /--pick|more than one place|matches more than one/i,
    hint: 'Choose one with `--pick <path>`, or add a `File: <path>` header above the hunk.',
  },
  {
    re: /--expect-hash/i,
    hint: 'Use `--expect-hash path=<sha1>` or `--expect-hash path=absent`.',
  },
  {
    re: /needs a value|usage:|needs at least|needs a file|needs a diff file|needs a patch file|specify either|not both/i,
    hint: 'Run `thaum --help` for the exact syntax, then try again.',
  },
  {
    re: /outside the root/i,
    hint: 'Choose a path inside `--root`, or point `--root` at the project the file belongs to.',
  },
  {
    re: /no confirmed patch|nothing to undo|nothing to reverse/i,
    hint: 'Apply or plan a patch first (and set `historyFile` in thaum.json to keep history across runs), then try again.',
  },
  {
    re: /review found problems/i,
    hint: 'Fix the findings shown above, or re-run with `--force` if you are sure the patch is right.',
  },
  {
    re: /refusing to downgrade/i,
    hint: 'Pick a higher version (for example with `--minor` / `--patch`), or pass `--force` if a downgrade is intentional.',
  },
  {
    re: /not a valid semantic version|valid semantic version/i,
    hint: 'Use a semantic version like `1.4.0` or `2.0.0-rc.1`, or ask for a major/minor/patch bump.',
  },
  {
    re: /port|SYMBOLIC_PORT/i,
    hint: 'Close the program using that port, choose another with `--port <N>`, or set `SYMBOLIC_PORT`.',
  },
  {
    re: /secret not found/i,
    hint: 'Run `thaum secret list` to see the stored secret names.',
  },
  {
    re: /cannot read|no such file|not found|does not exist|ENOENT/i,
    hint: 'Check that the path exists and is readable, then try again.',
  },
  {
    re: /apply failed|conflict|stale|changed since/i,
    hint: 'Re-read the file and try again; if someone changed it in the meantime, run `thaum recover` or re-plan first.',
  },
];

/** A concrete next step for a CLI failure message. */
export function hintForMessage(message: unknown): string {
  const text = cleanDetail(message, 600);
  for (const rule of hintRules) {
    if (rule.re.test(text)) return rule.hint;
  }
  return 'Run `thaum --help` to check the command and options, then try again.';
}

function sentenceEnd(text: string): string {
  return /[.!?…]$/.test(text) ? text : `${text}.`;
}

/**
 * Render a user-facing CLI failure: a warm lead, the original concrete detail
 * intact (so paths and flags remain searchable), and a clear next step.
 */
export function friendlyCliFailure(
  message: unknown,
  opts: { code?: number; hint?: string } = {},
): string {
  const detail = String(message ?? '').trim() || 'no further detail was available';
  const firstWord = detail.toLowerCase();
  const isUsage = opts.code === 2
    || /^(?:usage:|--?\w+\s+needs|needs\s|specify\s|no command provided|unknown command)/i.test(firstWord);
  const isRefusal = /^(?:refus|blocked|not allowed|no confirmed|nothing to )/i.test(firstWord);
  const lead = isUsage
    ? 'I need one small thing to continue'
    : isRefusal
      ? 'I stopped before changing anything'
      : "I couldn't finish that";
  const body = sentenceEnd(detail);
  const hint = opts.hint || hintForMessage(detail);
  const lines = body.split('\n');
  const rendered = lines.length === 1
    ? `thaum: ${lead} — ${body}`
    : `thaum: ${lead} — ${lines[0]}\n${lines.slice(1).join('\n')}`;
  return `${rendered}\n  Try: ${hint}\n`;
}

/** Ensure a friendly reply starts cleanly and has no double punctuation. */
export function tidyReply(text: string): string {
  return String(text ?? '')
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .replace(/([.!?])\1+/g, '$1')
    .trim();
}
