// Terminal presentation helpers shared by the CLI and HTTP server.

import type { TerminalStream } from './voice.js';

/**
 * Erase the two characters a terminal line discipline echoes when Ctrl+C is
 * pressed ("^C"), before the process exits. Only interactive terminals receive
 * the backspace/space sequence; pipes and tests stay byte-clean.
 */
export function eraseEchoedInterrupt(stream: NodeJS.WriteStream | undefined = process.stdout): void {
  if (!stream || !stream.isTTY) return;
  try {
    stream.write('\b\b  \b\b');
  } catch {
    // The terminal may already be gone; nothing else to clean up.
  }
}

export function isInteractive(stream: TerminalStream | undefined = process.stdout): boolean {
  return Boolean(stream && stream.isTTY);
}
