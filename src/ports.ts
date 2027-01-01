// Port selection for the serve command.
//
// A requested port that is already taken should not crash the service — the
// point of a local harness is to work, not to make a human babysit a bind. So
// a collision drops to the next candidate:
//
//   1. 44088   — the default. A private range (4096–49999), no well-known
//                 service owns it, and it is far enough from the ports a user
//                 is likely to want that "occupying it" is not the complaint.
//   2. 8787    — the historical default, kept as the fallback candidate so an
//                 existing setup that already points at it keeps working.
//   3. random  — a fresh port from 20000..29999, below Linux's default ephemeral
//                 range (32768..60999), re-rolled on a second EADDRINUSE. The
//                 band avoids source-port collisions far better than 40000..49999.
//
// An explicit `--port` / `SYMBOLIC_PORT` / `X-Symbolic-Port` wins: it is a
// promise, not a preference, so a collision there is an error, not a move.
// Only EADDRINUSE means "try the next candidate"; EACCES/EADDRNOTAVAIL surface
// a concrete refusal instead of silently moving on.
//
// Note: a probe closes its listener before the caller binds, so it narrows the
// race but does not eliminate TOCTOU; the caller still handles bind errors.

import net from 'node:net';

/** The order of candidates when no port was explicitly requested. */
export const PREFERRED_PORTS: ReadonlyArray<number> = [44088, 8787];

/** Deterministic fallback draw range: below the Linux ephemeral band. */
export const RANDOM_PORT_RANGE: Readonly<{ min: number; max: number }> = { min: 20000, max: 29999 };

export interface PortProbeResult {
  free: boolean;
  code?: string;
  message?: string;
}

/** Probe one port and preserve the socket error code/message rather than collapsing it. */
export function probePort(port: number, host: string): Promise<PortProbeResult> {
  return new Promise((resolveProbe) => {
    const probe = net
      .createServer()
      .on('error', (err: NodeJS.ErrnoException) => {
        const code = err.code || 'UNKNOWN';
        const message = code === 'EADDRINUSE'
          ? `port ${port} is already in use under ${host}`
          : code === 'EACCES' || code === 'EPERM'
            ? `permission denied binding port ${port} under ${host}`
            : code === 'EADDRNOTAVAIL'
              ? `host ${host} is not available for port ${port}`
              : err.message || code;
        resolveProbe({ free: false, code, message });
      })
      .listen({ port, host, exclusive: true }, () => {
        probe.close(() => resolveProbe({ free: true }));
      });
  });
}

export const isFree = async (port: number, host: string): Promise<boolean> => (await probePort(port, host)).free;

// Deterministic fallback cursor: trying sequential ports from a pid-derived
// offset avoids escalating a busy default into nondeterministic RNG.
let fallbackCursor = 0;
const randomPort = (): number => {
  const span = RANDOM_PORT_RANGE.max - RANDOM_PORT_RANGE.min + 1;
  const seed = ((process.pid >>> 0) * 2654435761) >>> 0;
  const port = RANDOM_PORT_RANGE.min + ((seed + fallbackCursor) % span);
  fallbackCursor = (fallbackCursor + 1) % span;
  return port;
};

export interface PickPortResult {
  port: number | null;
  /** Error code when probing failed or no candidate was free. */
  code?: string;
  message?: string;
  tried: number[];
}

/**
 * Bind the first candidate that is free, trying at most `attempts` random
 * draws. Only EADDRINUSE advances to the next candidate; a permission/address
 * error stops immediately with its reason.
 */
export async function pickFreePortDetailed(
  candidates: ReadonlyArray<number | null>,
  host: string,
  attempts = 3,
): Promise<PickPortResult> {
  const tried: number[] = [];
  const tryOne = async (port: number): Promise<PickPortResult | null> => {
    tried.push(port);
    const probe = await probePort(port, host);
    if (probe.free) return { port, tried };
    if (probe.code && probe.code !== 'EADDRINUSE') {
      return { port: null, code: probe.code, message: probe.message, tried };
    }
    return null;
  };
  for (const port of candidates) {
    if (port != null) {
      const result = await tryOne(port);
      if (result) return result;
      continue;
    }
    for (let i = 0; i < attempts; i += 1) {
      const drawn = randomPort();
      const result = await tryOne(drawn);
      if (result) return result;
    }
  }
  return { port: null, code: 'EADDRINUSE', message: `no candidate port is free under ${host}`, tried };
}

/** Backwards-compatible wrapper: returns only the chosen port or null. */
export async function pickFreePort(
  candidates: ReadonlyArray<number | null>,
  host: string,
  attempts = 3,
): Promise<number | null> {
  return (await pickFreePortDetailed(candidates, host, attempts)).port;
}

/**
 * The candidate list for a serve command. An explicit port is a single-entry
 * list — a collision is a hard failure, which is what the caller promised.
 * An unset port walks 44088, 8787, then a random private draw.
 */
export function portCandidates(requested: number | undefined | null, configured: number | undefined | null): Array<number | null> {
  if (requested) return [requested];
  if (configured) return [configured, ...PREFERRED_PORTS.filter((p) => p !== configured), null];
  return [...PREFERRED_PORTS, null];
}
