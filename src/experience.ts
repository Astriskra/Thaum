// Joined experience records.
//
// A user request can span several HTTP/tool-result turns. The last user message
// plus its index is stable across those turns, so hashing (session, index, text)
// gives every row in that user turn one join key without storing the text in the
// metrics ledger. `foldExperience` folds a ledger into per-turn records.

import { createHash } from 'node:crypto';
import { readMetrics } from './metrics.js';
import type { Opts } from './types.js';

export interface ExperienceRecord {
  turn: string;
  session?: string;
  responses: Array<Record<string, string>>;
  anchors: Array<Record<string, string>>;
  verdicts: Array<Record<string, string>>;
  feedback: Array<Record<string, string>>;
  outcomes: Array<Record<string, string>>;
  /** Row hashes (or seq markers) that support this record. */
  evidence: string[];
  firstSeq: number;
  lastSeq: number;
}

/** Deterministic turn id, stable across planning, verdict and feedback turns. */
export function turnIdFor(sessionId: unknown, userText: unknown, lastUserIdx: number): string {
  const digest = createHash('sha256')
    .update(`${String(sessionId || 'default')}\u0000${Number(lastUserIdx)}\u0000${String(userText ?? '')}`)
    .digest('hex')
    .slice(0, 24);
  return `t_${digest}`;
}

/** Sanitize an explicit turn id or return null when it is unusable. */
export function cleanTurnId(value: unknown): string | null {
  const text = String(value ?? '').trim();
  if (!text) return null;
  if (/^[A-Za-z0-9_:.+-]{1,40}$/.test(text)) return text.toLowerCase();
  return `t_${createHash('sha256').update(text).digest('hex').slice(0, 24)}`;
}

/** Fold ledger rows into experience records keyed by `tags.turn`. */
export function foldExperience(rows: readonly Record<string, any>[]): ExperienceRecord[] {
  const byTurn = new Map<string, ExperienceRecord>();
  const ordered = [...rows].sort((a, b) => Number(a.seq || 0) - Number(b.seq || 0));
  for (const row of ordered) {
    const tags = row?.tags && typeof row.tags === 'object' ? row.tags as Record<string, string> : null;
    const turn = tags?.turn;
    if (!turn || !row?.name) continue;
    let rec = byTurn.get(turn);
    if (!rec) {
      rec = {
        turn,
        ...(tags.session ? { session: tags.session } : {}),
        responses: [],
        anchors: [],
        verdicts: [],
        feedback: [],
        outcomes: [],
        evidence: [],
        firstSeq: Number(row.seq || 0),
        lastSeq: Number(row.seq || 0),
      };
      byTurn.set(turn, rec);
    }
    if (!rec.session && tags.session) rec.session = tags.session;
    rec.firstSeq = Math.min(rec.firstSeq, Number(row.seq || 0));
    rec.lastSeq = Math.max(rec.lastSeq, Number(row.seq || 0));
    const id = typeof row.hash === 'string' && row.hash ? row.hash : `seq:${String(row.seq ?? '')}`;
    rec.evidence.push(id);
    switch (row.name) {
      case 'response': rec.responses.push(tags); break;
      case 'anchor': rec.anchors.push(tags); break;
      case 'tool_verdict': rec.verdicts.push(tags); break;
      case 'feedback': rec.feedback.push(tags); break;
      case 'outcome': rec.outcomes.push(tags); break;
      default: break;
    }
  }
  return [...byTurn.values()];
}

/** Read the persisted ledger and fold it into experience records. */
export function readExperience(root: string, opts: Opts = {}): ExperienceRecord[] {
  return foldExperience(readMetrics(root, opts));
}

/** Distinct turn ids with a given outcome state, newest first. */
export function turnsWithOutcome(records: readonly ExperienceRecord[], state: string): string[] {
  return records
    .filter((r) => r.outcomes.some((o) => o.state === state))
    .sort((a, b) => b.lastSeq - a.lastSeq)
    .map((r) => r.turn);
}
