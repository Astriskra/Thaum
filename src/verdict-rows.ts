// One reader for tool-verdict rows so measurement (posterior) and training
// labels (ranker) never disagree about which ledger rows are verdicts.

export interface VerdictFields {
  outcome: unknown;
  kind?: string;
  reason?: string;
}

export function isVerdictRecord(row: unknown): row is Record<string, unknown> {
  if (!row || typeof row !== 'object' || Array.isArray(row)) return false;
  const r = row as Record<string, unknown>;
  return r.event === 'tool_verdict' || r.type === 'tool_verdict'
    || r.metric === 'tool_verdict' || r.name === 'tool_verdict';
}

export function pickVerdictField(row: Record<string, unknown>, key: string): unknown {
  if (row[key] !== undefined) return row[key];
  for (const holder of [row.value, row.tags, row.fields]) {
    if (holder && typeof holder === 'object') {
      const value = (holder as Record<string, unknown>)[key];
      if (value !== undefined) return value;
    }
  }
  return undefined;
}

export function verdictOutcomeOf(row: Record<string, unknown>): unknown {
  const direct = pickVerdictField(row, 'outcome');
  if (direct !== undefined) return direct;
  return pickVerdictField(row, 'verdict');
}

export function normalizeVerdictFields(row: Record<string, unknown>): VerdictFields {
  const kind = pickVerdictField(row, 'kind');
  const reason = pickVerdictField(row, 'reason');
  return {
    outcome: verdictOutcomeOf(row),
    ...(typeof kind === 'string' && kind ? { kind } : {}),
    ...(typeof reason === 'string' && reason ? { reason } : {}),
  };
}

/** Direct harness verdict outcome (`ok`/`failed`) or null for any other row. */
export function harnessVerdictOutcome(row: unknown): 'ok' | 'failed' | null {
  if (!isVerdictRecord(row)) return null;
  const outcome = verdictOutcomeOf(row);
  return outcome === 'ok' || outcome === 'failed' ? outcome : null;
}
