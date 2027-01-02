/**
 * Count-aware English noun phrase. Returns `${count} ${singular|plural}` so
 * messages never print "1 operation(s)" or "2 operation(s)".
 */
export function plural(count: number, singular: string, pluralForm?: string): string {
  const n = Number.isFinite(Number(count)) ? Number(count) : 0;
  const form = n === 1 ? singular : (pluralForm ?? `${singular}s`);
  return `${n} ${form}`;
}

/** Word-form helper when the numeric count is rendered separately. */
export function pluralWord(count: number, singular: string, pluralForm?: string): string {
  return Number(count) === 1 ? singular : (pluralForm ?? `${singular}s`);
}
