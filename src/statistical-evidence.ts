// Real statistical support for learning proposals.
//
// Unlike the old count gate, every observation here is an actual ledger row:
// 1 for a row the proposal claims to fix/explain and 0 for a control row (or,
// for strategy outcome checks, 1=success / 0=failure). The e-value is an exact
// Ville-valid e-process under the declared null p0 with a fixed alternative p1;
// it is not a function of the row count. Wilson is computed from the same real
// successes/trials. No continuous normal approximation is used for the gate.

import {
  rat, addR, divR, cmpR, formatRational,
  type Rational,
} from './posterior.js';
import { eProcess, eSufficient } from './sequential.js';
import { wilsonInterval } from './stats.js';

const ONE = rat(1n, 1n);
const ZERO = rat(0n, 1n);

export interface RealStatisticalOptions {
  p0?: Rational;
  p1?: Rational;
  alpha?: Rational;
  minObservations?: number;
}

export interface RealStatisticalResult {
  ok: boolean;
  trials: number;
  successes: number;
  failures: number;
  p0: Rational;
  p1: Rational;
  alpha: Rational;
  eValue: Rational;
  threshold: Rational;
  sufficient: boolean;
  wilson: { low: number; high: number; center: Rational };
  wilsonOk: boolean;
  detail: string;
}

function validProb(p: Rational): boolean {
  return p.num > 0n && p.num < p.den;
}

/** Exact e-process + real Wilson interval over actual per-row binary outcomes. */
export function realEValueWilson(
  label: string,
  observations: readonly (0 | 1 | boolean)[],
  opts: RealStatisticalOptions = {},
): RealStatisticalResult {
  const clean: Array<0 | 1> = [];
  let invalid = false;
  for (const raw of observations || []) {
    if (raw === true || raw === 1) clean.push(1);
    else if (raw === false || raw === 0) clean.push(0);
    else invalid = true;
  }
  const trials = clean.length;
  const successes = clean.reduce<number>((n, x) => n + x, 0);
  const failures = trials - successes;
  const alpha = opts.alpha ?? rat(1n, 2n);
  const p0 = opts.p0 ?? rat(1n, 2n);
  const p1 = opts.p1 ?? (cmpR(p0, rat(3n, 4n)) < 0
    ? rat(3n, 4n)
    : divR(addR(ONE, p0), rat(2n, 1n)));
  const minObservations = Math.max(1, Math.floor(Number(opts.minObservations) || 1));
  const invalidReason = invalid
    ? 'observations contain non-binary values'
    : !validProb(p0) ? `p0 must be strictly between 0 and 1 (got ${p0.num}/${p0.den})`
      : !validProb(p1) ? `p1 must be strictly between 0 and 1 (got ${p1.num}/${p1.den})`
        : cmpR(p1, p0) <= 0 ? 'p1 must exceed p0'
          : alpha.num <= 0n || alpha.num > alpha.den ? 'alpha must be in (0,1]'
            : null;
  if (trials === 0 || !clean.length) {
    const zero = rat(1n, 1n);
    return {
      ok: false, trials, successes, failures, p0, p1, alpha,
      eValue: zero, threshold: alpha.num > 0n ? divR(ONE, alpha) : zero,
      sufficient: false,
      wilson: { low: 0, high: 1, center: rat(1n, 2n) },
      wilsonOk: false,
      detail: `${label}: no real per-row observations (trials=0); fails closed`,
    };
  }
  const wilson = wilsonInterval(successes, trials);
  if (invalidReason) {
    return {
      ok: false, trials, successes, failures, p0, p1, alpha,
      eValue: ZERO, threshold: divR(ONE, alpha), sufficient: false, wilson, wilsonOk: false,
      detail: `${label}: ${invalidReason}; fails closed`,
    };
  }
  const seq = eProcess(clean, { p0, p1 });
  const eValue = seq.bet.wealth;
  const threshold = divR(ONE, alpha);
  const sufficient = eSufficient(seq.bet, alpha);
  const wilsonOk = trials >= minObservations && wilson.high > 0;
  const ok = trials >= minObservations && sufficient && wilsonOk;
  const detail = `${label}: ${successes}/${trials} observed row outcome${trials === 1 ? '' : 's'} (${failures} control/failure);`
    + ` exact e-value ${eValue.num}/${eValue.den} ${sufficient ? '>=' : '<'} ${threshold.num}/${threshold.den}`
    + ` (p0=${p0.num}/${p0.den}, p1=${p1.num}/${p1.den}, alpha=${alpha.num}/${alpha.den});`
    + ` Wilson 95% [${wilson.low.toFixed(4)}, ${wilson.high.toFixed(4)}] center=${formatRational(wilson.center, 4)}`;
  return {
    ok, trials, successes, failures, p0, p1, alpha, eValue, threshold, sufficient, wilson, wilsonOk,
    detail: ok ? detail : `${detail}; ${trials < minObservations ? `needs at least ${minObservations} observation${minObservations === 1 ? '' : 's'}` : 'e-value not sufficient'}`,
  };
}
