// Exact rational Gini impurity and greedy context splitting.
//
// Growing an anchor by uniform padding is a linear scan of a small decision
// problem. Each adjacent context line is a binary predicate over the surviving
// placements; choosing the predicate that most reduces Gini impurity is the
// CART split under a collision-probability loss. Everything here is rational:
// no logs, no entropy approximation, no floating point.

import { rat, addR, subR, mulR, divR, cmpR, type Rational } from './posterior.js';

export interface SplitCandidate {
  id: string;
  weight: Rational;
  /** Context lines visible to the splitting predicate, indexed by pad. */
  window: readonly string[];
}

export interface SplitResult {
  /** Window offset of the chosen predicate, or null if no split exists. */
  line: number | null;
  /** The chosen context line text, or null. */
  text: string | null;
  /** Exact Gini gain of the split. */
  gain: Rational;
  kept: number;
  keptIds: string[];
  droppedIds: string[];
}

export const ZERO = rat(0n, 1n);
export const ONE = rat(1n, 1n);

function sumWeights(cands: readonly SplitCandidate[]): Rational {
  let w = ZERO;
  for (const c of cands) w = addR(w, c.weight.num < 0n ? ZERO : c.weight);
  return w;
}

/** Gini impurity 1 - Σ(w_i/W)^2; W=0 gives 0 (nothing to separate). */
export function giniImpurity(cands: readonly SplitCandidate[]): Rational {
  const total = sumWeights(cands);
  if (total.num <= 0n) return ZERO;
  let sumSq = ZERO;
  for (const c of cands) {
    const w = c.weight.num < 0n ? ZERO : c.weight;
    sumSq = addR(sumSq, mulR(w, w));
  }
  return subR(ONE, divR(sumSq, mulR(total, total)));
}

function highestWeightId(cands: readonly SplitCandidate[]): string | null {
  let best: SplitCandidate | null = null;
  for (const c of cands) {
    if (!best || cmpR(c.weight, best.weight) > 0 || (cmpR(c.weight, best.weight) === 0 && c.id.localeCompare(best.id) < 0)) {
      best = c;
    }
  }
  return best?.id ?? null;
}

/**
 * Best predicate at `pad` among the distinct context lines seen at that pad.
 * A split must be non-trivial and must never discard the current winner unless
 * the caller explicitly asks to (we keep the winner by construction).
 */
export function bestSplit(
  cands: readonly SplitCandidate[],
  pad: number,
  opts: { winnerId?: string } = {},
): SplitResult {
  const parent = giniImpurity(cands);
  const winner = opts.winnerId ?? highestWeightId(cands);
  let best: SplitResult = {
    line: null, text: null, gain: ZERO, kept: 0, keptIds: [], droppedIds: [],
  };
  const total = sumWeights(cands);
  if (total.num <= 0n) return best;
  let totalSq = ZERO;
  const groups = new Map<string, { weight: Rational; sumSq: Rational; ids: string[] }>();
  for (const c of cands) {
    const w = c.weight.num < 0n ? ZERO : c.weight;
    totalSq = addR(totalSq, mulR(w, w));
    const text = c.window[pad];
    if (typeof text !== 'string') continue;
    let group = groups.get(text);
    if (!group) { group = { weight: ZERO, sumSq: ZERO, ids: [] }; groups.set(text, group); }
    group.weight = addR(group.weight, w);
    group.sumSq = addR(group.sumSq, mulR(w, w));
    group.ids.push(c.id);
  }
  const texts = [...groups.keys()].sort();
  for (const text of texts) {
    const group = groups.get(text)!;
    if (!group.ids.length || group.ids.length === cands.length) continue;
    if (winner && !group.ids.includes(winner)) continue;
    const kw = group.weight;
    const dw = subR(total, kw);
    if (dw.num <= 0n) continue;
    const keepImp = kw.num <= 0n ? ZERO : subR(ONE, divR(group.sumSq, mulR(kw, kw)));
    const dropSq = subR(totalSq, group.sumSq);
    const dropImp = dw.num <= 0n ? ZERO : subR(ONE, divR(dropSq, mulR(dw, dw)));
    const child = addR(
      mulR(divR(kw, total), keepImp),
      mulR(divR(dw, total), dropImp),
    );
    const gain = subR(parent, child);
    if (cmpR(gain, best.gain) > 0 || (cmpR(gain, best.gain) === 0 && best.text !== null && text < best.text)) {
      best = {
        line: pad,
        text,
        gain,
        kept: group.ids.length,
        keptIds: [...group.ids].sort(),
        droppedIds: [],
      };
    }
  }
  if (best.text !== null) {
    best.droppedIds = cands.filter((c) => c.window[pad] !== best.text).map((c) => c.id).sort();
  }
  return best;
}

/** Choose the better of left/right adjacent predicates around a winner. */
export function chooseGrowthSide(
  cands: readonly SplitCandidate[],
  winnerId: string,
  leftPad: number,
  rightPad: number,
): { side: 'left' | 'right' | null; gain: Rational; split: SplitResult | null } {
  const left = bestSplit(cands, leftPad, { winnerId });
  const right = bestSplit(cands, rightPad, { winnerId });
  const okLeft = left.line !== null && left.gain.num > 0n;
  const okRight = right.line !== null && right.gain.num > 0n;
  if (!okLeft && !okRight) return { side: null, gain: ZERO, split: null };
  if (okLeft && (!okRight || cmpR(left.gain, right.gain) >= 0)) {
    return { side: 'left', gain: left.gain, split: left };
  }
  return { side: 'right', gain: right.gain, split: right };
}
