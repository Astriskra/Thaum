// Exact two-part MDL for ambiguous readings.
//
// Code length comparison never needs logarithms: -log2 is monotone, so comparing
// probabilities as exact rationals compares codelengths. Logs appear only as
// integer-bit brackets when reported. KT sequential probability is re-exported
// from sequential.ts so MDL and Beta-Binomial Bayes share one exact definition.

import { rat, compareRationals, type Rational } from './posterior.js';
import {
  ktProbability, codelengthBits, entropyBitsEnclosed,
} from './sequential.js';

export { ktProbability, codelengthBits, entropyBitsEnclosed };

export interface ReadingInput {
  id: string;
  /** Added/replacement lines emitted by this reading. */
  addedLines: readonly string[];
  /** Model description length in bits; default 0. */
  modelBits?: bigint;
}

export interface ReadingScore {
  id: string;
  /** Exact unnormalised likelihood: P(read | file) ∝ 2^{-L(model)} · ∏ P(line | file). */
  p: Rational;
  /** Integer bits bracket for the score. */
  bits: { lo: bigint; hi: bigint };
}

export interface ReadingChoice {
  chosen: string;
  scores: ReadingScore[];
}

export function lineFrequencies(lines: readonly string[]): Map<string, bigint> {
  const counts = new Map<string, bigint>();
  for (const line of lines) counts.set(line, (counts.get(line) ?? 0n) + 1n);
  return counts;
}

/**
 * Choose the reading whose two-part code is shortest. The copy model over the
 * file's own lines, with Laplace smoothing, encodes the real prior that a paste
 * is usually an older version or a duplicate of existing lines.
 */
export function chooseReading(
  readings: readonly ReadingInput[],
  fileLines: readonly string[],
): ReadingChoice {
  if (!readings.length) throw new Error('chooseReading requires at least one reading');
  const counts = lineFrequencies(fileLines);
  const total = BigInt(fileLines.length);
  const scores: ReadingScore[] = [];
  for (const reading of readings) {
    const modelBits = reading.modelBits && reading.modelBits > 0n
      ? reading.modelBits > 1024n ? 1024n : reading.modelBits
      : 0n;
    let p = rat(1n, 1n << modelBits);
    for (const line of reading.addedLines) {
      const n = counts.get(line) ?? 0n;
      // Exact Laplace multiplier: (n+1)/(N+1); N=0 still allows unseen lines.
      p = rat(p.num * (n + 1n), p.den * (total + 1n));
    }
    const bits = p.num <= 0n || p.num > p.den ? { lo: 0n, hi: 1n } : codelengthBits(p);
    scores.push({ id: reading.id, p, bits });
  }
  // Highest exact p wins; ties resolve lexicographically by id (deterministic).
  const ordered = [...scores].sort((a, b) => compareRationals(b.p, a.p) || a.id.localeCompare(b.id));
  return { chosen: ordered[0]!.id, scores };
}
