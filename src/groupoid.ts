// Free-groupoid canonical normal form for plans.
//
// Each operation is a generator and its inverse is a formal inverse. Adjacent
// op · op^-1 (or op^-1 · op) cancels; the reduced word is the canonical
// semantic plan, independent of inserted undo/redo pairs. The digest covers
// the reduced word, and the certificate records the cancellation count so a
// verifier can replay the reduction deterministically.

import { createHash } from 'node:crypto';
import { invertOps } from './calculus.js';
import type { Op } from './types.js';

const sha256 = (text: string): string => createHash('sha256').update(text).digest('hex');

function canonicalJson(value: unknown): string {
  if (value === null || value === undefined) return 'null';
  if (typeof value !== 'object') return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`;
  const obj = value as Record<string, unknown>;
  return `{${Object.keys(obj).filter((k) => obj[k] !== undefined).sort()
    .map((k) => `${JSON.stringify(k)}:${canonicalJson(obj[k])}`).join(',')}}`;
}

export interface GroupoidCertificate {
  kind: 'free-groupoid';
  normalFormDigest: string;
  originalDigest: string;
  cancelled: number;
  covered: true;
}

export interface GroupoidWord {
  label: string;
  inverse: string;
  op: Op;
}

export interface GroupoidNormalForm {
  ops: Op[];
  digest: string;
  originalDigest: string;
  cancelled: number;
  certificate: GroupoidCertificate;
}

function labelOf(op: Op): string {
  return canonicalJson(op);
}

function inverseLabelOf(op: Op): string | null {
  try {
    const inv = invertOps([op]);
    if (!Array.isArray(inv) || inv.length !== 1) return null;
    return labelOf(inv[0]!);
  } catch {
    return null;
  }
}

export function groupoidWord(ops: readonly Op[]): GroupoidWord[] {
  return ops.map((op) => {
    const label = labelOf(op);
    const inverse = inverseLabelOf(op) ?? `inv:${label}`;
    return { label, inverse, op };
  });
}

export function reduceGroupoidPlan(ops: readonly Op[]): GroupoidNormalForm {
  const word = groupoidWord(ops);
  const stack: GroupoidWord[] = [];
  let cancelled = 0;
  for (const item of word) {
    const top = stack[stack.length - 1];
    if (top && top.inverse === item.label && top.label === item.inverse) {
      stack.pop();
      cancelled += 1;
      continue;
    }
    stack.push(item);
  }
  const normal = stack.map((w) => w.op);
  const digest = sha256(canonicalJson(normal));
  const originalDigest = sha256(canonicalJson(ops));
  return {
    ops: normal,
    digest,
    originalDigest,
    cancelled,
    certificate: {
      kind: 'free-groupoid',
      normalFormDigest: digest,
      originalDigest,
      cancelled,
      covered: true,
    },
  };
}

export function groupoidDigest(ops: readonly Op[]): string {
  return reduceGroupoidPlan(ops).digest;
}
