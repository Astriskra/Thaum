// Verification policy registry: every threshold and weight that can change a
// decision lives here as data, and its digest is stamped into plans and
// decision certificates. Changing a number changes the digest, so a reviewer
// can see which policy produced a claim.

import { CANONICAL_VERSION, canonicalDigest } from './canonical.js';

export interface PolicyRegistry {
  version: 'v1';
  canonicalVersion: string;
  placement: {
    tierWeights: Record<string, string>;
    minBelief: string;
    maxConflict: string;
    alignmentAlpha: string;
    priorWeight: string;
    scopeWeight: string;
    baseWeight: string;
    driftWindow: number;
  };
  probe: {
    minScore: string;
    minMargin: string;
    tierBases: Record<string, string>;
  };
  decision: {
    minTrials: number;
    autoAbove: string;
    declineBelow: string;
  };
}

export const DEFAULT_POLICY_REGISTRY: Readonly<PolicyRegistry> = Object.freeze({
  version: 'v1',
  canonicalVersion: CANONICAL_VERSION,
  placement: {
    tierWeights: {
      exact: '4/5',
      loose: '3/4',
      collapsed: '2/3',
      unified: '3/5',
      fuzzy: '1/2',
      alignment: '3/5',
    },
    minBelief: '4/5',
    maxConflict: '1/4',
    alignmentAlpha: '3/5',
    priorWeight: '3/5',
    scopeWeight: '1/2',
    baseWeight: '1/2',
    driftWindow: 200,
  },
  probe: {
    minScore: '49/50',
    minMargin: '1/50',
    tierBases: {
      exact: '1/1',
      ws: '49/50',
      token: '19/20',
      fuzzy: '9/10',
      none: '0/1',
    },
  },
  decision: {
    minTrials: 8,
    autoAbove: '4/5',
    declineBelow: '1/5',
  },
});

export function policyDigest(policy: PolicyRegistry = DEFAULT_POLICY_REGISTRY): string {
  return canonicalDigest(policy);
}

/** Parse a rational string `n/d` or decimal into exact integer parts. */
export function policyRational(text: string): { num: bigint; den: bigint } {
  const raw = String(text).trim();
  if (/^-?\d+\/\d+$/.test(raw)) {
    const [n, d] = raw.split('/');
    return { num: BigInt(n!), den: BigInt(d!) };
  }
  if (/^-?\d+(?:\.\d+)?$/.test(raw)) {
    const neg = raw.startsWith('-');
    const body = neg ? raw.slice(1) : raw;
    const [whole, frac = ''] = body.split('.');
    const den = 10n ** BigInt(frac.length);
    const num = BigInt(whole || '0') * den + BigInt(frac || '0');
    return { num: neg ? -num : num, den };
  }
  throw new Error(`invalid policy rational: ${text}`);
}
