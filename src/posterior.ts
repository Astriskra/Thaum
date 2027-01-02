// Deterministic probabilistic knowledge over recorded verdicts.
//
// Thaum's symbolic layer answers "what do these bytes prove?". When the
// evidence stops short of a conclusion — a hunk that did not anchor, a repair
// that might or might not land — a proof cannot be manufactured and the
// covenant forbids guessing. What can be done instead is measurement: the
// harness verdicts the service already records (the `tool_verdict` rows in
// `.thaum/metrics.jsonl`) are counts, and counts support an exact posterior.
//
// Rules this module lives by:
// * every probability is a rational computed from recorded verdict counts —
//   never sampled, never a float (a float would break "same ledger, same
//   answer" across platforms), never invented;
// * a posterior only arbitrates where the symbolic layer said `unknown`;
//   `proven` and `contradicted` claims are never second-guessed by a number;
// * below a minimum evidence count the answer is `unknown`, not a number — a
//   probability printed from three trials is false precision;
// * thresholds are data: every decision names the policy it applied, so a
//   TUI or a reviewer can check the claim instead of trusting the engine;
// * a damaged ledger line is counted, never dropped silently.
//
// Buckets are fixed-vocabulary tags (call kind, failure reason) — the same
// boundary the metrics ledger already keeps: no paths, no file contents. This
// module inherits that privacy boundary rather than widening it.
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  isVerdictRecord, verdictOutcomeOf, normalizeVerdictFields,
} from './verdict-rows.js';
import { DEFAULT_POLICY_REGISTRY, policyDigest, policyRational } from './policy.js';

/* ------------------------------- rationals ------------------------------- */

export interface Rational { num: bigint; den: bigint } // den > 0, reduced

function gcd(a: bigint, b: bigint): bigint {
  a = a < 0n ? -a : a;
  b = b < 0n ? -b : b;
  while (b !== 0n) { const t = a % b; a = b; b = t; }
  return a;
}

/** Exact rational, reduced, denominator positive. Throws on a zero denominator. */
export function rat(num: bigint, den: bigint): Rational {
  if (den === 0n) throw new Error('rational with zero denominator');
  if (den < 0n) { num = -num; den = -den; }
  const g = gcd(num, den);
  return g > 1n ? { num: num / g, den: den / g } : { num, den };
}

export function compareRationals(a: Rational, b: Rational): number {
  const l = a.num * b.den;
  const r = b.num * a.den;
  return l < r ? -1 : l > r ? 1 : 0;
}

/** Exact rational arithmetic helpers (shared by deterministic math modules). */
export function addR(a: Rational, b: Rational): Rational {
  return rat(a.num * b.den + b.num * a.den, a.den * b.den);
}

export function subR(a: Rational, b: Rational): Rational {
  return rat(a.num * b.den - b.num * a.den, a.den * b.den);
}

export function mulR(a: Rational, b: Rational): Rational {
  return rat(a.num * b.num, a.den * b.den);
}

export function divR(a: Rational, b: Rational): Rational {
  if (b.num === 0n) throw new Error('division by zero rational');
  return rat(a.num * b.den, a.den * b.num);
}

export const cmpR = compareRationals;

/**
 * Best rational approximation to `value` with denominator <= maxDen, using
 * continued-fraction convergents and the last valid semiconvergent. Ties pick
 * the smaller denominator. Non-negative maxDen is required.
 */
export function bestRational(value: Rational, maxDen: bigint): Rational {
  const limit = maxDen < 0n ? -maxDen : maxDen;
  if (limit <= 0n) throw new Error('bestRational requires maxDen > 0');
  if (value.den <= 0n) throw new Error('bestRational requires a positive denominator');
  if (value.num === 0n) return rat(0n, 1n);
  const neg = value.num < 0n;
  const tn = neg ? -value.num : value.num;
  const td = value.den;
  let x = tn;
  let y = td;
  let p0 = 0n;
  let p1 = 1n;
  let q0 = 1n;
  let q1 = 0n;
  while (y !== 0n) {
    const a = x / y;
    const p2 = a * p1 + p0;
    const q2 = a * q1 + q0;
    if (q2 > limit) {
      if (q1 === 0n) return rat(neg ? -p0 : p0, q0 || 1n);
      return rat(neg ? -p1 : p1, q1);
    }
    p0 = p1; p1 = p2;
    q0 = q1; q1 = q2;
    const rem = x % y;
    x = y;
    y = rem;
  }
  if (q1 === 0n) return rat(neg ? -tn : tn, td);
  return rat(neg ? -p1 : p1, q1);
}

/** Exact truncating decimal expansion — deterministic on every platform. */
export function formatRational(r: Rational, places = 4): string {
  const neg = r.num < 0n;
  const n = neg ? -r.num : r.num;
  const integer = n / r.den;
  let rem = n % r.den;
  if (rem === 0n) return `${neg ? '-' : ''}${integer}`;
  let frac = '';
  for (let i = 0; i < places; i += 1) {
    rem *= 10n;
    frac += (rem / r.den).toString();
    rem %= r.den;
    if (rem === 0n) break;
  }
  return `${neg ? '-' : ''}${integer}.${frac}`;
}

/* ------------------------------- the model ------------------------------- */

export interface BetaCounts { successes: bigint; trials: bigint }

/** Prior pseudo-counts. The default is the uniform 1/1 (Laplace) prior. */
export interface Smooth { alpha: bigint; beta: bigint }
export const UNIFORM_PRIOR: Smooth = { alpha: 1n, beta: 1n };

/** p = (successes + α) / (trials + α + β), exact. */
export function betaPosterior(counts: BetaCounts, prior: Smooth = UNIFORM_PRIOR): Rational {
  if (counts.successes < 0n || counts.trials < counts.successes) {
    throw new Error(`invalid beta counts: ${counts.successes}/${counts.trials}`);
  }
  return rat(counts.successes + prior.alpha, counts.trials + prior.alpha + prior.beta);
}

export type Posterior =
  | {
      status: 'measured';
      bucket: string;
      p: Rational;
      counts: BetaCounts;
      prior: Smooth;
      /** Digest of the ledger the counts came from, when it is a file. */
      digest: string | null;
      /** Ledger lines that claimed to be verdicts but could not be read. */
      badLines: number;
    }
  | { status: 'unknown'; bucket: string; reason: string };

/* ------------------------------- the ledger ------------------------------- */

export interface VerdictRow {
  outcome: 'ok' | 'failed' | 'unknown';
  kind?: string;
  reason?: string;
}

export interface VerdictBatch {
  file: string;
  missing: boolean;
  rows: VerdictRow[];
  /** Lines that looked like verdict rows but did not parse. Never silent. */
  badLines: number;
  digest: string | null;
}

const OUTCOMES = new Set(['ok', 'failed', 'unknown']);

function looksLikeVerdict(r: Record<string, unknown>): boolean {
  return isVerdictRecord(r);
}

/**
 * Read `tool_verdict` rows out of the metrics ledger, defensively. The exact
 * row shape is owned by `metrics.ts`; this reader accepts the documented
 * spellings and counts anything it cannot read instead of guessing.
 */
export function verdictsFromMetricsFile(file: string): VerdictBatch {
  let raw: string;
  let digest: string | null = null;
  let buf: Buffer;
  try {
    buf = readFileSync(file);
    raw = buf.toString('utf8');
    digest = createHash('sha256').update(buf).digest('hex').slice(0, 16);
  } catch {
    return { file, missing: true, rows: [], badLines: 0, digest: null };
  }
  const rows: VerdictRow[] = [];
  let badLines = 0;
  for (const line of raw.split('\n')) {
    const text = line.trim();
    if (!text) continue;
    let parsed: unknown;
    try { parsed = JSON.parse(text); } catch { badLines += 1; continue; }
    if (!parsed || typeof parsed !== 'object') continue;
    const r = parsed as Record<string, unknown>;
    if (!looksLikeVerdict(r)) continue;
    const outcome = verdictOutcomeOf(r);
    if (typeof outcome !== 'string' || !OUTCOMES.has(outcome)) { badLines += 1; continue; }
    const { kind, reason } = normalizeVerdictFields(r);
    rows.push({
      outcome: outcome as VerdictRow['outcome'],
      ...(kind ? { kind } : {}),
      ...(reason ? { reason } : {}),
    });
  }
  return { file, missing: false, rows, badLines, digest };
}

/* Content-digest-keyed cache: a ledger is read many times per turn, parsed once. */
const cache = new Map<string, { digest: string; batch: VerdictBatch }>();

export function verdictsFromMetricsFileCached(file: string): VerdictBatch {
  let buf: Buffer;
  try {
    buf = readFileSync(file);
  } catch {
    cache.delete(file);
    return { file, missing: true, rows: [], badLines: 0, digest: null };
  }
  // Key by the file's content digest (not size:mtime, which misses same-ms appends).
  const fullDigest = createHash('sha256').update(buf).digest('hex');
  const hit = cache.get(file);
  if (hit && hit.digest === fullDigest) return hit.batch;
  const raw = buf.toString('utf8');
  const rows: VerdictRow[] = [];
  let badLines = 0;
  for (const line of raw.split('\n')) {
    const text = line.trim();
    if (!text) continue;
    let parsed: unknown;
    try { parsed = JSON.parse(text); } catch { badLines += 1; continue; }
    if (!parsed || typeof parsed !== 'object') continue;
    const r = parsed as Record<string, unknown>;
    if (!isVerdictRecord(r)) continue;
    const outcome = verdictOutcomeOf(r);
    if (typeof outcome !== 'string' || !OUTCOMES.has(outcome)) { badLines += 1; continue; }
    const { kind, reason } = normalizeVerdictFields(r);
    rows.push({
      outcome: outcome as VerdictRow['outcome'],
      ...(kind ? { kind } : {}),
      ...(reason ? { reason } : {}),
    });
  }
  const batch: VerdictBatch = {
    file, missing: false, rows, badLines,
    digest: fullDigest.slice(0, 16),
  };
  cache.set(file, { digest: fullDigest, batch });
  if (cache.size > 16) {
    const oldest = cache.keys().next().value;
    if (typeof oldest === 'string') cache.delete(oldest);
  }
  return batch;
}

export function clearVerdictCache(): void { cache.clear(); }

/** The documented default ledger location. */
export function verdictsDefaultPath(root: string): string {
  return join(root, '.thaum', 'metrics.jsonl');
}

/* -------------------------------- buckets -------------------------------- */

const TAG_VARIANTS = new Map<string, Set<string>>();

/**
 * Fixed-vocabulary tag: lowercase, `[a-z0-9_-]`, bounded length. No paths.
 * Long raw inputs get a deterministic hash suffix so distinct long reasons do
 * not merge; short inputs that normalize together are recorded as collisions
 * (queryable via tagCollisionReport) instead of silently conflating evidence.
 */
export function tag(value: unknown): string {
  const raw = String(value ?? '').trim();
  if (!raw) return 'other';
  const base = raw.toLowerCase().replace(/[^a-z0-9_-]/g, '_');
  let out = base || 'other';
  if (raw.length > 32 || out.length > 32) {
    out = `${out.slice(0, 24)}_${createHash('sha256').update(raw).digest('hex').slice(0, 8)}`;
  }
  let variants = TAG_VARIANTS.get(out);
  if (!variants) { variants = new Set<string>(); TAG_VARIANTS.set(out, variants); }
  variants.add(raw);
  return out;
}

export interface TagCollision {
  tag: string;
  variants: number;
  /** Deterministic sample of raw spellings (bounded, no path policy change). */
  examples: string[];
}

/** Tags that merged more than one distinct raw spelling. */
export function tagCollisionReport(): TagCollision[] {
  const out: TagCollision[] = [];
  for (const [tagValue, variants] of TAG_VARIANTS) {
    if (variants.size <= 1) continue;
    out.push({
      tag: tagValue, variants: variants.size,
      examples: [...variants].sort().slice(0, 5),
    });
  }
  return out.sort((a, b) => a.tag.localeCompare(b.tag));
}

export function clearTagCollisionReport(): void { TAG_VARIANTS.clear(); }

/** Bucket for "will the repair for this failure shape land?" */
export function repairBucket(kind?: string, reason?: string): string {
  return ['repair', `kind=${tag(kind)}`, `reason=${tag(reason)}`].join('|');
}

export type BucketOf = (r: VerdictRow) => string | null;

/** Count ok/failed verdicts per bucket. `unknown` outcomes are not trials. */
export function countsByBucket(rows: readonly VerdictRow[], bucketOf: BucketOf): Map<string, BetaCounts> {
  const out = new Map<string, BetaCounts>();
  for (const r of rows) {
    if (r.outcome !== 'ok' && r.outcome !== 'failed') continue;
    const bucket = bucketOf(r);
    if (!bucket) continue;
    const c = out.get(bucket) ?? { successes: 0n, trials: 0n };
    c.trials += 1n;
    if (r.outcome === 'ok') c.successes += 1n;
    out.set(bucket, c);
  }
  return out;
}

/* ------------------------------- measuring ------------------------------- */

/** JSON-safe view (bigint counts become decimal strings). */
export function posteriorJson(post: Posterior, decision?: Decision): Record<string, unknown> {
  if (post.status === 'unknown') {
    return { status: 'unknown', bucket: post.bucket, reason: post.reason };
  }
  return {
    status: 'measured',
    bucket: post.bucket,
    p: `${post.p.num}/${post.p.den}`,
    pDecimal: formatRational(post.p),
    counts: { successes: post.counts.successes.toString(), trials: post.counts.trials.toString() },
    prior: { alpha: post.prior.alpha.toString(), beta: post.prior.beta.toString() },
    digest: post.digest,
    badLines: post.badLines,
    ...(decision ? { decision: { action: decision.action, why: decision.why } } : {}),
  };
}

function withJson<T extends Posterior>(post: T): T {
  Object.defineProperty(post, 'toJSON', {
    enumerable: false,
    value: () => posteriorJson(post),
  });
  return post;
}

function toBig(v: number | bigint | null | undefined, fallback: bigint): bigint {
  if (typeof v === 'bigint') return v;
  if (typeof v === 'number' && Number.isFinite(v)) return BigInt(Math.max(0, Math.floor(v)));
  return fallback;
}

export function measureFromCounts(
  bucket: string,
  counts: BetaCounts,
  opts: { prior?: Smooth; digest?: string | null; badLines?: number } = {},
): Posterior {
  if (counts.trials === 0n) {
    return withJson({ status: 'unknown', bucket, reason: 'no recorded verdicts for this bucket' });
  }
  return withJson({
    status: 'measured',
    bucket,
    p: betaPosterior(counts, opts.prior ?? UNIFORM_PRIOR),
    counts,
    prior: opts.prior ?? UNIFORM_PRIOR,
    digest: opts.digest ?? null,
    badLines: opts.badLines ?? 0,
  });
}

/**
 * Posterior for one bucket from a ledger batch. Below `minTrials` the answer
 * is `unknown` — the threshold is part of the claim, not a hidden constant.
 */
export function measure(
  bucket: string,
  batch: VerdictBatch,
  bucketOf: BucketOf,
  opts: { prior?: Smooth; minTrials?: number | bigint } = {},
): Posterior {
  const minTrials = toBig(opts.minTrials, 0n);
  const counts = countsByBucket(batch.rows, bucketOf).get(bucket);
  const successes = counts?.successes ?? 0n;
  const trials = counts?.trials ?? 0n;
  if (trials === 0n) {
    return withJson({ status: 'unknown', bucket, reason: 'no recorded verdicts for this bucket' });
  }
  if (trials < minTrials) {
    return withJson({
      status: 'unknown', bucket,
      reason: `only ${trials} recorded verdict${trials === 1n ? '' : 's'}; the policy asks for at least ${minTrials}`,
    });
  }
  return measureFromCounts(bucket, { successes, trials }, {
    prior: opts.prior, digest: batch.digest, badLines: batch.badLines,
  });
}

/* ------------------------------- deciding -------------------------------- */

export interface Policy {
  minTrials: number | bigint;
  /** Auto-act at or above this posterior. */
  autoAbove: Rational;
  /** Decline (skip the attempt) at or below this posterior. */
  declineBelow: Rational;
}

/** Defaults come from the policy registry: 8 trials, act at ≥ 4/5, decline at ≤ 1/5. */
export const DEFAULT_POLICY: Policy = (() => {
  const d = DEFAULT_POLICY_REGISTRY.decision;
  const auto = policyRational(d.autoAbove);
  const decline = policyRational(d.declineBelow);
  return {
    minTrials: BigInt(d.minTrials),
    autoAbove: rat(auto.num, auto.den),
    declineBelow: rat(decline.num, decline.den),
  };
})();

export interface DecisionCertificate {
  /** Exact e-process wealth for successes/failures under p0=1/2, p1=3/4, alpha=1/2. */
  eValue: Rational;
  threshold: Rational;
  alpha: Rational;
  p0: Rational;
  p1: Rational;
  sufficient: boolean;
  policyDigest: string;
}

export interface Decision {
  action: 'auto' | 'ask' | 'decline' | 'unknown';
  bucket: string;
  p: Rational | null;
  trials: bigint | null;
  /** The claim, in words a human can check. */
  why: string;
  policyDigest?: string;
  certificate?: DecisionCertificate;
}

function powR(base: Rational, exp: bigint): Rational {
  let e = exp < 0n ? -exp : exp;
  let b = base;
  let out = rat(1n, 1n);
  while (e > 0n) {
    if (e & 1n) out = mulR(out, b);
    b = mulR(b, b);
    e >>= 1n;
  }
  return exp < 0n ? divR(rat(1n, 1n), out) : out;
}

function decisionCertificate(counts: BetaCounts): DecisionCertificate {
  const p0 = rat(1n, 2n);
  const p1 = rat(3n, 4n);
  const alpha = rat(1n, 2n);
  const successes = counts.successes;
  const failures = counts.trials - counts.successes;
  // Kelly lambda at p0=1/2, p1=3/4 is 1, so per-step factors are 3/2 (ok) and 1/2 (failed).
  const eValue = mulR(powR(rat(3n, 2n), successes), powR(rat(1n, 2n), failures));
  const threshold = divR(rat(1n, 1n), alpha);
  return {
    eValue, threshold, alpha, p0, p1,
    sufficient: compareRationals(eValue, threshold) >= 0,
    policyDigest: policyDigest(),
  };
}

export function decide(post: Posterior, policy: Policy = DEFAULT_POLICY): Decision {
  const digest = policyDigest();
  if (post.status === 'unknown') {
    return { action: 'unknown', bucket: post.bucket, p: null, trials: null, why: post.reason, policyDigest: digest };
  }
  const minTrials = toBig(policy.minTrials, 0n);
  if (post.counts.trials < minTrials) {
    return {
      action: 'unknown', bucket: post.bucket, p: null, trials: post.counts.trials,
      why: `only ${post.counts.trials} trial${post.counts.trials === 1n ? '' : 's'}; the policy requires ${minTrials}`, policyDigest: digest,
    };
  }
  if (compareRationals(post.p, policy.autoAbove) >= 0) {
    return {
      action: 'auto', bucket: post.bucket, p: post.p, trials: post.counts.trials,
      why: `${formatRational(post.p)} >= ${formatRational(policy.autoAbove)} over ${post.counts.trials} trial${post.counts.trials === 1n ? '' : 's'}`,
      policyDigest: digest,
      certificate: decisionCertificate(post.counts),
    };
  }
  if (compareRationals(post.p, policy.declineBelow) <= 0) {
    return {
      action: 'decline', bucket: post.bucket, p: post.p, trials: post.counts.trials,
      why: `${formatRational(post.p)} <= ${formatRational(policy.declineBelow)} over ${post.counts.trials} trial${post.counts.trials === 1n ? '' : 's'}`,
      policyDigest: digest,
    };
  }
  return {
    action: 'ask', bucket: post.bucket, p: post.p, trials: post.counts.trials,
    why: `${formatRational(policy.declineBelow)} < ${formatRational(post.p)} < ${formatRational(policy.autoAbove)} over ${post.counts.trials} trial${post.counts.trials === 1n ? '' : 's'}`,
    policyDigest: digest,
  };
}

/** Compact header/body value for the TUI: `bucket;p=41/47;n=45;s=40;decision=auto`. */
export function posteriorHeader(post: Posterior, decision?: Decision): string {
  if (post.status === 'unknown') return `${post.bucket};status=unknown;n=0`;
  const parts = [
    post.bucket,
    `p=${post.p.num}/${post.p.den}`,
    `n=${post.counts.trials}`,
    `s=${post.counts.successes}`,
    ...(post.badLines > 0 ? [`bad=${post.badLines}`] : []),
    ...(decision ? [`decision=${decision.action}`] : []),
  ];
  return parts.join(';');
}
