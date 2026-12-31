// Shared in-memory update executor. Both the patch calculus and the disk
// applier consume this single simulation so applicability and execution cannot
// diverge on multi-hunk or re-anchored updates.

import { indexOf } from './file-index.js';
import { resolveHunk, applyResolution, type HunkResolution, type ResolvePolicy } from './hunk-resolution.js';
import { detectProfile } from './lang-profile.js';
import type { Hunk, Opts, UpdateOp } from './types.js';

export interface UpdateStep {
  index: number;
  hunk: Hunk;
  resolution: HunkResolution;
  outcome: ReturnType<typeof applyResolution>;
}

export interface UpdateFailureInfo {
  index: number;
  hunk: Hunk;
  resolutionKind: string;
  count?: number;
  reason: string;
}

export interface UpdateSimulation {
  text: string;
  changed: number;
  already: number;
  alreadyApplied: boolean;
  steps: UpdateStep[];
  failure: UpdateFailureInfo | null;
}

export interface UpdateSimulationOptions {
  fuzzy?: boolean;
  applyOpts?: Opts;
  profile?: ReturnType<typeof detectProfile>;
  /** Journal pre-image texts, newest first, for deterministic three-way stale repair. */
  bases?: readonly string[];
  preTexts?: readonly string[];
}

export function simulateUpdate(text: string, op: UpdateOp, options: UpdateSimulationOptions = {}): UpdateSimulation {
  const policyBase = options.applyOpts ?? {};
  let current = String(text ?? '');
  let index = indexOf(current);
  let profile = options.profile ?? detectProfile(op.path ?? '', current, policyBase);
  const steps: UpdateStep[] = [];
  let changed = 0;
  let already = 0;
  let alreadyApplied = false;
  let failure: UpdateFailureInfo | null = null;

  for (let i = 0; i < (op.hunks || []).length; i += 1) {
    const h = op.hunks![i]!;
    const all = op.replaceAll === true || h.replaceAll === true;
    const policy: ResolvePolicy = {
      ...(profile ? { profile } : {}),
      ...(Number.isFinite(h.startOld) ? { startOld: Number(h.startOld) } : {}),
      ...(options.bases?.length ? { bases: options.bases } : {}),
      ...(options.preTexts?.length ? { preTexts: options.preTexts } : {}),
      replaceAll: all,
      ...(options.fuzzy ? { fuzzy: true } : {}),
    };
    const resolution = resolveHunk(index, h, policy);
    const outcome = applyResolution(index, resolution, { replaceAll: all });
    steps.push({ index: i, hunk: h, resolution, outcome });
    if (!outcome.ok) {
      failure = {
        index: i,
        hunk: h,
        resolutionKind: resolution.kind,
        ...(resolution.kind === 'ambiguous' ? { count: resolution.count } : {}),
        reason: outcome.reason || resolution.kind,
      };
      break;
    }
    if (outcome.changed) {
      current = outcome.text;
      changed += 1;
      index = indexOf(current);
      profile = detectProfile(op.path ?? '', current, policyBase);
    } else {
      already += 1;
      if (resolution.kind === 'already-applied') alreadyApplied = true;
    }
  }
  return { text: current, changed, already, alreadyApplied, steps, failure };
}
