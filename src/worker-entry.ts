// Worker-thread entry for deterministic offload (H1).
// Every task calls the same pure implementation as the in-process fallback and
// returns plain structured-cloneable data (bigint/rational objects included).

import { parentPort } from 'node:worker_threads';
import { alignmentPosterior, lineEmissionCost, alignmentCostsFrom, DEFAULT_ALIGNMENT_COSTS, type AlignmentOptions } from './alignment.js';
import { infer, type BayesModel, type InferenceOptions } from './bayes.js';
import { answerCodeQuestion } from './code-intel.js';

type TaskName = 'alignment' | 'infer' | 'ask';

function runTask(task: TaskName, payload: Record<string, unknown>): unknown {
  if (task === 'alignment') {
    const opts = (payload.opts && typeof payload.opts === 'object' ? payload.opts : {}) as AlignmentOptions;
    const result = alignmentPosterior(
      String(payload.fileText ?? ''),
      String(payload.oldString ?? ''),
      opts,
    );
    if (payload.includeLineCosts === true) {
      const costs = alignmentCostsFrom({ ...DEFAULT_ALIGNMENT_COSTS, ...(opts.costs || {}) });
      const pairs = Array.isArray(payload.linePairs) ? payload.linePairs as Array<[string, string]> : [];
      return {
        result,
        lineCosts: pairs.map(([diffLine, fileLine]) => lineEmissionCost(String(diffLine), String(fileLine), costs)),
      };
    }
    return result;
  }
  if (task === 'infer') {
    const model = payload.model as BayesModel;
    const query = String(payload.query ?? '');
    const evidence = (payload.evidence && typeof payload.evidence === 'object'
      ? payload.evidence
      : {}) as Record<string, string>;
    const opts = (payload.opts && typeof payload.opts === 'object' ? payload.opts : {}) as InferenceOptions;
    return infer(model, query, evidence, { ...opts, ...(payload.add === true ? { add: true } : {}) });
  }
  if (task === 'ask') {
    const opts = (payload.opts && typeof payload.opts === 'object' ? payload.opts : {}) as Record<string, unknown>;
    // Options arriving from the wire are plain data; never pass runtime objects
    // (index caches, view classes or functions) into structured clone.
    const clean = JSON.parse(JSON.stringify(opts, (_key, value) => typeof value === 'function' ? undefined : value));
    return answerCodeQuestion(String(payload.question ?? ''), clean);
  }
  throw new Error(`unknown offload task: ${String(task)}`);
}

parentPort?.on('message', (message: { id?: number; task?: TaskName; payload?: Record<string, unknown> }) => {
  if (!message || typeof message.id !== 'number' || !parentPort) return;
  try {
    const result = runTask(message.task as TaskName, message.payload || {});
    parentPort.postMessage({ id: message.id, ok: true, result });
  } catch (err) {
    parentPort.postMessage({ id: message.id, ok: false, error: (err as Error).message || String(err) });
  }
});
