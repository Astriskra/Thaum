// Optional deterministic worker-thread offload (H1).
//
// Offload is opt-in (`workerOffload: true`), bounded to a fixed worker count,
// and returns results in submission order. Worker execution calls the same pure
// functions as the synchronous fallback; if a worker cannot start or fails, the
// synchronous implementation runs instead and the result is identical.

import { Worker } from 'node:worker_threads';
import { alignmentPosterior, type AlignmentResult, type AlignmentOptions } from './alignment.js';
import { infer, type BayesModel, type InferenceOptions, type InferenceResult } from './bayes.js';
import { answerCodeQuestion, type CodeAnswer } from './code-intel.js';

export type OffloadTask = 'alignment' | 'infer' | 'ask';

export interface OffloadOptions {
  workerOffload?: boolean;
  workerThreads?: number;
}

export interface OffloadStats {
  syncCalls: number;
  workerCalls: number;
  fallbackCalls: number;
  workers: number;
  maxWorkers: number;
}

const OFFLOAD_STATS: OffloadStats = {
  syncCalls: 0,
  workerCalls: 0,
  fallbackCalls: 0,
  workers: 0,
  maxWorkers: 0,
};
let offloadSeq = 0;

export function offloadStats(): OffloadStats {
  return { ...OFFLOAD_STATS };
}

export function resetOffloadStats(): void {
  OFFLOAD_STATS.syncCalls = 0;
  OFFLOAD_STATS.workerCalls = 0;
  OFFLOAD_STATS.fallbackCalls = 0;
  OFFLOAD_STATS.workers = 0;
  OFFLOAD_STATS.maxWorkers = 0;
}

export interface AlignmentOffloadPayload {
  fileText: string;
  oldString: string;
  opts?: AlignmentOptions;
  includeLineCosts?: boolean;
  linePairs?: Array<[string, string]>;
}

export interface InferenceOffloadPayload {
  model: BayesModel;
  query: string;
  evidence?: Record<string, string>;
  opts?: InferenceOptions;
  add?: boolean;
}

export interface AskOffloadPayload {
  question: string;
  opts?: Record<string, unknown>;
}

/** Synchronous fallback using the exact same public implementations. */
export function runOffloadTaskSync(task: 'alignment', payload: AlignmentOffloadPayload): unknown;
export function runOffloadTaskSync(task: 'infer', payload: InferenceOffloadPayload): InferenceResult;
export function runOffloadTaskSync(task: 'ask', payload: AskOffloadPayload): CodeAnswer | null;
export function runOffloadTaskSync(task: OffloadTask, payload: unknown): unknown;
export function runOffloadTaskSync(task: OffloadTask, payload: unknown): unknown {
  if (task === 'alignment') {
    const p = (payload || {}) as AlignmentOffloadPayload;
    const result = alignmentPosterior(p.fileText, p.oldString, p.opts || {});
    if (p.includeLineCosts) {
      // Keep the shared implementation in the worker entry; sync callers that
      // need line costs use lineEmissionCost directly.
      return result;
    }
    return result;
  }
  if (task === 'infer') {
    const p = (payload || {}) as InferenceOffloadPayload;
    return infer(p.model, p.query, p.evidence || {}, {
      ...(p.opts || {}),
      ...(p.add === true ? { add: true } : {}),
    });
  }
  if (task === 'ask') {
    const p = (payload || {}) as AskOffloadPayload;
    return answerCodeQuestion(p.question, p.opts || {});
  }
  throw new Error(`unknown offload task: ${String(task)}`);
}

interface WorkerSlot {
  worker: Worker;
  pendingId: number | null;
  pending?: { resolve: (value: unknown) => void; reject: (err: Error) => void };
}

interface QueueItem {
  id: number;
  task: OffloadTask;
  payload: unknown;
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
}

class DeterministicWorkerPool {
  private readonly slots: WorkerSlot[] = [];
  private readonly queue: QueueItem[] = [];
  private readonly size: number;

  constructor(size: number) {
    this.size = size;
    OFFLOAD_STATS.maxWorkers = Math.max(OFFLOAD_STATS.maxWorkers, size);
  }

  private spawn(): WorkerSlot | null {
    try {
      const url = new URL('./worker-entry.js', import.meta.url);
      const worker = new Worker(url, { execArgv: [] });
      const slot: WorkerSlot = { worker, pendingId: null };
      worker.on('message', (msg: { id?: number; ok?: boolean; result?: unknown; error?: string }) => {
        if (!slot.pending || msg?.id !== slot.pendingId) return;
        const pending = slot.pending;
        slot.pending = undefined;
        slot.pendingId = null;
        if (msg.ok) pending.resolve(msg.result);
        else pending.reject(new Error(msg.error || 'worker task failed'));
        worker.unref?.();
        this.pump();
      });
      const fail = (err: Error) => {
        if (slot.pending) {
          const pending = slot.pending;
          slot.pending = undefined;
          slot.pendingId = null;
          pending.reject(err instanceof Error ? err : new Error(String(err)));
        }
        worker.unref?.();
        this.pump();
      };
      worker.on('error', fail);
      worker.on('exit', (code) => {
        if (slot.pending) fail(new Error(`worker exited with code ${code}`));
      });
      worker.unref?.();
      this.slots.push(slot);
      OFFLOAD_STATS.workers = this.slots.length;
      return slot;
    } catch {
      return null;
    }
  }

  private freeSlot(): WorkerSlot | null {
    for (const slot of this.slots) {
      if (slot.pendingId === null) return slot;
    }
    if (this.slots.length < this.size) return this.spawn();
    return null;
  }

  private pump(): void {
    while (this.queue.length) {
      const slot = this.freeSlot();
      if (!slot) return;
      const item = this.queue.shift()!;
      slot.pendingId = item.id;
      slot.pending = { resolve: item.resolve, reject: item.reject };
      slot.worker.ref?.();
      try {
        slot.worker.postMessage({ id: item.id, task: item.task, payload: item.payload });
      } catch (err) {
        slot.pending = undefined;
        slot.pendingId = null;
        slot.worker.unref?.();
        item.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  submit(task: OffloadTask, payload: unknown): Promise<unknown> {
    return new Promise((resolve, reject) => {
      const id = ++offloadSeq;
      this.queue.push({ id, task, payload, resolve, reject });
      this.pump();
    });
  }

  async close(): Promise<void> {
    const slots = this.slots.splice(0);
    OFFLOAD_STATS.workers = 0;
    await Promise.all(slots.map(async (slot) => {
      slot.pending = undefined;
      slot.pendingId = null;
      try { await slot.worker.terminate(); } catch { /* already gone */ }
    }));
  }
}

let sharedPool: DeterministicWorkerPool | null = null;

function poolFor(workers: number): DeterministicWorkerPool {
  if (!sharedPool) sharedPool = new DeterministicWorkerPool(workers);
  return sharedPool;
}

export async function closeOffloadPool(): Promise<void> {
  if (!sharedPool) return;
  const pool = sharedPool;
  sharedPool = null;
  await pool.close();
}

function workerCount(opts: OffloadOptions = {}): number {
  const n = Number.isFinite(Number(opts.workerThreads)) ? Math.floor(Number(opts.workerThreads)) : 1;
  return Math.max(1, Math.min(4, n));
}

/**
 * Run one deterministic task, optionally offloaded to a worker thread. The
 * result is always the same exact value as the synchronous fallback; worker
 * startup failures transparently fall back to the synchronous implementation.
 */
export async function runOffloaded<T = unknown>(
  task: OffloadTask,
  payload: unknown,
  opts: OffloadOptions = {},
): Promise<T> {
  if (opts.workerOffload !== true) {
    OFFLOAD_STATS.syncCalls += 1;
    return runOffloadTaskSync(task, payload as never) as T;
  }
  try {
    const pool = poolFor(workerCount(opts));
    const result = await pool.submit(task, payload);
    OFFLOAD_STATS.workerCalls += 1;
    return result as T;
  } catch {
    OFFLOAD_STATS.fallbackCalls += 1;
    return runOffloadTaskSync(task, payload as never) as T;
  }
}

/** Offload a batch while preserving input order regardless of completion order. */
export async function runOffloadedBatch<T = unknown>(
  tasks: ReadonlyArray<{ task: OffloadTask; payload: unknown }>,
  opts: OffloadOptions = {},
): Promise<T[]> {
  return Promise.all(tasks.map((entry) => runOffloaded<T>(entry.task, entry.payload, opts)));
}

export async function alignmentOffloaded(
  payload: AlignmentOffloadPayload,
  opts: OffloadOptions = {},
): Promise<AlignmentResult> {
  return runOffloaded<AlignmentResult>('alignment', payload, opts);
}

export async function inferOffloaded(
  payload: InferenceOffloadPayload,
  opts: OffloadOptions = {},
): Promise<InferenceResult> {
  return runOffloaded<InferenceResult>('infer', payload, opts);
}

export async function answerCodeQuestionOffloaded(
  question: string,
  opts: Record<string, unknown> = {},
  offload: OffloadOptions = {},
): Promise<CodeAnswer | null> {
  return runOffloaded<CodeAnswer | null>('ask', { question, opts }, offload);
}
