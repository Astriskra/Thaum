// Shared snapshot cache contract: every cached value is keyed by a file
// signature and carries its byte estimate; invalidation is an explicit event
// instead of an ad-hoc map delete. Deterministic FIFO/LRU eviction only.

export interface SnapshotEntry<T> {
  sig: string;
  value: T;
  at: string;
  ttlMs?: number;
  bytes: number;
}

export interface SnapshotCacheOptions {
  limit: number;
  maxBytes?: number;
}

export class SnapshotCache<T> {
  private readonly entries = new Map<string, SnapshotEntry<T>>();
  private totalBytes = 0;
  private readonly limit: number;
  private readonly maxBytes: number;

  constructor(opts: SnapshotCacheOptions) {
    this.limit = Math.max(1, Math.floor(Number(opts.limit) || 1));
    this.maxBytes = opts.maxBytes && opts.maxBytes > 0 ? Math.floor(opts.maxBytes) : Number.MAX_SAFE_INTEGER;
  }

  get(key: string, sig: string): SnapshotEntry<T> | null {
    const entry = this.entries.get(key);
    if (!entry || entry.sig !== sig) return null;
    // Refresh recency on hit so the cache is a true LRU.
    this.entries.delete(key);
    this.entries.set(key, entry);
    return entry;
  }

  set(key: string, entry: SnapshotEntry<T>, reason = 'write'): void {
    void reason;
    const bytes = Math.max(0, Math.floor(Number(entry.bytes) || 0));
    const old = this.entries.get(key);
    if (old) {
      this.entries.delete(key);
      this.totalBytes -= old.bytes;
    }
    const stored = { ...entry, bytes };
    this.entries.set(key, stored);
    this.totalBytes += bytes;
    while (this.entries.size > this.limit || this.totalBytes > this.maxBytes) {
      const oldest = this.entries.keys().next().value;
      if (oldest === undefined || (this.entries.size === 1 && oldest === key)) break;
      const removed = this.entries.get(oldest);
      this.entries.delete(oldest);
      if (removed) this.totalBytes -= removed.bytes;
    }
  }

  invalidate(key: string, reason = 'invalidate'): boolean {
    void reason;
    const old = this.entries.get(key);
    if (!old) return false;
    this.entries.delete(key);
    this.totalBytes -= old.bytes;
    return true;
  }

  invalidateMismatch(key: string, sig: string, reason = 'signature-mismatch'): boolean {
    const old = this.entries.get(key);
    if (old && old.sig !== sig) return this.invalidate(key, reason);
    return false;
  }

  clear(): void {
    this.entries.clear();
    this.totalBytes = 0;
  }

  size(): number { return this.entries.size; }
  bytes(): number { return this.totalBytes; }
}
