// Own-property-safe dictionary helpers.
//
// JavaScript objects inherit names such as `toString`, `constructor` and an
// accessor for `__proto__`. Dynamic keys built from model identifiers, expert
// ids, intents or ledger values must not accidentally read an inherited member
// or change an object's prototype. Internal maps stay plain objects for JSON
// compatibility, but every dynamic membership test and write goes through these
// helpers.

/** True only for an own property, never an inherited prototype member. */
export function hasOwn(obj: object | null | undefined, key: string): boolean {
  return obj != null && Object.prototype.hasOwnProperty.call(obj, key);
}

/** Define an own data property, including the special `__proto__` key. */
export function setOwn<T>(obj: Record<string, T>, key: string, value: T): void {
  if (key === '__proto__') {
    Object.defineProperty(obj, key, {
      value,
      writable: true,
      enumerable: true,
      configurable: true,
    });
  } else {
    obj[key] = value;
  }
}

/** Read an own property, or undefined when absent/inherited. */
export function getOwn<T>(obj: Record<string, T> | null | undefined, key: string): T | undefined {
  return hasOwn(obj, key) ? obj![key] : undefined;
}

/** Increment an own integer counter without touching inherited values. */
export function incrementOwn(obj: Record<string, number>, key: string, by = 1): number {
  const next = (hasOwn(obj, key) ? obj[key]! : 0) + by;
  setOwn(obj, key, next);
  return next;
}
