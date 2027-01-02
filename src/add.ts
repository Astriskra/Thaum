// Exact algebraic decision diagrams (ADD) for deterministic compressed inference.
//
// A factor over finite discrete variables is represented as a canonical ordered
// decision diagram with exact rational leaves. Reduction merges identical
// children and a unique table shares every identical subfunction, so multiply
// / sum-out / restrict produce an exact compact representation while keeping
// values as bigint rationals. No floating point or randomness is used.

import { rat, addR, mulR, subR, type Rational } from './posterior.js';

export type AddOp = 'add' | 'mul' | 'sub';

interface TerminalNode {
  kind: 'terminal';
  id: number;
  value: Rational;
}

interface DecisionNode {
  kind: 'decision';
  id: number;
  variable: string;
  children: number[];
}

export type AddNode = TerminalNode | DecisionNode;

export interface AddStats {
  nodes: number;
  terminals: number;
  decisions: number;
  applyCalls: number;
}

export class AddBudgetError extends Error {
  constructor(limit: bigint) {
    super(`ADD node budget exceeded (${limit})`);
    this.name = 'AddBudgetError';
  }
}

export class AddManager {
  private readonly nodes: AddNode[] = [];
  private readonly terminals = new Map<string, number>();
  private readonly unique = new Map<string, number>();
  private readonly applyMemo = new Map<string, number>();
  private readonly restrictMemo = new Map<string, number>();
  private readonly sumMemo = new Map<string, number>();
  private readonly levels: Map<string, number>;
  private readonly domains: Map<string, readonly string[]>;
  private readonly maxNodes?: bigint;
  private readonly maxMemoEntries?: bigint;
  private readonly maxApplyCalls?: bigint;
  private applyCalls = 0;

  constructor(
    order: readonly string[],
    domains: ReadonlyMap<string, readonly string[]>,
    opts: { maxNodes?: bigint; maxMemoEntries?: bigint; maxApplyCalls?: bigint } = {},
  ) {
    this.levels = new Map(order.map((name, index) => [name, index]));
    this.domains = new Map(domains);
    if (opts.maxNodes !== undefined) this.maxNodes = opts.maxNodes;
    this.maxMemoEntries = opts.maxMemoEntries ?? (opts.maxNodes !== undefined ? opts.maxNodes * 64n : undefined);
    this.maxApplyCalls = opts.maxApplyCalls ?? (opts.maxNodes !== undefined ? opts.maxNodes * 64n : undefined);
  }

  private reserveNode(): void {
    if (this.maxNodes !== undefined && BigInt(this.nodes.length) >= this.maxNodes) {
      throw new AddBudgetError(this.maxNodes);
    }
  }

  private reserveMemoEntry(): void {
    if (this.maxMemoEntries === undefined) return;
    const used = BigInt(this.applyMemo.size + this.restrictMemo.size + this.sumMemo.size);
    if (used >= this.maxMemoEntries) throw new AddBudgetError(this.maxMemoEntries);
  }

  private reserveApplyCall(): void {
    this.applyCalls += 1;
    if (this.maxApplyCalls !== undefined && BigInt(this.applyCalls) > this.maxApplyCalls) {
      throw new AddBudgetError(this.maxApplyCalls);
    }
  }

  level(variable: string): number {
    const level = this.levels.get(variable);
    if (level === undefined) throw new Error(`ADD: unknown variable ${variable}`);
    return level;
  }

  domain(variable: string): readonly string[] {
    const domain = this.domains.get(variable);
    if (!domain) throw new Error(`ADD: no domain for variable ${variable}`);
    return domain;
  }

  node(id: number): AddNode {
    const node = this.nodes[id];
    if (!node) throw new Error(`ADD: unknown node ${id}`);
    return node;
  }

  terminal(value: Rational): number {
    const key = `${value.num}/${value.den}`;
    const existing = this.terminals.get(key);
    if (existing !== undefined) return existing;
    this.reserveNode();
    const id = this.nodes.length;
    const node: TerminalNode = { kind: 'terminal', id, value: rat(value.num, value.den) };
    this.nodes.push(node);
    this.terminals.set(key, id);
    return id;
  }

  decision(variable: string, children: readonly number[]): number {
    const domain = this.domain(variable);
    if (children.length !== domain.length) {
      throw new Error(`ADD: decision on ${variable} has ${children.length} children, expected ${domain.length}`);
    }
    let same = true;
    for (let i = 1; i < children.length; i += 1) {
      if (children[i] !== children[0]) { same = false; break; }
    }
    if (same) return children[0]!;
    const key = `${variable}\u0000${children.join(',')}`;
    const existing = this.unique.get(key);
    if (existing !== undefined) return existing;
    this.reserveNode();
    const id = this.nodes.length;
    const node: DecisionNode = { kind: 'decision', id, variable, children: [...children] };
    this.nodes.push(node);
    this.unique.set(key, id);
    return id;
  }

  apply(op: AddOp, a: number, b: number): number {
    if ((op === 'add' || op === 'mul') && a > b) return this.apply(op, b, a);
    const memoKey = `${op}\u0000${a}\u0000${b}`;
    const memo = this.applyMemo.get(memoKey);
    if (memo !== undefined) return memo;
    this.reserveApplyCall();
    const na = this.node(a);
    const nb = this.node(b);
    let result: number;
    if (na.kind === 'terminal' && nb.kind === 'terminal') {
      if (op === 'add') result = this.terminal(addR(na.value, nb.value));
      else if (op === 'mul') result = this.terminal(mulR(na.value, nb.value));
      else result = this.terminal(subR(na.value, nb.value));
      this.reserveMemoEntry();
      this.applyMemo.set(memoKey, result);
      return result;
    }
    // Pick the earliest variable in the global order.
    let variable: string;
    if (na.kind === 'terminal') variable = (nb as DecisionNode).variable;
    else if (nb.kind === 'terminal') variable = na.variable;
    else variable = this.level(na.variable) <= this.level(nb.variable) ? na.variable : nb.variable;
    const domain = this.domain(variable);
    const children: number[] = [];
    for (let i = 0; i < domain.length; i += 1) {
      const ca = na.kind === 'terminal'
        ? a
        : (na.variable === variable ? na.children[i]! : a);
      const cb = nb.kind === 'terminal'
        ? b
        : (nb.variable === variable ? nb.children[i]! : b);
      children.push(this.apply(op, ca, cb));
    }
    result = this.decision(variable, children);
    this.reserveMemoEntry();
    this.applyMemo.set(memoKey, result);
    return result;
  }

  scalarMultiply(node: number, factor: Rational): number {
    return this.apply('mul', node, this.terminal(factor));
  }

  restrict(node: number, variable: string, value: string): number {
    const domain = this.domain(variable);
    const valueIndex = domain.indexOf(value);
    if (valueIndex < 0) throw new Error(`ADD: value ${value} is not in domain of ${variable}`);
    const memoKey = `${node}\u0000${variable}\u0000${valueIndex}`;
    const memo = this.restrictMemo.get(memoKey);
    if (memo !== undefined) return memo;
    const n = this.node(node);
    let result: number;
    if (n.kind === 'terminal') result = node;
    else {
      const nLevel = this.level(n.variable);
      const targetLevel = this.level(variable);
      if (n.variable === variable) result = n.children[valueIndex]!;
      else if (nLevel < targetLevel) {
        result = this.decision(n.variable, n.children.map((child) => this.restrict(child, variable, value)));
      } else {
        // Target variable precedes this node's variable and therefore cannot
        // occur below it; restricting an absent variable is a no-op.
        result = node;
      }
    }
    this.reserveMemoEntry();
    this.restrictMemo.set(memoKey, result);
    return result;
  }

  /**
   * Sum out a variable, multiplying by its domain size when the function at a
   * branch is independent of the variable (the explicit factor scope still
   * includes that variable, so summing over all its values is required).
   */
  sumOut(node: number, variable: string): number {
    const domain = this.domain(variable);
    const domainSize = rat(BigInt(domain.length), 1n);
    const memoKey = `${node}\u0000${variable}`;
    const memo = this.sumMemo.get(memoKey);
    if (memo !== undefined) return memo;
    const n = this.node(node);
    let result: number;
    if (n.kind === 'terminal') {
      result = this.scalarMultiply(node, domainSize);
    } else if (n.variable === variable) {
      let total = this.terminal(rat(0n, 1n));
      for (const child of n.children) total = this.apply('add', total, child);
      result = total;
    } else if (this.level(n.variable) < this.level(variable)) {
      result = this.decision(n.variable, n.children.map((child) => this.sumOut(child, variable)));
    } else {
      result = this.scalarMultiply(node, domainSize);
    }
    this.reserveMemoEntry();
    this.sumMemo.set(memoKey, result);
    return result;
  }

  /** Evaluate the ADD under an exact assignment; null means a needed variable was unassigned. */
  evaluate(node: number, assignment: Readonly<Record<string, string>>): Rational | null {
    const n = this.node(node);
    if (n.kind === 'terminal') return n.value;
    const value = assignment[n.variable];
    if (value === undefined) return null;
    const index = this.domain(n.variable).indexOf(value);
    if (index < 0) return null;
    return this.evaluate(n.children[index]!, assignment);
  }

  stats(): AddStats {
    let terminals = 0;
    let decisions = 0;
    for (const n of this.nodes) {
      if (n.kind === 'terminal') terminals += 1;
      else decisions += 1;
    }
    return { nodes: this.nodes.length, terminals, decisions, applyCalls: this.applyCalls };
  }
}

export interface AddFactor {
  /** Variables this factor's semantics include, even if the ADD reduced them away. */
  scope: readonly string[];
  root: number;
}
