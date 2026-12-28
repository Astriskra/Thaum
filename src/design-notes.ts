// Part B design notes B2–B4 as explicit claims with named missing evidence.
//
// A design promise is not a proven capability. Each note below is an `unknown`
// claim whose evidence names exactly what is missing; `assumes` carries those
// missing-evidence keys so the TMS invalidation frontier can revisit the note
// when a probe lands. Nothing here reads as a pass until real evidence exists.

import { unknown, isPass, type Claim, type EvidenceRef } from './claim.js';
import { canonicalJson } from './tms.js';

export interface DesignNoteValue {
  topic: 'B2' | 'B3' | 'B4';
  summary: string;
  implemented: string[];
  missingEvidence: string[];
}

export interface DesignNote {
  id: string;
  topic: 'B2' | 'B3' | 'B4';
  title: string;
  claim: Claim<DesignNoteValue>;
  missingEvidence: string[];
}

function noteClaim(
  id: string,
  topic: 'B2' | 'B3' | 'B4',
  summary: string,
  implemented: string[],
  missing: Array<{ id: string; note: string }>,
): DesignNote {
  const missingIds = missing.map((m) => `missing:${m.id}`);
  const evidence: EvidenceRef[] = missing.map((m) => ({
    kind: 'missing-evidence',
    id: m.id,
    note: m.note,
  }));
  const base = unknown<DesignNoteValue>(
    `design note ${id} is not yet established; missing evidence: ${missingIds.join(', ')}`,
    {
      assumes: missingIds,
      about: [`design:${id}`, `design:${topic}`],
    },
  );
  const claim: Claim<DesignNoteValue> = {
    ...base,
    evidence,
    ...(base.value !== undefined ? { value: base.value } : {}),
  };
  return {
    id,
    topic,
    title: summary,
    claim: {
      ...claim,
      value: { topic, summary, implemented, missingEvidence: missingIds },
    },
    missingEvidence: missingIds,
  };
}

/** B2–B4 design notes, each as a claim naming its missing evidence. */
export function designNotes(): DesignNote[] {
  return [
    noteClaim(
      'B2.typed-relations',
      'B2',
      'Typed relations and constraints should come from language oracles (TS compiler API / rust-analyzer) rather than expanding heuristics.',
      ['src/code-intel.ts symbolic call graph', 'src/api-impact.ts signature delta and call-site discovery'],
      [
        { id: 'ts-compiler-api-relation-probe', note: 'no TypeScript compiler API assignability/type-contract probe has been run' },
        { id: 'rust-analyzer-protocol-probe', note: 'no rust-analyzer LSP probe for impl/override/lifetime relations exists' },
        { id: 'constraint-oracle-coverage', note: 'must-be-awaited/lifecycle ordering extraction has no oracle coverage measurement' },
      ],
    ),
    noteClaim(
      'B2.typed-relations-extraction',
      'B2',
      'Relation kinds (defines/references/overrides/implements/instantiates/imports/reexports/dependsOn/readsFrom/writesTo/satisfies/constrains) must stay distinguished in claims, with compiler-backed truth preferred.',
      ['src/code-intel.ts relation extraction for TS/JS/Python token parsers', 'src/tms.ts about/assumes dependency edges'],
      [
        { id: 'override-implements-cross-language-truth', note: 'override/implements resolution is heuristic without compiler/LSP evidence' },
        { id: 'readsFrom-writesTo-field-precision', note: 'field-level read/write aliasing has no measured precision benchmark' },
        { id: 'constraint-contradiction-witness-coverage', note: 'constraint propagation lacks a corpus of witnessed contradictions' },
      ],
    ),
    noteClaim(
      'B3.reasoning-mechanisms',
      'B3',
      'Forward chaining, constraint propagation with counterexample sites, verification-condition generation, unique forced-edit derivation and CEGAR must run on TMS claims under the oracle budget.',
      ['src/tms.ts transitive invalidation frontier and re-derivation', 'src/propagation.ts M0 forced/hypothesis/requires-decision classification'],
      [
        { id: 'verification-condition-generator', note: 'no verification-condition generator emits machine-checked obligations yet' },
        { id: 'cegar-counterexample-loop', note: 'no CEGAR refinement loop has been run on failed verifications' },
        { id: 'forced-edit-uniqueness-benchmark', note: 'forced-edit uniqueness has only fixture coverage, not mined-commit precision numbers' },
        { id: 'constraint-propagation-witness-corpus', note: 'no corpus of contradicted claims with concrete counterexample sites' },
      ],
    ),
    noteClaim(
      'B4.oracle-budget-and-rule-learning',
      'B4',
      'Oracle calls prune the search under a hard budget; rules learned from own git history are versioned derived claims whose assumptions are examples, validated on other commits before promotion, and invalidated by one counterexample.',
      [
        'src/tms.ts ruleClaim/preferenceClaim with versioned provenance and example assumptions',
        'src/propagation.ts optional bounded typecheck certificate gate; unknown when not run',
        'M0 git commit mining and offline propagation metrics',
        'src/rule-induction.ts history-mined literal anti-unification with train/held-out split and unchanged-line counterexamples',
        'src/learn.ts rewrite-rule proof obligation (idempotence, fixed point, clean-diff no-op, maps-examples, held-out, negative-no-fire)',
      ],
      [
        { id: 'anti-unification-training-corpus', note: 'anti-unification over before/after commit diff pairs has only bounded local-history mining, not a large-scale corpus benchmark' },
        { id: 'rule-promotion-cross-validation', note: 'held-out commit validation exists per candidate, but no global train/test promotion protocol across repositories is measured' },
        { id: 'learned-rule-precision-recall', note: 'no measured precision/recall or one-counterexample regression corpus for learned rules' },
        { id: 'accepted-corrected-edit-feedback-corpus', note: 'training from accepted vs corrected edits is not wired into a versioned rule store yet' },
      ],
    ),
  ];
}

export function designNotesJson(): Array<Record<string, unknown>> {
  return designNotes().map((note) => ({
    id: note.id,
    topic: note.topic,
    title: note.title,
    status: note.claim.status,
    pass: isPass(note.claim),
    about: note.claim.about,
    assumes: note.claim.assumes,
    evidence: note.claim.evidence,
    missingEvidence: note.missingEvidence,
    reason: note.claim.reason,
  }));
}

export function designNotesText(): string {
  const lines: string[] = ['Part B design notes (claims; none is a pass without evidence):'];
  for (const note of designNotes()) {
    lines.push(`- ${note.id} [${note.claim.status}] ${note.title}`);
    lines.push(`  missing: ${note.missingEvidence.join(', ')}`);
  }
  return lines.join('\n');
}

export { canonicalJson as designCanonicalJson };
