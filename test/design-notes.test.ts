// B2–B4 design notes must be claims with named missing evidence, never passes.

import test from 'node:test';
import assert from 'node:assert/strict';
import { designNotes, designNotesJson, designNotesText } from '../src/design-notes.js';
import { isPass, isKnown } from '../src/claim.js';

test('B2-B4 design notes are explicit unknown claims naming missing evidence', () => {
  const notes = designNotes();
  assert.ok(notes.length >= 4);
  assert.deepEqual([...new Set(notes.map((n) => n.topic))].sort(), ['B2', 'B3', 'B4']);
  for (const note of notes) {
    assert.equal(note.claim.status, 'unknown', `${note.id} must not claim success`);
    assert.equal(isKnown(note.claim), false);
    assert.equal(isPass(note.claim), false);
    assert.ok(note.missingEvidence.length > 0, `${note.id} needs named missing evidence`);
    assert.ok(note.claim.assumes.some((a) => a.startsWith('missing:')), `${note.id} assumptions must carry missing keys`);
    assert.ok(note.claim.about.includes(`design:${note.id}`));
    assert.ok(note.claim.evidence.length > 0, `${note.id} names its missing evidence as EvidenceRefs`);
    assert.ok(note.claim.evidence.every((e) => e.kind === 'missing-evidence' && e.id && e.note));
    assert.match(note.claim.reason ?? '', /missing evidence/);
  }
  const json = designNotesJson();
  assert.ok(json.every((row) => row.status === 'unknown' && row.pass === false));
  const text = designNotesText();
  assert.match(text, /B2\.typed-relations/);
  assert.match(text, /missing:/);
});
