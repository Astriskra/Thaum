// One tier vocabulary shared by anchoring, placement, probes and calibration.

export const CANONICAL_TIERS = ['exact', 'loose', 'collapsed', 'unified', 'fuzzy', 'alignment', 'none'] as const;
export type CanonicalTier = typeof CANONICAL_TIERS[number];

/** Map legacy/spelling variants onto the canonical tier enum. */
export function canonicalTier(raw: unknown): CanonicalTier {
  const value = String(raw ?? '').trim().toLowerCase();
  switch (value) {
    case 'exact': return 'exact';
    case 'loose':
    case 'ws': return 'loose';
    case 'collapsed': return 'collapsed';
    case 'unified':
    case 'token': return 'unified';
    case 'fuzzy': return 'fuzzy';
    case 'alignment': return 'alignment';
    default: return 'none';
  }
}

export function isCanonicalTier(raw: unknown): raw is CanonicalTier {
  return CANONICAL_TIERS.includes(String(raw ?? '').trim().toLowerCase() as CanonicalTier);
}
