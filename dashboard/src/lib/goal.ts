// The project's quality bar (AGENTS.md "The Goal"): a build is good enough when its KLD vs the
// full model is no worse than OBLITERATED-Q8_0's own, measured on the same backend. Same top-p is
// shown beside it as a secondary readout; the old Same top-p bar was retired
// 2026-12-06 because BF16 itself scores only 95.21% against Q8_0.

/** Highest mean KLD that still meets the bar (BF16 vs Q8_0 measured 0.0249 on the pinned gate). */
export const QUALITY_KLD_BAR = 0.025;

/** BF16 vs Q8_0 on the pinned gate, for context next to the bar. */
export const BF16_VS_Q8_SAME_TOP_P = 95.21;

export const QUALITY_BAR_LABEL = `KLD ≤ ${QUALITY_KLD_BAR}`;

interface KldPoint {
  kld: number;
  isReference?: boolean;
}

/** A measured candidate (KLD > 0; 0 means no KLD was recorded) at or under the bar. */
export function meetsQualityBar(pt: KldPoint): boolean {
  return !pt.isReference && pt.kld > 0 && pt.kld <= QUALITY_KLD_BAR;
}

/** Candidate closest to the full model: lowest measured KLD, references excluded. */
export function bestByKld<T extends KldPoint>(points: readonly T[]): T | null {
  return points
    .filter((p) => !p.isReference && p.kld > 0)
    .reduce<T | null>((best, cur) => (!best || cur.kld < best.kld ? cur : best), null);
}

/** 0–100 progress toward the bar (100 = met), for the all-metrics chart. */
export function qualityBarPct(kld: number | null): number | null {
  if (kld === null || !(kld > 0)) return null;
  return Math.min(100, Math.round((QUALITY_KLD_BAR / kld) * 100));
}
