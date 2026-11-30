/**
 * src/lib/transformations/qq.ts
 *
 * Quantile-Quantile (Q-Q) plot transformation for GWAS p-values.
 * Evaluates observed association statistics against the theoretical uniform null distribution U(0, 1).
 */

import { toNegLog10P } from '../data/parsers';
import { computeGenomicInflation } from '../statistics/gwas';
import type { BaseVariantResult } from '../data/types';

export interface QQPoint {
  variantId: string;
  observedNegLog10P: number;
  expectedNegLog10P: number;
  observedP: number;
  expectedP: number;
  isCausal: boolean;
}

export interface QQPlotData {
  points: QQPoint[];
  maxNegLog10P: number;
  lambdaGC: number;
  totalVariants: number;
  diagonalLine: {
    x: [number, number];
    y: [number, number];
  };
}

/**
 * Transform p-values into ordered expected vs observed -log10 quantiles.
 */
export function prepareQQPlotData(
  variants: BaseVariantResult[],
  causalIds: Set<string> = new Set()
): QQPlotData {
  const valid = variants
    .filter(v => Number.isFinite(v.p_value) && v.p_value > 0 && v.p_value <= 1.0)
    .sort((a, b) => a.p_value - b.p_value);

  const m = valid.length;
  if (m === 0) {
    return {
      points: [],
      maxNegLog10P: 0,
      lambdaGC: 1.0,
      totalVariants: 0,
      diagonalLine: { x: [0, 1], y: [0, 1] }
    };
  }

  const pValues = valid.map(v => v.p_value);
  const lambdaGC = computeGenomicInflation(pValues);

  const points: QQPoint[] = [];

  for (let rank = 1; rank <= m; rank++) {
    const v = valid[rank - 1];
    // Expected uniform quantile under null hypothesis: (rank - 0.5) / m
    const expectedP = (rank - 0.5) / m;
    const expectedNegLog10P = -Math.log10(expectedP);
    const observedNegLog10P = toNegLog10P(v.p_value);

    points.push({
      variantId: v.variant_id,
      observedNegLog10P,
      expectedNegLog10P,
      observedP: v.p_value,
      expectedP,
      isCausal: causalIds.has(v.variant_id)
    });
  }

  const maxExpected = points[0]?.expectedNegLog10P || 3.0; // rank 1 has largest expected -log10
  const maxObserved = Math.max(...points.map(p => p.observedNegLog10P), 10.0);
  const maxAxis = Math.max(maxExpected, maxObserved);

  return {
    points,
    maxNegLog10P: maxAxis,
    lambdaGC,
    totalVariants: m,
    diagonalLine: {
      x: [0, maxAxis],
      y: [0, maxAxis]
    }
  };
}
