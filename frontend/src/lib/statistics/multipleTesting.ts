/**
 * src/lib/statistics/multipleTesting.ts
 *
 * Multiple hypothesis testing correction utilities.
 * Implements Nominal threshold, Bonferroni Family-Wise Error Rate (FWER) control,
 * and Benjamini-Hochberg False Discovery Rate (FDR) control.
 */

export interface MultipleTestingVariantInput {
  variantId?: string;
  pValue: number;
  isCausal?: boolean;
}

export interface BenjaminiHochbergItem {
  variantId: string;
  originalIndex: number;
  pValue: number;
  rank: number; // 1 to M
  criticalValue: number; // (k / M) * alpha
  isSignificant: boolean;
  adjustedPValue: number; // q-value
  isCausal?: boolean;
}

export interface MultipleTestingComparisonResult {
  alpha: number;
  totalHypotheses: number;
  bonferroniThreshold: number;
  bonferroniSignificantCount: number;
  fdrEffectiveThreshold: number;
  fdrSignificantCount: number;
  fdrItems: BenjaminiHochbergItem[];
  causalSummary?: {
    totalPlanted: number;
    recoveredBonferroni: number;
    recoveredFdr: number;
  };
}

/**
 * Compute Bonferroni threshold value: α / M.
 */
export function computeBonferroniThresholdValue(alpha: number, totalHypotheses: number): number {
  if (totalHypotheses <= 0) return alpha;
  return alpha / totalHypotheses;
}

/**
 * Compute Bonferroni adjusted p-values: min(1.0, p * M).
 */
export function computeBonferroniAdjustedPValues(pValues: number[]): number[] {
  const m = pValues.length;
  return pValues.map((p) => Math.min(1.0, p * m));
}

/**
 * Execute Benjamini-Hochberg FDR procedure.
 *
 * Procedure:
 * 1. Sort M p-values in ascending order: p_(1) <= p_(2) <= ... <= p_(M).
 * 2. Determine critical threshold line: (k / M) * alpha for k = 1..M.
 * 3. Find k_max = max { k : p_(k) <= (k / M) * alpha }.
 * 4. Declare all hypotheses with k <= k_max as discoveries.
 * 5. Compute step-up adjusted q-values:
 *    q_(k) = min_{j >= k} ( min(1.0, (M / j) * p_(j)) )
 */
export function runBenjaminiHochberg(
  inputs: MultipleTestingVariantInput[] | number[],
  alpha = 0.05
): MultipleTestingComparisonResult {
  const normalizedInputs: MultipleTestingVariantInput[] = inputs.map((item, idx) => {
    if (typeof item === 'number') {
      return { variantId: `var_${idx + 1}`, pValue: item };
    }
    return {
      variantId: item.variantId || `var_${idx + 1}`,
      pValue: item.pValue,
      isCausal: item.isCausal,
    };
  });

  const m = normalizedInputs.length;
  if (m === 0) {
    return {
      alpha,
      totalHypotheses: 0,
      bonferroniThreshold: alpha,
      bonferroniSignificantCount: 0,
      fdrEffectiveThreshold: 0,
      fdrSignificantCount: 0,
      fdrItems: [],
    };
  }

  const bonferroniThreshold = computeBonferroniThresholdValue(alpha, m);

  // Pair with original index and sort by p-value ascending
  const indexed = normalizedInputs.map((item, originalIndex) => ({
    ...item,
    originalIndex,
  }));

  indexed.sort((a, b) => a.pValue - b.pValue);

  // Find k_max for Benjamini-Hochberg step-up procedure
  let kMax = 0;
  for (let k = 1; k <= m; k++) {
    const criticalVal = (k / m) * alpha;
    if (indexed[k - 1].pValue <= criticalVal) {
      kMax = k;
    }
  }

  // Compute step-up q-values (enforcing monotonicity from back to front)
  const qValues = new Array<number>(m);
  let minTail = 1.0;
  for (let k = m; k >= 1; k--) {
    const unadjustedQ = Math.min(1.0, (m / k) * indexed[k - 1].pValue);
    minTail = Math.min(minTail, unadjustedQ);
    qValues[k - 1] = minTail;
  }

  // Construct items
  let bonferroniCount = 0;
  let causalPlanted = 0;
  let causalBonf = 0;
  let causalFdr = 0;

  const fdrItems: BenjaminiHochbergItem[] = indexed.map((item, idx) => {
    const rank = idx + 1;
    const criticalValue = (rank / m) * alpha;
    const isSignificant = rank <= kMax;
    const isBonfSig = item.pValue <= bonferroniThreshold;

    if (isBonfSig) bonferroniCount++;
    if (item.isCausal) {
      causalPlanted++;
      if (isBonfSig) causalBonf++;
      if (isSignificant) causalFdr++;
    }

    return {
      variantId: item.variantId || 'unknown',
      originalIndex: item.originalIndex,
      pValue: item.pValue,
      rank,
      criticalValue,
      isSignificant,
      adjustedPValue: qValues[idx],
      isCausal: item.isCausal,
    };
  });

  const fdrEffectiveThreshold = kMax > 0 ? (kMax / m) * alpha : 0;

  return {
    alpha,
    totalHypotheses: m,
    bonferroniThreshold,
    bonferroniSignificantCount: bonferroniCount,
    fdrEffectiveThreshold,
    fdrSignificantCount: kMax,
    fdrItems,
    causalSummary:
      causalPlanted > 0
        ? {
            totalPlanted: causalPlanted,
            recoveredBonferroni: causalBonf,
            recoveredFdr: causalFdr,
          }
        : undefined,
  };
}
