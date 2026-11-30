/**
 * src/lib/statistics/gwas.ts
 *
 * Genomic association statistical utilities:
 * - Bonferroni and Benjamini-Hochberg (FDR) corrections
 * - Genomic inflation factor (lambda_GC) calculation via inverse chi-square / normal CDF
 * - Odds ratio and confidence interval transformations
 * - Variant ranking and significance filtering
 */

import { computeMedian } from './descriptive';
import { toNegLog10P } from '../data/parsers';
import type { BaseVariantResult } from '../data/types';

/**
 * High-precision rational approximation of the inverse standard normal CDF (probit).
 * Peter J. Acklam's algorithm (accuracy to within 1.15e-9).
 */
export function inverseNormalCDF(p: number): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;

  // Coefficients in rational approximations
  const a = [
    -3.969683028665376e1,
     2.209460984245205e2,
    -2.759285104469687e2,
     1.383577518672690e2,
    -3.066479806614716e1,
     2.506628277459239e0
  ];

  const b = [
    -5.447609879822406e1,
     1.615858368580409e2,
    -1.556989798598866e2,
     6.680131188771972e1,
    -1.328068155288572e1
  ];

  const c = [
    -7.784894002430293e-3,
    -3.223964580411365e-1,
    -2.400758277161838e0,
    -2.549732539343734e0,
     4.374664141464968e0,
     2.938163982698783e0
  ];

  const d = [
     7.784695709041462e-3,
     3.224671290700398e-1,
     2.445134137142996e0,
     3.754408661907416e0
  ];

  const pLow = 0.02425;
  const pHigh = 1 - pLow;

  if (p < pLow) {
    // Rational approximation for lower region
    const q = Math.sqrt(-2 * Math.log(p));
    return (
      (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    );
  } else if (p <= pHigh) {
    // Rational approximation for central region
    const q = p - 0.5;
    const r = q * q;
    return (
      (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
      (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    );
  } else {
    // Rational approximation for upper region
    const q = Math.sqrt(-2 * Math.log(1 - p));
    return -(
      (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    );
  }
}

/**
 * Calculate Bonferroni genome-wide significance threshold.
 * Standard alpha = 0.05.
 * Returns { thresholdP: 0.05 / M, negLog10Threshold: -log10(0.05 / M) }
 */
export function computeBonferroniThreshold(
  totalVariants: number,
  alpha = 0.05
): { thresholdP: number; negLog10Threshold: number } {
  if (totalVariants <= 0) {
    return { thresholdP: alpha, negLog10Threshold: -Math.log10(alpha) };
  }
  const thresholdP = alpha / totalVariants;
  return {
    thresholdP,
    negLog10Threshold: toNegLog10P(thresholdP)
  };
}

/**
 * Benjamini-Hochberg False Discovery Rate (FDR) multiple-testing correction.
 * Controls the expected proportion of false positives among rejected hypotheses.
 */
export function computeBenjaminiHochberg(
  pValues: number[],
  fdr = 0.05
): { adjustedPValues: number[]; isSignificant: boolean[] } {
  const m = pValues.length;
  if (m === 0) return { adjustedPValues: [], isSignificant: [] };

  // Create indexed list
  const indexed = pValues.map((p, idx) => ({ p, idx }));
  indexed.sort((a, b) => a.p - b.p);

  // Compute BH adjusted p-values from smallest to largest
  const rawAdjusted = new Array<number>(m);
  for (let rank = 1; rank <= m; rank++) {
    const p = indexed[rank - 1].p;
    rawAdjusted[rank - 1] = Math.min(1.0, (p * m) / rank);
  }

  // Enforce monotonicity from right to left (p_adj[i] = min(p_adj[i], p_adj[i+1]))
  for (let i = m - 2; i >= 0; i--) {
    if (rawAdjusted[i] > rawAdjusted[i + 1]) {
      rawAdjusted[i] = rawAdjusted[i + 1];
    }
  }

  // Restore original ordering
  const adjustedPValues = new Array<number>(m);
  const isSignificant = new Array<boolean>(m);

  for (let rank = 1; rank <= m; rank++) {
    const originalIndex = indexed[rank - 1].idx;
    const adj = rawAdjusted[rank - 1];
    adjustedPValues[originalIndex] = adj;
    isSignificant[originalIndex] = adj <= fdr;
  }

  return { adjustedPValues, isSignificant };
}

/**
 * Calculate the Genomic Inflation Factor (lambda_GC).
 * Formula: lambda_GC = median(chi_square_observed) / median(chi_square_1df)
 * Where median(chi_square_1df) = (invNorm(0.75))^2 ≈ 0.454936423
 */
export function computeGenomicInflation(pValues: number[]): number {
  const validP = pValues.filter(p => Number.isFinite(p) && p > 0 && p <= 1.0);
  if (validP.length === 0) return 1.0;

  // Convert two-sided p-values to 1-df chi-square test statistics: chi2 = [invNorm(1 - p/2)]^2
  const chiSquares = validP.map(p => {
    // Avoid extreme boundary conditions
    const safeP = Math.max(1e-300, Math.min(p, 1 - 1e-16));
    const z = inverseNormalCDF(1.0 - safeP / 2.0);
    return z * z;
  });

  const expectedMedianChiSquare = 0.45493642311957;
  const medianChiSquare = computeMedian(chiSquares) ?? expectedMedianChiSquare;

  return medianChiSquare / expectedMedianChiSquare;
}

/**
 * Calculate Odds Ratio from logistic regression effect estimate (log-odds beta).
 * OR = exp(beta)
 */
export function computeOddsRatio(beta: number): number {
  return Math.exp(beta);
}

/**
 * Calculate asymptotic Wald confidence intervals for effect estimate.
 * Standard 95% confidence interval: beta ± 1.95996 * SE
 */
export function computeConfidenceInterval(
  beta: number,
  se: number,
  confidenceLevel = 0.95
): { lower: number; upper: number } {
  const alpha = 1.0 - confidenceLevel;
  const z = inverseNormalCDF(1.0 - alpha / 2.0);
  return {
    lower: beta - z * se,
    upper: beta + z * se
  };
}

/**
 * Calculate 95% Confidence Interval for Odds Ratio.
 * CI = [exp(beta - 1.96*SE), exp(beta + 1.96*SE)]
 */
export function computeOddsRatioCI(
  beta: number,
  se: number,
  confidenceLevel = 0.95
): { or: number; lower: number; upper: number } {
  const ci = computeConfidenceInterval(beta, se, confidenceLevel);
  return {
    or: Math.exp(beta),
    lower: Math.exp(ci.lower),
    upper: Math.exp(ci.upper)
  };
}

/**
 * Filter and sort variants by ascending p-value.
 */
export function rankVariantsByPValue<T extends BaseVariantResult>(variants: T[]): T[] {
  return [...variants].sort((a, b) => {
    if (a.p_value === b.p_value) {
      return a.position - b.position;
    }
    return a.p_value - b.p_value;
  });
}

/**
 * Group variant counts by chromosome.
 */
export function getChromosomeVariantCounts(
  variants: BaseVariantResult[]
): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const v of variants) {
    counts[v.chromosome] = (counts[v.chromosome] || 0) + 1;
  }
  return counts;
}
