/**
 * src/lib/statistics/confidenceInterval.ts
 *
 * Normal-approximation Wald confidence intervals for effect sizes (β)
 * and logistic odds ratios (OR = exp(β)).
 */

import { standardNormalQuantile } from './distributions';

export type ConfidenceLevel = 0.90 | 0.95 | 0.99;

export interface WaldIntervalResult {
  beta: number;
  se: number;
  confidenceLevel: number;
  alpha: number;
  zCritical: number;
  betaLower: number;
  betaUpper: number;
  marginOfError: number;
  isSignificantAtLevel: boolean; // Does CI exclude 0?
  // Logistic specific
  oddsRatio?: number;
  oddsRatioLower?: number;
  oddsRatioUpper?: number;
  orExcludesOne?: boolean; // Does OR CI exclude 1.0?
}

/**
 * Get critical z-score for a two-sided confidence level (e.g. 0.95 -> 1.96).
 */
export function getCriticalZ(confidenceLevel: number): number {
  const alpha = 1.0 - confidenceLevel;
  return standardNormalQuantile(1.0 - alpha / 2.0);
}

/**
 * Compute normal-approximation Wald confidence interval for regression coefficient β.
 *
 * Formula:
 * CI = [β - z * SE, β + z * SE]
 * For logistic models:
 * OR = exp(β)
 * CI_OR = [exp(β - z * SE), exp(β + z * SE)]
 */
export function computeWaldInterval(
  beta: number,
  se: number,
  confidenceLevel: number = 0.95,
  isLogistic = false
): WaldIntervalResult {
  if (se < 0 || !Number.isFinite(beta) || !Number.isFinite(se)) {
    return {
      beta,
      se,
      confidenceLevel,
      alpha: 1 - confidenceLevel,
      zCritical: NaN,
      betaLower: NaN,
      betaUpper: NaN,
      marginOfError: NaN,
      isSignificantAtLevel: false,
    };
  }

  const alpha = 1.0 - confidenceLevel;
  const zCritical = getCriticalZ(confidenceLevel);
  const marginOfError = zCritical * se;

  const betaLower = beta - marginOfError;
  const betaUpper = beta + marginOfError;
  const isSignificantAtLevel = betaLower > 0 || betaUpper < 0;

  const result: WaldIntervalResult = {
    beta,
    se,
    confidenceLevel,
    alpha,
    zCritical,
    betaLower,
    betaUpper,
    marginOfError,
    isSignificantAtLevel,
  };

  if (isLogistic) {
    const oddsRatio = Math.exp(beta);
    const oddsRatioLower = Math.exp(betaLower);
    const oddsRatioUpper = Math.exp(betaUpper);
    const orExcludesOne = oddsRatioLower > 1.0 || oddsRatioUpper < 1.0;

    result.oddsRatio = oddsRatio;
    result.oddsRatioLower = oddsRatioLower;
    result.oddsRatioUpper = oddsRatioUpper;
    result.orExcludesOne = orExcludesOne;
  }

  return result;
}
