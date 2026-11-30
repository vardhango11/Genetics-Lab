/**
 * src/lib/statistics/concordance.ts
 *
 * Comprehensive numerical concordance verification and tolerance evaluation.
 * Evaluates GPU CUDA single-precision execution vs double-precision Statsmodels CPU reference models.
 */

import type { ValidationRecord } from '../data/types';
import { computeMean, computeMedian } from './descriptive';
import { computeRMSE } from './validation';

export interface ValidationTolerances {
  betaAbsTol: number;
  betaRelTol: number;
  seAbsTol: number;
  seRelTol: number;
  statAbsTol: number;
  pvalLogTol: number;
  orRelTol?: number;
}

export const DEFAULT_LINEAR_TOLERANCES: ValidationTolerances = {
  betaAbsTol: 1e-4,
  betaRelTol: 1e-4,
  seAbsTol: 1e-4,
  seRelTol: 1e-4,
  statAbsTol: 1e-3,
  pvalLogTol: 0.05,
};

export const DEFAULT_LOGISTIC_TOLERANCES: ValidationTolerances = {
  betaAbsTol: 1e-3,
  betaRelTol: 1e-3,
  seAbsTol: 1e-3,
  seRelTol: 1e-3,
  statAbsTol: 1e-2,
  pvalLogTol: 0.10,
  orRelTol: 1e-3,
};

export interface EvaluationDetail {
  passed: boolean;
  reasons: string[];
  reasonsString: string;
  isStatusOk: boolean;
  isBetaOk: boolean;
  isSeOk: boolean;
  isStatOk: boolean;
  isPvalOk: boolean;
  isOrOk: boolean;
}

/**
 * Re-evaluates a validation record against either default or user-customized tolerances.
 */
export function evaluateValidationRecord(
  record: ValidationRecord,
  customTolerances?: Partial<ValidationTolerances>
): EvaluationDetail {
  const baseTolerances =
    record.model_type === 'linear' ? DEFAULT_LINEAR_TOLERANCES : DEFAULT_LOGISTIC_TOLERANCES;

  const tol: ValidationTolerances = {
    ...baseTolerances,
    ...(customTolerances || {}),
  };

  const reasons: string[] = [];
  let isStatusOk = true;
  let isBetaOk = true;
  let isSeOk = true;
  let isStatOk = true;
  let isPvalOk = true;
  let isOrOk = true;

  // 1. Status Concordance
  if (record.gpu_status !== record.ref_status) {
    isStatusOk = false;
    reasons.push(`Status mismatch (GPU=${record.gpu_status}, CPU=${record.ref_status})`);
  }

  // If status is OK, evaluate numerical tolerances
  if (record.gpu_status === 'OK' && record.ref_status === 'OK') {
    // 2. Beta Concordance: Fails only if BOTH absolute and relative errors exceed tolerance
    if (record.abs_beta_err > tol.betaAbsTol && record.rel_beta_err > tol.betaRelTol) {
      isBetaOk = false;
      reasons.push(
        `Beta error: abs ${record.abs_beta_err.toExponential(2)} > ${tol.betaAbsTol.toExponential(2)} & rel ${record.rel_beta_err.toExponential(2)} > ${tol.betaRelTol.toExponential(2)}`
      );
    }

    // 3. SE Concordance: Fails only if BOTH absolute and relative errors exceed tolerance
    if (record.abs_se_err > tol.seAbsTol && record.rel_se_err > tol.seRelTol) {
      isSeOk = false;
      reasons.push(
        `SE error: abs ${record.abs_se_err.toExponential(2)} > ${tol.seAbsTol.toExponential(2)} & rel ${record.rel_se_err.toExponential(2)} > ${tol.seRelTol.toExponential(2)}`
      );
    }

    // 4. Test Statistic Concordance
    if (record.abs_stat_err > tol.statAbsTol) {
      isStatOk = false;
      reasons.push(
        `Statistic error: abs ${record.abs_stat_err.toExponential(2)} > ${tol.statAbsTol.toExponential(2)}`
      );
    }

    // 5. P-value Log Divergence
    if (record.p_log_diff > tol.pvalLogTol) {
      isPvalOk = false;
      reasons.push(
        `P-value log diff: ${record.p_log_diff.toFixed(3)} > ${tol.pvalLogTol.toFixed(3)}`
      );
    }

    // 6. Odds Ratio (Logistic only)
    if (
      record.model_type === 'logistic' &&
      tol.orRelTol !== undefined &&
      record.gpu_or !== null &&
      record.ref_or !== null &&
      record.ref_or > 0
    ) {
      const relOrErr = Math.abs(record.gpu_or - record.ref_or) / record.ref_or;
      if (relOrErr > tol.orRelTol) {
        isOrOk = false;
        reasons.push(
          `Odds ratio error: rel ${relOrErr.toExponential(2)} > ${tol.orRelTol.toExponential(2)}`
        );
      }
    }
  }

  const passed = isStatusOk && isBetaOk && isSeOk && isStatOk && isPvalOk && isOrOk;

  return {
    passed,
    reasons,
    reasonsString: reasons.length > 0 ? reasons.join('; ') : 'OK',
    isStatusOk,
    isBetaOk,
    isSeOk,
    isStatOk,
    isPvalOk,
    isOrOk,
  };
}

export interface ConcordanceDetailedStats {
  count: number;
  passedCount: number;
  failedCount: number;
  passRate: number;
  uniqueVariantCount: number;
  causalCount: number;
  nonCausalCount: number;
  beta: {
    maxAbs: number;
    meanAbs: number | null;
    medianAbs: number | null;
    rmse: number;
    maxRel: number;
    meanRel: number | null;
  };
  se: {
    maxAbs: number;
    meanAbs: number | null;
    medianAbs: number | null;
    rmse: number;
    maxRel: number;
    meanRel: number | null;
  };
  stat: {
    maxAbs: number;
    meanAbs: number | null;
    medianAbs: number | null;
    rmse: number;
  };
  pLogDiff: {
    max: number;
    mean: number | null;
    median: number | null;
  };
}

/**
 * Compute exhaustive descriptive concordance statistics for validation records.
 */
export function computeExhaustiveConcordance(
  records: ValidationRecord[],
  evaluatedDetails?: Map<ValidationRecord, EvaluationDetail>
): ConcordanceDetailedStats {
  const count = records.length;
  if (count === 0) {
    return {
      count: 0,
      passedCount: 0,
      failedCount: 0,
      passRate: 0,
      uniqueVariantCount: 0,
      causalCount: 0,
      nonCausalCount: 0,
      beta: { maxAbs: 0, meanAbs: null, medianAbs: null, rmse: 0, maxRel: 0, meanRel: null },
      se: { maxAbs: 0, meanAbs: null, medianAbs: null, rmse: 0, maxRel: 0, meanRel: null },
      stat: { maxAbs: 0, meanAbs: null, medianAbs: null, rmse: 0 },
      pLogDiff: { max: 0, mean: null, median: null },
    };
  }

  const uniqueVariants = new Set(records.map((r) => r.variant_id)).size;
  const causalCount = records.filter((r) => r.is_causal).length;
  const nonCausalCount = count - causalCount;

  let passedCount = 0;
  for (const r of records) {
    if (evaluatedDetails) {
      if (evaluatedDetails.get(r)?.passed) passedCount++;
    } else {
      if (r.passed) passedCount++;
    }
  }

  const betaAbs = records.map((r) => r.abs_beta_err);
  const betaRel = records.map((r) => r.rel_beta_err);
  const seAbs = records.map((r) => r.abs_se_err);
  const seRel = records.map((r) => r.rel_se_err);
  const statAbs = records.map((r) => r.abs_stat_err);
  const pLog = records.map((r) => r.p_log_diff);

  return {
    count,
    passedCount,
    failedCount: count - passedCount,
    passRate: (passedCount / count) * 100.0,
    uniqueVariantCount: uniqueVariants,
    causalCount,
    nonCausalCount,
    beta: {
      maxAbs: Math.max(...betaAbs),
      meanAbs: computeMean(betaAbs),
      medianAbs: computeMedian(betaAbs),
      rmse: computeRMSE(betaAbs),
      maxRel: Math.max(...betaRel),
      meanRel: computeMean(betaRel),
    },
    se: {
      maxAbs: Math.max(...seAbs),
      meanAbs: computeMean(seAbs),
      medianAbs: computeMedian(seAbs),
      rmse: computeRMSE(seAbs),
      maxRel: Math.max(...seRel),
      meanRel: computeMean(seRel),
    },
    stat: {
      maxAbs: Math.max(...statAbs),
      meanAbs: computeMean(statAbs),
      medianAbs: computeMedian(statAbs),
      rmse: computeRMSE(statAbs),
    },
    pLogDiff: {
      max: Math.max(...pLog),
      mean: computeMean(pLog),
      median: computeMedian(pLog),
    },
  };
}

/**
 * Returns records sorted by absolute error in descending or ascending order.
 */
export function sortRecordsByError(
  records: ValidationRecord[],
  metric: 'abs_beta_err' | 'rel_beta_err' | 'abs_se_err' | 'abs_stat_err' | 'p_log_diff' = 'abs_beta_err',
  ascending = false
): ValidationRecord[] {
  return [...records].sort((a, b) => {
    const valA = a[metric];
    const valB = b[metric];
    return ascending ? valA - valB : valB - valA;
  });
}
