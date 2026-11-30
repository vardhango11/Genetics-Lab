/**
 * src/lib/statistics/validation.ts
 *
 * Numerical concordance and error analysis utilities.
 * Evaluates GPU CUDA single-precision results against double-precision statsmodels CPU baselines.
 */

import { computeMean, computeMedian } from './descriptive';
import type { ValidationRecord } from '../data/types';

export interface NumericalErrorSummary {
  modelType: 'linear' | 'logistic' | 'combined';
  totalEvaluated: number;
  totalPassed: number;
  totalFailed: number;
  passRatePct: number;
  betaError: {
    maxAbsError: number;
    meanAbsError: number | null;
    medianAbsError: number | null;
    rmse: number;
    maxRelError: number;
  };
  seError: {
    maxAbsError: number;
    meanAbsError: number | null;
    medianAbsError: number | null;
    rmse: number;
  };
  statError: {
    maxAbsError: number;
    meanAbsError: number | null;
  };
  pValueDiff: {
    maxLogDiff: number;
    meanLogDiff: number | null;
  };
}

/**
 * Compute root mean squared error (RMSE).
 */
export function computeRMSE(errors: number[]): number {
  if (errors.length === 0) return 0;
  const meanSq = errors.reduce((acc, err) => acc + err * err, 0) / errors.length;
  return Math.sqrt(meanSq);
}

/**
 * Evaluate numerical error distributions across validation records.
 */
export function computeValidationSummary(
  records: ValidationRecord[],
  modelFilter?: 'linear' | 'logistic'
): NumericalErrorSummary {
  const filtered = modelFilter ? records.filter(r => r.model_type === modelFilter) : records;
  const count = filtered.length;

  if (count === 0) {
    return {
      modelType: modelFilter || 'combined',
      totalEvaluated: 0,
      totalPassed: 0,
      totalFailed: 0,
      passRatePct: 0,
      betaError: { maxAbsError: 0, meanAbsError: 0, medianAbsError: 0, rmse: 0, maxRelError: 0 },
      seError: { maxAbsError: 0, meanAbsError: 0, medianAbsError: 0, rmse: 0 },
      statError: { maxAbsError: 0, meanAbsError: 0 },
      pValueDiff: { maxLogDiff: 0, meanLogDiff: 0 }
    };
  }

  const passed = filtered.filter(r => r.passed).length;
  const betaAbsErrors = filtered.map(r => r.abs_beta_err);
  const betaRelErrors = filtered.map(r => r.rel_beta_err);
  const seAbsErrors = filtered.map(r => r.abs_se_err);
  const statAbsErrors = filtered.map(r => r.abs_stat_err);
  const pLogDiffs = filtered.map(r => r.p_log_diff);

  return {
    modelType: modelFilter || 'combined',
    totalEvaluated: count,
    totalPassed: passed,
    totalFailed: count - passed,
    passRatePct: (passed / count) * 100.0,
    betaError: {
      maxAbsError: Math.max(...betaAbsErrors),
      meanAbsError: computeMean(betaAbsErrors),
      medianAbsError: computeMedian(betaAbsErrors),
      rmse: computeRMSE(betaAbsErrors),
      maxRelError: Math.max(...betaRelErrors)
    },
    seError: {
      maxAbsError: Math.max(...seAbsErrors),
      meanAbsError: computeMean(seAbsErrors),
      medianAbsError: computeMedian(seAbsErrors),
      rmse: computeRMSE(seAbsErrors)
    },
    statError: {
      maxAbsError: Math.max(...statAbsErrors),
      meanAbsError: computeMean(statAbsErrors)
    },
    pValueDiff: {
      maxLogDiff: Math.max(...pLogDiffs),
      meanLogDiff: computeMean(pLogDiffs)
    }
  };
}
