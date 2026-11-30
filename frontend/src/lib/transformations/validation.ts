/**
 * src/lib/transformations/validation.ts
 *
 * Data transformations for numerical concordance charts.
 * Compares GPU results against statsmodels CPU reference baselines.
 */

import type { ValidationRecord } from '../data/types';
import { computeValidationSummary } from '../statistics/validation';

export interface ValidationPlotData {
  summary: ReturnType<typeof computeValidationSummary>;
  linearComparison: {
    variantIds: string[];
    gpuBeta: number[];
    refBeta: number[];
    absBetaErr: number[];
    absSeErr: number[];
    isCausal: boolean[];
  };
  logisticComparison: {
    variantIds: string[];
    gpuBeta: number[];
    refBeta: number[];
    absBetaErr: number[];
    absSeErr: number[];
    isCausal: boolean[];
  };
  toleranceLine: {
    threshold: number;
    label: string;
  };
}

/**
 * Transform validation records into scatter comparison and error distribution series.
 */
export function prepareValidationPlotData(
  records: ValidationRecord[]
): ValidationPlotData {
  const summary = computeValidationSummary(records);

  const linear = records.filter(r => r.model_type === 'linear');
  const logistic = records.filter(r => r.model_type === 'logistic');

  return {
    summary,
    linearComparison: {
      variantIds: linear.map(r => r.variant_id),
      gpuBeta: linear.map(r => r.gpu_beta),
      refBeta: linear.map(r => r.ref_beta),
      absBetaErr: linear.map(r => r.abs_beta_err),
      absSeErr: linear.map(r => r.abs_se_err),
      isCausal: linear.map(r => r.is_causal)
    },
    logisticComparison: {
      variantIds: logistic.map(r => r.variant_id),
      gpuBeta: logistic.map(r => r.gpu_beta),
      refBeta: logistic.map(r => r.ref_beta),
      absBetaErr: logistic.map(r => r.abs_beta_err),
      absSeErr: logistic.map(r => r.abs_se_err),
      isCausal: logistic.map(r => r.is_causal)
    },
    toleranceLine: {
      threshold: 1e-4,
      label: 'Concordance Tolerance (1.0e-04)'
    }
  };
}
