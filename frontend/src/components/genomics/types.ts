/**
 * src/components/genomics/types.ts
 *
 * Shared types and data interfaces for the Genomic Explorer.
 */

export type ModelType = 'linear' | 'logistic';

export type SignificanceMethod =
  | 'bonferroni'
  | 'genome_wide'
  | 'suggestive'
  | 'fdr'
  | 'nominal'
  | 'custom';

export interface EnrichedVariant {
  variant_id: string;
  variant_index: number;
  chromosome: string;
  position: number;
  sample_count: number;
  effect_beta: number;
  standard_error: number;
  statistic: number;
  p_value: number;
  neg_log10_p: number;
  is_causal: boolean;
  // Logistic specific
  odds_ratio?: number;
  converged?: boolean;
  iterations?: number;
  status?: string;
  // Computed threshold evaluation
  is_significant: boolean;
  adjusted_p?: number;
  // Confidence intervals (95% Wald)
  ci_lower: number;
  ci_upper: number;
  or_ci_lower?: number;
  or_ci_upper?: number;
  // Planted ground truth if causal
  true_continuous_beta?: number;
  true_binary_beta?: number;
}

export interface VariantFilterState {
  search: string;
  chromosome: string; // 'all' or '1'..'22'
  significance: 'all' | 'significant' | 'non_significant';
  causalOnly: boolean;
  effectDirection: 'all' | 'positive' | 'negative';
}

export type SortField =
  | 'p_value'
  | 'neg_log10_p'
  | 'effect_beta'
  | 'abs_beta'
  | 'standard_error'
  | 'chromosome'
  | 'position'
  | 'odds_ratio';

export type SortDirection = 'asc' | 'desc';

export interface SortState {
  field: SortField;
  direction: SortDirection;
}
