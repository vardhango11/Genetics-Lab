/**
 * src/lib/data/types.ts
 *
 * Strongly typed scientific data contracts for Genetic Lab.
 * Reconciled against actual experimental artifacts produced on NVIDIA RTX 2000 Ada.
 */

export type DataClassification =
  | 'measured'
  | 'calculated'
  | 'metadata'
  | 'simulation_ground_truth'
  | 'estimated'
  | 'educational_demonstration'
  | 'unavailable';

export type ExperimentalContext =
  | 'laboratory_execution'
  | 'laboratory_summary'
  | 'development_prototype'
  | 'experimental_plan'
  | 'runtime_configuration'
  | 'simulation_ground_truth';

// ============================================================================
// 1. Data Provenance & Catalog
// ============================================================================

export interface DataCatalogEntry {
  path: string;
  sha256: string;
  size_bytes: number;
  record_count: number;
  classification: DataClassification;
  context: ExperimentalContext;
  description: string;
  measurement_units: string;
  schema: string[];
}

export interface DataCatalog {
  catalog_version: string;
  created_at: string;
  platform: string;
  device_tested: string;
  total_files: number;
  files: DataCatalogEntry[];
}

// ============================================================================
// 2. GWAS Association Results
// ============================================================================

export interface BaseVariantResult {
  variant_id: string;            // e.g. "rs00000001"
  variant_index: number;         // 0-based integer
  chromosome: string;           // "1" to "22"
  position: number;             // Base-pair coordinate
  sample_count: number;         // 2048 for laboratory evaluated cohort
  effect_beta: number;          // Regression effect estimate
  standard_error: number;       // Analytical standard error
  statistic: number;            // Test statistic (t-stat or z-stat)
  p_value: number;              // Association p-value (raw float)
  neg_log10_p: number;          // Calculated -log10(p) with documented floor
  status: string;               // e.g. "OK"
}

export interface LinearVariantResult extends BaseVariantResult {
  model_type: 'linear';
}

export interface LogisticVariantResult extends BaseVariantResult {
  model_type: 'logistic';
  odds_ratio: number;           // exp(beta)
  converged: boolean;           // True if IRLS converged within max_iter
  iterations: number;           // Newton-Raphson iteration count
}

export type GWASVariantResult = LinearVariantResult | LogisticVariantResult;

export interface RankedTopAssociation {
  rank: number;
  variant_id: string;
  variant_index: number;
  chromosome: string;
  position: number;
  effect_beta: number;
  standard_error: number;
  statistic: number;
  p_value: number;
  neg_log10_p: number;
  is_causal: boolean;
  odds_ratio?: number;
  converged?: boolean;
  iterations?: number;
}

// ============================================================================
// 3. Genomic Metadata & Quality Control
// ============================================================================

export interface VariantMetadata {
  variant_id: string;
  chromosome: string;
  position: number;
  ref: string;
  alt: string;
  maf_target: number;
}

export interface CausalVariant {
  variant_id: string;
  variant_index: number;
  continuous_effect: number;   // Planted beta for linear phenotype
  binary_effect: number;       // Planted beta for logistic phenotype
}

export interface VariantQC {
  variant_id: string;
  variant_index: number;
  chromosome: string;
  position: number;
  call_rate: number;
  alt_allele_frequency: number;
  maf: number;
  mac: number;
  genotype_variance: number;
  passed_qc: boolean;
  rejection_reasons: string;
  missing_count: number;
  imputed_count: number;
  is_causal: boolean;
}

// ============================================================================
// 4. Performance Benchmarks
// ============================================================================

export interface BenchmarkRun {
  timestamp_utc: string;
  run_id: string;
  repetition_index: number;
  is_warmup: boolean;
  dataset_tier: string;          // "10mb", "100mb", "250mb", "1gb"
  dataset_id: string;            // "synthetic_n2048_m1221_s42"
  model: 'linear' | 'logistic';
  sample_count: number;
  covariate_count: number;
  original_variants: number;
  analyzed_variants: number;
  genotype_bytes: number;
  analyzed_genotype_bytes: number;
  chunk_size: number;
  gpu_name: string;
  cuda_runtime_version: string;
  total_wall_ms: number;
  initialization_wall_ms: number;
  gpu_precomputation_ms: number | null;
  gpu_regression_ms: number;     // CUDA kernel execution time
  h2d_ms: number;
  d2h_ms: number;
  observed_peak_vram_bytes: number;
  vram_measurement_scope: string;
  gpu_utilization_mean_pct: number | null;
  variants_per_sec_wall: number;
  variants_per_sec_kernel: number;
  observations_per_sec_wall: number;
  observations_per_sec_kernel: number;
  successful_variants: number;
  failed_variants: number;
  validation_status: string;
  benchmark_status: string;
  benchmark_accepted: boolean;
  metrics_file: string;
  log_file: string;
}

export interface TierRepeatedSummary {
  tier: string;
  samples_n: number;
  variants_m: number;
  raw_size_mb: number;
  reps_count: number;
  linear_kernel_mean_ms: number;
  linear_kernel_std_ms: number;
  linear_kernel_min_ms: number;
  linear_kernel_max_ms: number;
  linear_wall_mean_ms: number;
  linear_wall_std_ms: number;
  linear_throughput_vps: number;
  logistic_kernel_mean_ms: number;
  logistic_kernel_std_ms: number;
  logistic_kernel_min_ms: number;
  logistic_kernel_max_ms: number;
  logistic_wall_mean_ms: number;
  logistic_wall_std_ms: number;
  logistic_throughput_vps: number;
  peak_vram_mib: number;
}

export interface CohortScalingSummary {
  config_id: string;
  samples_n: number;
  variants_m: number;
  genotype_size_gb: number;
  linear_wall_s: number;
  linear_kernel_ms: number;
  linear_throughput_vps: number;
  logistic_wall_s: number;
  logistic_kernel_ms: number;
  logistic_throughput_vps: number;
  peak_vram_mib: number;
  concordance_passed: string;
}

export interface VariantScalingSummary {
  config_id: string;
  samples_n: number;
  variants_m: number;
  genotype_size_gb: number;
  linear_wall_s: number;
  linear_kernel_ms: number;
  linear_throughput_vps: number;
  logistic_wall_s: number;
  logistic_kernel_ms: number;
  logistic_throughput_vps: number;
  peak_vram_mib: number;
  concordance_passed: string;
}

export interface LargeScaleTierSummary {
  tier: string;
  samples_n: number;
  variants_m: number;
  genotype_size_gb: number;
  linear_wall_s: number;
  linear_kernel_s: number;
  linear_throughput_vps: number;
  logistic_wall_s: number;
  logistic_kernel_s: number;
  logistic_throughput_vps: number;
  peak_vram_mib: number;
  concordance_passed: string;
}

export interface DeviceInfo {
  name: string;
  form_factor: string;
  compute_capability: string;
  vram_total_mib: number;
  vram_type: string;
  cuda_version: string;
  driver_version: string;
  os: string;
  host_ram_gib: number;
  host_cpu?: string;
  ecc_mode?: string;
  confidential_computing?: string;
  compiler_toolkit?: string;
}

export interface ConsolidatedRuntimeRun {
  tier: string;
  model: 'linear' | 'logistic';
  samples: number;
  variants: number;
  retained_variants: number;
  genotype_bytes: number;
  chunk_size: number;
  repetitions: number;
  wall_s_mean: number;
  wall_s_median: number;
  wall_s_std: number;
  wall_s_min: number;
  wall_s_max: number;
  kernel_ms_mean: number;
  kernel_ms_median: number;
  kernel_ms_std: number;
  kernel_ms_min: number;
  kernel_ms_max: number;
  scan_ms_mean: number | null;
  classification: string;
  evidence_source: string;
}

export interface ConsolidatedThroughputRun {
  tier: string;
  model: 'linear' | 'logistic';
  samples: number;
  analyzed_variants: number;
  repetitions: number;
  kernel_v_s_mean: number;
  kernel_v_s_std: number;
  wall_v_s_mean: number;
  wall_v_s_std: number;
  kernel_obs_s_mean: number;
  wall_obs_s_mean: number;
  calculation_method: string;
  classification: string;
  evidence_source: string;
}

export interface ConsolidatedMemoryRun {
  tier: string;
  model: 'linear' | 'logistic';
  samples: number;
  analyzed_variants: number;
  vram_mib_mean: number | null;
  vram_mib_max: number | null;
  vram_measurement_scope: 'device_wide' | 'process_specific' | 'unavailable';
  classification: string;
  evidence_source: string;
}

export interface DatasetScalingRun {
  tier: string;
  model: 'linear' | 'logistic';
  genotype_bytes: number;
  samples: number;
  original_variants: number;
  retained_analyzed_variants: number;
  chunk_size: number;
  measured_repetitions: number;
  mean_program_runtime_s: number;
  program_runtime_std_s: number;
  mean_kernel_runtime_ms: number;
  kernel_runtime_std_ms: number;
  mean_streaming_scan_ms: number | null;
  kernel_throughput_v_s: number;
  program_throughput_v_s: number;
  observed_gpu_memory_mib: number | null;
  memory_measurement_scope: 'device_wide' | 'process_specific' | 'unavailable';
  numerical_concordance_status: string;
  classification: string;
  evidence_source: string;
}

export interface ScalingSummaryAllTiers {
  device: DeviceInfo;
  four_tier_repeated_benchmarks: TierRepeatedSummary[];
  experiment_a_cohort_scaling: CohortScalingSummary[];
  experiment_b_variant_scaling: VariantScalingSummary[];
  large_scale_scaling: LargeScaleTierSummary[];
  nine_tier_fixed_cohort_scaling?: DatasetScalingRun[];
}

// ============================================================================
// 5. GPU Hardware Telemetry
// ============================================================================

export interface MetricDistribution {
  min: number | null;
  median: number | null;
  mean: number | null;
  max: number;
  notes?: string;
  throttling_threshold_celsius?: number;
  thermal_headroom_celsius?: number;
  hardware_tdp_limit_watts?: number;
  vram_total_mib?: number;
  free_headroom_pct?: number;
  memory_leak_detected?: boolean;
}

export interface WorkloadStep {
  id: number;
  workload_name: string;
  wall_time_s: number;
  kernel_time_ms: number;
  throughput_vps: number;
  dataset_size_gb: number;
  variants: number;
  samples: number;
}

export interface SustainedTelemetrySummary {
  experiment_name: string;
  protocol: string;
  target_duration_s: number;
  actual_duration_s: number;
  actual_duration_min: number;
  total_workloads_executed: number;
  total_variants_processed: number;
  total_observations_evaluated: number;
  timeseries_data_status: {
    timeseries_file_available: boolean;
    original_timeseries_path: string;
    reason_unavailable: string;
    samples_recorded_during_run: number;
    sampling_interval_s: number;
  };
  aggregate_hardware_telemetry: {
    gpu_name: string;
    gpu_utilization_pct: MetricDistribution;
    gpu_temperature_celsius: MetricDistribution;
    gpu_power_draw_watts: MetricDistribution;
    gpu_graphics_clock_mhz: {
      baseline: number;
      peak_min: number;
      peak_max: number;
      notes: string;
    };
    gpu_vram_allocation_mib: MetricDistribution;
    execution_health: {
      workload_failures: number;
      workload_success_rate_pct: number;
      zero_throttling_verified_by_log: boolean;
      zero_memory_leak_verified_by_log: boolean;
    };
  };
  workload_execution_sequence: WorkloadStep[];
}

// ============================================================================
// 6. Confidential Computing & Encryption
// ============================================================================

export interface EncryptionBenchmarkRun {
  timestamp_utc: string;
  run_id: string;
  repetition_index: number;
  is_warmup: boolean;
  source_type: string;
  plaintext_bytes: number;
  ciphertext_bytes: number;
  overhead_bytes: number;
  overhead_pct: number;
  chunk_size: number;
  encryption_wall_ms: number;
  decryption_wall_ms: number;
  encryption_mb_s: number;
  decryption_mb_s: number;
  sha256_verified: boolean;
  status: string;
}

export interface EncryptionSummaryTier {
  tier: string;
  plaintext_bytes: number;
  repetitions: number;
  mean_encrypt_ms: number;
  mean_decrypt_ms: number;
  mean_encrypt_mb_s: number;
  mean_decrypt_mb_s: number;
  sha256_verified: boolean;
  classification: string;
  evidence_source: string;
}

export interface EncryptionValidationReport {
  dataset_id: string;
  samples: number;
  variants: number;
  plaintext_both_ms: number;
  package_encrypt_ms: number;
  encrypted_workflow_both_ms: number;
  workflow_overhead_pct: number;
  package_verified: boolean;
  linear_exact_match: boolean;
  logistic_exact_match: boolean;
  tamper_rejected: boolean;
  tamper_exception: string;
  staging_cleanup_empty: boolean;
  leftover_staging_count: number;
}

// ============================================================================
// 7. Numerical Validation
// ============================================================================

export interface ValidationRecord {
  tier?: string;
  model_type: 'linear' | 'logistic';
  variant_id: string;
  variant_index: number;
  is_causal: boolean;
  gpu_beta: number;
  ref_beta: number;
  abs_beta_err: number;
  rel_beta_err: number;
  gpu_se: number;
  ref_se: number;
  abs_se_err: number;
  rel_se_err: number;
  gpu_stat: number;
  ref_stat: number;
  abs_stat_err: number;
  gpu_p: number;
  ref_p: number;
  p_log_diff: number;
  gpu_or: number | null;
  ref_or: number | null;
  gpu_status: string;
  ref_status: string;
  passed: boolean;
  reasons: string;
}

export interface ValidationSummaryTier {
  tier: string;
  model: 'linear' | 'logistic';
  evaluated_variants: number;
  causal_evaluated: number;
  non_causal_evaluated: number;
  passed: number;
  failed: number;
  max_abs_beta_err: number;
  max_abs_se_err: number;
  max_p_log_diff: number | null;
  classification: string;
  evidence_source: string;
}

// ============================================================================
// 8. Manifests & Scientific Summary
// ============================================================================

export interface CovariateDefinition {
  name: string;
  type: string;
  distribution: string;
}

export interface PhenotypeContinuousConfig {
  intercept: number;
  covariate_weights: number[];
  noise_sigma: number;
}

export interface PhenotypeBinaryConfig {
  intercept: number;
  covariate_weights: number[];
  cases: number;
  controls: number;
  prevalence: number;
}

export interface DatasetManifest {
  dataset_identifier: string;
  generation_seed: number;
  sample_count: number;
  variant_count: number;
  genotype_shape: [number, number];
  genotype_dtype: string;
  byte_order: string;
  storage_layout: string;
  byte_offset_formula: string;
  genotype_coding: number[];
  target_size_bytes: number;
  actual_binary_bytes: number;
  rounding_difference_bytes: number;
  chunk_size_variants: number;
  covariate_definitions: CovariateDefinition[];
  phenotype_generation_config: {
    continuous: PhenotypeContinuousConfig;
    binary: PhenotypeBinaryConfig;
  };
  causal_variants_config: {
    count: number;
    zero_based_indices: number[];
    variant_ids: string[];
  };
  output_files: Record<string, string>;
  generator_version: string;
  simplifying_simulation_assumptions: string[];
}

export interface StatisticalSummaryModel {
  dataset_id: string;
  tier: string;
  model: 'linear' | 'logistic';
  total_original_variants: number;
  qc_retained_variants: number;
  valid_tested_variants: number;
  failed_variants: number;
  minimum_valid_p_value: number;
  median_valid_p_value: number;
  median_chi_square: number;
  lambda_gc: number;
  inflation_interpretation: string;
  bonferroni_threshold_p: number;
  bonferroni_significant_count: number;
  conventional_threshold_count: number;
  top_variant: {
    variant_id: string;
    variant_index: number;
    chromosome: string;
    position: number;
    effect_beta: number;
    p_value: number;
  };
}

export interface StatisticalSummary {
  generated_at_utc: string;
  dataset_id: string;
  tier: string;
  models: {
    linear: StatisticalSummaryModel;
    logistic: StatisticalSummaryModel;
  };
  exploratory_model_comparison: {
    disclaimer: string;
    linear_significant_count: number;
    logistic_significant_count: number;
    significant_overlap_count: number;
    significant_jaccard_similarity: number;
    significant_common_snps: string[];
  };
}

export interface FiguresManifest {
  manifest_version: string;
  timestamp_utc: string;
  dataset_id: string;
  tier: string;
  figures: Array<{
    name: string;
    path: string;
    type: string;
    model: string;
    sha256: string;
    size_bytes: number;
    metadata: Record<string, unknown>;
  }>;
}

// ============================================================================
// 9. Generic Data Loader State
// ============================================================================

export interface DataLoaderResult<T> {
  data: T | null;
  loading: boolean;
  error: string | null;
  isAvailable: boolean;
}
