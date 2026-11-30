/**
 * src/lib/data/loaders.ts
 *
 * Centralized client-side data loaders with in-memory caching and typed transformations.
 * Seamlessly supports both browser fetch (with Vite base URL) and Node.js testing environments.
 */

import {
  parseCSV,
  parseNumber,
  parseIntNumber,
  parseOptionalNumber,
  parseBoolean,
  toNegLog10P
} from './parsers';

import type {
  DataCatalog,
  LinearVariantResult,
  LogisticVariantResult,
  RankedTopAssociation,
  VariantMetadata,
  CausalVariant,
  VariantQC,
  BenchmarkRun,
  ScalingSummaryAllTiers,
  SustainedTelemetrySummary,
  EncryptionBenchmarkRun,
  ValidationRecord,
  StatisticalSummary,
  FiguresManifest,
  DatasetManifest,
  ConsolidatedRuntimeRun,
  ConsolidatedMemoryRun,
  DatasetScalingRun,
  ValidationSummaryTier,
  EncryptionSummaryTier,
  EncryptionValidationReport
} from './types';

// In-memory cache for parsed datasets
const cache = new Map<string, unknown>();

/**
 * Clear the in-memory loader cache.
 */
export function clearLoaderCache(): void {
  cache.clear();
}

/**
 * Fetch raw text from application asset path.
 * In browser: uses native window.fetch with Vite base URL.
 * In Node.js / Vitest: reads directly from public/ or data/ on disk.
 */
export async function fetchAsset(relativePath: string): Promise<string> {
  const cleanPath = relativePath.startsWith('/') ? relativePath.slice(1) : relativePath;

  if (typeof window === 'undefined') {
    // Node.js / Vitest environment
    const fs = await import('node:fs/promises');
    const path = await import('node:path');
    const publicPath = path.resolve(process.cwd(), 'public', cleanPath);
    try {
      return await fs.readFile(publicPath, 'utf-8');
    } catch {
      // Fallback to data/ if public/ not yet synced
      const dataPath = path.resolve(process.cwd(), cleanPath);
      return await fs.readFile(dataPath, 'utf-8');
    }
  }

  // Browser environment
  const baseUrl = (typeof import.meta !== 'undefined' && import.meta.env?.BASE_URL) || '/';
  const normalizedBase = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  const url = `${normalizedBase}${cleanPath}`;

  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to load asset at [${url}]: HTTP ${response.status} ${response.statusText}`);
  }
  return await response.text();
}

/**
 * Fetch and parse JSON asset.
 */
export async function fetchJSON<T>(relativePath: string): Promise<T> {
  if (cache.has(relativePath)) {
    return cache.get(relativePath) as T;
  }
  const rawText = await fetchAsset(relativePath);
  const data = JSON.parse(rawText) as T;
  cache.set(relativePath, data);
  return data;
}

// ============================================================================
// Typed Data Loaders
// ============================================================================

/**
 * Load authoritative cryptographic data catalog.
 */
export async function loadDataCatalog(): Promise<DataCatalog> {
  return await fetchJSON<DataCatalog>('data/provenance/data_catalog.json');
}

/**
 * Load full per-variant Linear GWAS association results (N=2048, M=1221).
 */
export async function loadLinearGWAS(): Promise<LinearVariantResult[]> {
  const cacheKey = 'data/genomic/linear_results.csv';
  if (cache.has(cacheKey)) {
    return cache.get(cacheKey) as LinearVariantResult[];
  }

  const rawCSV = await fetchAsset(cacheKey);
  const rows = parseCSV(rawCSV);

  const results: LinearVariantResult[] = rows.map(r => {
    const pValue = parseNumber(r.p_value, 1.0);
    return {
      model_type: 'linear',
      variant_id: r.variant_id,
      variant_index: parseIntNumber(r.variant_index, 0),
      chromosome: r.chromosome,
      position: parseIntNumber(r.position, 0),
      sample_count: parseIntNumber(r.sample_count, 2048),
      effect_beta: parseNumber(r.effect_beta, 0.0),
      standard_error: parseNumber(r.standard_error, 0.0),
      statistic: parseNumber(r.statistic, 0.0),
      p_value: pValue,
      neg_log10_p: toNegLog10P(pValue),
      status: r.status || 'OK'
    };
  });

  cache.set(cacheKey, results);
  return results;
}

/**
 * Load full per-variant Logistic GWAS association results (N=2048, M=1221).
 */
export async function loadLogisticGWAS(): Promise<LogisticVariantResult[]> {
  const cacheKey = 'data/genomic/logistic_results.csv';
  if (cache.has(cacheKey)) {
    return cache.get(cacheKey) as LogisticVariantResult[];
  }

  const rawCSV = await fetchAsset(cacheKey);
  const rows = parseCSV(rawCSV);

  const results: LogisticVariantResult[] = rows.map(r => {
    const pValue = parseNumber(r.p_value, 1.0);
    const beta = parseNumber(r.effect_beta, 0.0);
    const orVal = parseOptionalNumber(r.odds_ratio);
    return {
      model_type: 'logistic',
      variant_id: r.variant_id,
      variant_index: parseIntNumber(r.variant_index, 0),
      chromosome: r.chromosome,
      position: parseIntNumber(r.position, 0),
      sample_count: parseIntNumber(r.sample_count, 2048),
      effect_beta: beta,
      standard_error: parseNumber(r.standard_error, 0.0),
      statistic: parseNumber(r.statistic, 0.0),
      p_value: pValue,
      neg_log10_p: toNegLog10P(pValue),
      odds_ratio: orVal !== null ? orVal : Math.exp(beta),
      converged: parseBoolean(r.converged),
      iterations: parseIntNumber(r.iterations, 0),
      status: r.status || 'OK'
    };
  });

  cache.set(cacheKey, results);
  return results;
}

/**
 * Load variant catalog (coordinates, alleles, target MAF).
 */
export async function loadVariantsMetadata(): Promise<VariantMetadata[]> {
  const cacheKey = 'data/genomic/variants.csv';
  if (cache.has(cacheKey)) {
    return cache.get(cacheKey) as VariantMetadata[];
  }

  const rawCSV = await fetchAsset(cacheKey);
  const rows = parseCSV(rawCSV);

  const results: VariantMetadata[] = rows.map(r => ({
    variant_id: r.variant_id,
    chromosome: r.chromosome,
    position: parseIntNumber(r.position, 0),
    ref: r.ref || 'A',
    alt: r.alt || 'G',
    maf_target: parseNumber(r.maf_target, 0.0)
  }));

  cache.set(cacheKey, results);
  return results;
}

/**
 * Load ground-truth planted causal variants (5 variants).
 */
export async function loadCausalVariants(): Promise<CausalVariant[]> {
  const cacheKey = 'data/genomic/causal_variants.csv';
  if (cache.has(cacheKey)) {
    return cache.get(cacheKey) as CausalVariant[];
  }

  const rawCSV = await fetchAsset(cacheKey);
  const rows = parseCSV(rawCSV);

  const results: CausalVariant[] = rows.map(r => ({
    variant_id: r.variant_id,
    variant_index: parseIntNumber(r.variant_index, 0),
    continuous_effect: parseNumber(r.continuous_effect, 0.0),
    binary_effect: parseNumber(r.binary_effect, 0.0)
  }));

  cache.set(cacheKey, results);
  return results;
}

/**
 * Load variant quality-control statistics (1221 variants).
 */
export async function loadVariantQC(): Promise<VariantQC[]> {
  const cacheKey = 'data/genomic/variant_qc.csv';
  if (cache.has(cacheKey)) {
    return cache.get(cacheKey) as VariantQC[];
  }

  const rawCSV = await fetchAsset(cacheKey);
  const rows = parseCSV(rawCSV);

  const results: VariantQC[] = rows.map(r => ({
    variant_id: r.variant_id,
    variant_index: parseIntNumber(r.variant_index, 0),
    chromosome: r.chromosome,
    position: parseIntNumber(r.position, 0),
    call_rate: parseNumber(r.call_rate, 1.0),
    alt_allele_frequency: parseNumber(r.alt_allele_frequency, 0.0),
    maf: parseNumber(r.maf, 0.0),
    mac: parseNumber(r.mac, 0.0),
    genotype_variance: parseNumber(r.genotype_variance, 0.0),
    passed_qc: parseBoolean(r.passed_qc),
    rejection_reasons: r.rejection_reasons || '',
    missing_count: parseIntNumber(r.missing_count, 0),
    imputed_count: parseIntNumber(r.imputed_count, 0),
    is_causal: parseBoolean(r.is_causal)
  }));

  cache.set(cacheKey, results);
  return results;
}

/**
 * Load ranked top associations for Linear GWAS.
 */
export async function loadTopLinearAssociations(): Promise<RankedTopAssociation[]> {
  const cacheKey = 'data/genomic/top_associations_linear.csv';
  if (cache.has(cacheKey)) {
    return cache.get(cacheKey) as RankedTopAssociation[];
  }

  const rawCSV = await fetchAsset(cacheKey);
  const rows = parseCSV(rawCSV);

  const results: RankedTopAssociation[] = rows.map(r => {
    const pValue = parseNumber(r.p_value, 1.0);
    return {
      rank: parseIntNumber(r.rank, 0),
      variant_id: r.variant_id,
      variant_index: parseIntNumber(r.variant_index, 0),
      chromosome: r.chromosome,
      position: parseIntNumber(r.position, 0),
      effect_beta: parseNumber(r.effect_beta, 0.0),
      standard_error: parseNumber(r.standard_error, 0.0),
      statistic: parseNumber(r.statistic, 0.0),
      p_value: pValue,
      neg_log10_p: parseOptionalNumber(r.neg_log10_p) ?? toNegLog10P(pValue),
      is_causal: parseBoolean(r.is_causal)
    };
  });

  cache.set(cacheKey, results);
  return results;
}

/**
 * Load ranked top associations for Logistic GWAS.
 */
export async function loadTopLogisticAssociations(): Promise<RankedTopAssociation[]> {
  const cacheKey = 'data/genomic/top_associations_logistic.csv';
  if (cache.has(cacheKey)) {
    return cache.get(cacheKey) as RankedTopAssociation[];
  }

  const rawCSV = await fetchAsset(cacheKey);
  const rows = parseCSV(rawCSV);

  const results: RankedTopAssociation[] = rows.map(r => {
    const pValue = parseNumber(r.p_value, 1.0);
    const beta = parseNumber(r.effect_beta, 0.0);
    return {
      rank: parseIntNumber(r.rank, 0),
      variant_id: r.variant_id,
      variant_index: parseIntNumber(r.variant_index, 0),
      chromosome: r.chromosome,
      position: parseIntNumber(r.position, 0),
      effect_beta: beta,
      standard_error: parseNumber(r.standard_error, 0.0),
      statistic: parseNumber(r.statistic, 0.0),
      p_value: pValue,
      neg_log10_p: parseOptionalNumber(r.neg_log10_p) ?? toNegLog10P(pValue),
      odds_ratio: parseOptionalNumber(r.odds_ratio) ?? Math.exp(beta),
      converged: parseBoolean(r.converged),
      iterations: parseIntNumber(r.iterations, 0),
      is_causal: parseBoolean(r.is_causal)
    };
  });

  cache.set(cacheKey, results);
  return results;
}

/**
 * Load statistical summary JSON (genomic inflation, causal recovery, concordance).
 */
export async function loadStatisticalSummary(): Promise<StatisticalSummary> {
  return await fetchJSON<StatisticalSummary>('data/genomic/statistical_summary.json');
}

/**
 * Load figures manifest JSON.
 */
export async function loadFiguresManifest(): Promise<FiguresManifest> {
  return await fetchJSON<FiguresManifest>('data/metadata/figures_manifest.json');
}

/**
 * Load 32 repeated GPU benchmark runs.
 */
export async function loadRepeatedBenchmarks(): Promise<BenchmarkRun[]> {
  const cacheKey = 'data/benchmarks/benchmark_results_repeated.csv';
  if (cache.has(cacheKey)) {
    return cache.get(cacheKey) as BenchmarkRun[];
  }

  const rawCSV = await fetchAsset(cacheKey);
  const rows = parseCSV(rawCSV);

  const results: BenchmarkRun[] = rows.map(r => ({
    timestamp_utc: r.timestamp_utc,
    run_id: r.run_id,
    repetition_index: parseIntNumber(r.repetition_index, 1),
    is_warmup: parseBoolean(r.is_warmup),
    dataset_tier: r.dataset_tier,
    dataset_id: r.dataset_id,
    model: r.model as 'linear' | 'logistic',
    sample_count: parseIntNumber(r.sample_count, 2048),
    covariate_count: parseIntNumber(r.covariate_count, 3),
    original_variants: parseIntNumber(r.original_variants, 0),
    analyzed_variants: parseIntNumber(r.analyzed_variants, 0),
    genotype_bytes: parseIntNumber(r.genotype_bytes, 0),
    analyzed_genotype_bytes: parseIntNumber(r.analyzed_genotype_bytes, 0),
    chunk_size: parseIntNumber(r.chunk_size, 512),
    gpu_name: r.gpu_name,
    cuda_runtime_version: r.cuda_runtime_version,
    total_wall_ms: parseNumber(r.total_wall_ms, 0.0),
    initialization_wall_ms: parseNumber(r.initialization_wall_ms, 0.0),
    gpu_precomputation_ms: parseOptionalNumber(r.gpu_precomputation_ms),
    gpu_regression_ms: parseNumber(r.gpu_regression_ms, 0.0),
    h2d_ms: parseNumber(r.h2d_ms, 0.0),
    d2h_ms: parseNumber(r.d2h_ms, 0.0),
    observed_peak_vram_bytes: parseIntNumber(r.observed_peak_vram_bytes, 0),
    vram_measurement_scope: r.vram_measurement_scope,
    gpu_utilization_mean_pct: parseOptionalNumber(r.gpu_utilization_mean_pct),
    variants_per_sec_wall: parseNumber(r.variants_per_sec_wall, 0.0),
    variants_per_sec_kernel: parseNumber(r.variants_per_sec_kernel, 0.0),
    observations_per_sec_wall: parseNumber(r.observations_per_sec_wall, 0.0),
    observations_per_sec_kernel: parseNumber(r.observations_per_sec_kernel, 0.0),
    successful_variants: parseIntNumber(r.successful_variants, 0),
    failed_variants: parseIntNumber(r.failed_variants, 0),
    validation_status: r.validation_status,
    benchmark_status: r.benchmark_status,
    benchmark_accepted: parseBoolean(r.benchmark_accepted),
    metrics_file: r.metrics_file,
    log_file: r.log_file
  }));

  cache.set(cacheKey, results);
  return results;
}

/**
 * Load single-pass baseline benchmarks across tiers.
 */
export async function loadSinglePassBenchmarks(): Promise<BenchmarkRun[]> {
  const cacheKey = 'data/benchmarks/benchmark_results_single_pass.csv';
  if (cache.has(cacheKey)) {
    return cache.get(cacheKey) as BenchmarkRun[];
  }

  const rawCSV = await fetchAsset(cacheKey);
  const rows = parseCSV(rawCSV);

  const results: BenchmarkRun[] = rows.map(r => ({
    timestamp_utc: r.timestamp_utc,
    run_id: r.run_id,
    repetition_index: parseIntNumber(r.repetition_index, 1),
    is_warmup: parseBoolean(r.is_warmup),
    dataset_tier: r.dataset_tier,
    dataset_id: r.dataset_id,
    model: r.model as 'linear' | 'logistic',
    sample_count: parseIntNumber(r.sample_count, 2048),
    covariate_count: parseIntNumber(r.covariate_count, 3),
    original_variants: parseIntNumber(r.original_variants, 0),
    analyzed_variants: parseIntNumber(r.analyzed_variants, 0),
    genotype_bytes: parseIntNumber(r.genotype_bytes, 0),
    analyzed_genotype_bytes: parseIntNumber(r.analyzed_genotype_bytes, 0),
    chunk_size: parseIntNumber(r.chunk_size, 512),
    gpu_name: r.gpu_name,
    cuda_runtime_version: r.cuda_runtime_version,
    total_wall_ms: parseNumber(r.total_wall_ms, 0.0),
    initialization_wall_ms: parseNumber(r.initialization_wall_ms, 0.0),
    gpu_precomputation_ms: parseOptionalNumber(r.gpu_precomputation_ms),
    gpu_regression_ms: parseNumber(r.gpu_regression_ms, 0.0),
    h2d_ms: parseNumber(r.h2d_ms, 0.0),
    d2h_ms: parseNumber(r.d2h_ms, 0.0),
    observed_peak_vram_bytes: parseIntNumber(r.observed_peak_vram_bytes, 0),
    vram_measurement_scope: r.vram_measurement_scope,
    gpu_utilization_mean_pct: parseOptionalNumber(r.gpu_utilization_mean_pct),
    variants_per_sec_wall: parseNumber(r.variants_per_sec_wall, 0.0),
    variants_per_sec_kernel: parseNumber(r.variants_per_sec_kernel, 0.0),
    observations_per_sec_wall: parseNumber(r.observations_per_sec_wall, 0.0),
    observations_per_sec_kernel: parseNumber(r.observations_per_sec_kernel, 0.0),
    successful_variants: parseIntNumber(r.successful_variants, 0),
    failed_variants: parseIntNumber(r.failed_variants, 0),
    validation_status: r.validation_status,
    benchmark_status: r.benchmark_status,
    benchmark_accepted: parseBoolean(r.benchmark_accepted),
    metrics_file: r.metrics_file,
    log_file: r.log_file
  }));

  cache.set(cacheKey, results);
  return results;
}

/**
 * Load consolidated scaling summary across all tiers (10MB-50GB, Exp A, Exp B).
 */
export async function loadScalingSummary(): Promise<ScalingSummaryAllTiers> {
  return await fetchJSON<ScalingSummaryAllTiers>('data/benchmarks/scaling_summary_all_tiers.json');
}

/**
 * Load AES-128-GCM encryption benchmarks.
 */
export async function loadEncryptionBenchmarks(): Promise<EncryptionBenchmarkRun[]> {
  const cacheKey = 'data/encryption/encryption_benchmark.csv';
  if (cache.has(cacheKey)) {
    return cache.get(cacheKey) as EncryptionBenchmarkRun[];
  }

  const rawCSV = await fetchAsset(cacheKey);
  const rows = parseCSV(rawCSV);

  const results: EncryptionBenchmarkRun[] = rows.map(r => ({
    timestamp_utc: r.timestamp_utc,
    run_id: r.run_id,
    repetition_index: parseIntNumber(r.repetition_index, 1),
    is_warmup: parseBoolean(r.is_warmup),
    source_type: r.source_type || 'file',
    plaintext_bytes: parseIntNumber(r.plaintext_bytes, 0),
    ciphertext_bytes: parseIntNumber(r.ciphertext_bytes, 0),
    overhead_bytes: parseIntNumber(r.overhead_bytes, 0),
    overhead_pct: parseNumber(r.overhead_pct, 0.0),
    chunk_size: parseIntNumber(r.chunk_size, 4194304),
    encryption_wall_ms: parseNumber(r.encryption_wall_ms, 0.0),
    decryption_wall_ms: parseNumber(r.decryption_wall_ms, 0.0),
    encryption_mb_s: parseNumber(r.encryption_mb_s, 0.0),
    decryption_mb_s: parseNumber(r.decryption_mb_s, 0.0),
    sha256_verified: parseBoolean(r.sha256_verified),
    status: r.status || 'COMPLETED'
  }));

  cache.set(cacheKey, results);
  return results;
}

function parseConcordanceCSV(rawCSV: string, tierLabel: string): ValidationRecord[] {
  const rows = parseCSV(rawCSV);
  return rows.map(r => ({
    tier: tierLabel,
    model_type: r.model_type as 'linear' | 'logistic',
    variant_id: r.variant_id,
    variant_index: parseIntNumber(r.variant_index, 0),
    is_causal: parseBoolean(r.is_causal),
    gpu_beta: parseNumber(r.gpu_beta, 0.0),
    ref_beta: parseNumber(r.ref_beta, 0.0),
    abs_beta_err: parseNumber(r.abs_beta_err, 0.0),
    rel_beta_err: parseNumber(r.rel_beta_err, 0.0),
    gpu_se: parseNumber(r.gpu_se, 0.0),
    ref_se: parseNumber(r.ref_se, 0.0),
    abs_se_err: parseNumber(r.abs_se_err, 0.0),
    rel_se_err: parseNumber(r.rel_se_err, 0.0),
    gpu_stat: parseNumber(r.gpu_stat, 0.0),
    ref_stat: parseNumber(r.ref_stat, 0.0),
    abs_stat_err: parseNumber(r.abs_stat_err, 0.0),
    gpu_p: parseNumber(r.gpu_p, 1.0),
    ref_p: parseNumber(r.ref_p, 1.0),
    p_log_diff: parseNumber(r.p_log_diff, 0.0),
    gpu_or: parseOptionalNumber(r.gpu_or),
    ref_or: parseOptionalNumber(r.ref_or),
    gpu_status: r.gpu_status || 'OK',
    ref_status: r.ref_status || 'OK',
    passed: parseBoolean(r.passed),
    reasons: r.reasons || 'OK'
  }));
}

/**
 * Load GPU vs statsmodels numerical validation records.
 * Defaults to '10mb' (50 records) for backward compatibility.
 * Pass '4gb' (30 records), '16gb' (30 records), '32gb' (30 records), or 'all' (140 records).
 */
export async function loadValidationResults(
  tier: '10mb' | '4gb' | '16gb' | '32gb' | 'all' = '10mb'
): Promise<ValidationRecord[]> {
  if (tier === 'all') {
    const [t10mb, t4gb, t16gb, t32gb] = await Promise.all([
      loadValidationResults('10mb'),
      loadValidationResults('4gb'),
      loadValidationResults('16gb'),
      loadValidationResults('32gb'),
    ]);
    return [...t10mb, ...t4gb, ...t16gb, ...t32gb];
  }

  let filePath = 'data/validation/validation_results.csv';
  if (tier === '4gb') filePath = 'data/validation/4gb_concordance.csv';
  else if (tier === '16gb') filePath = 'data/validation/16gb_concordance.csv';
  else if (tier === '32gb') filePath = 'data/validation/32gb_concordance.csv';

  if (cache.has(filePath)) {
    return cache.get(filePath) as ValidationRecord[];
  }

  const rawCSV = await fetchAsset(filePath);
  const results = parseConcordanceCSV(rawCSV, tier);
  cache.set(filePath, results);
  return results;
}

/**
 * Load consolidated numerical concordance validation summary across all 6 tiers (200 checks).
 */
export async function loadValidationSummary(): Promise<ValidationSummaryTier[]> {
  const cacheKey = 'data/validation/validation_summary.csv';
  if (cache.has(cacheKey)) {
    return cache.get(cacheKey) as ValidationSummaryTier[];
  }

  const rawCSV = await fetchAsset(cacheKey);
  const rows = parseCSV(rawCSV);

  const results: ValidationSummaryTier[] = rows.map(r => ({
    tier: r.tier,
    model: r.model as 'linear' | 'logistic',
    evaluated_variants: parseIntNumber(r.evaluated_variants, 0),
    causal_evaluated: parseIntNumber(r.causal_evaluated, 0),
    non_causal_evaluated: parseIntNumber(r.non_causal_evaluated, 0),
    passed: parseIntNumber(r.passed, 0),
    failed: parseIntNumber(r.failed, 0),
    max_abs_beta_err: parseNumber(r.max_abs_beta_err, 0.0),
    max_abs_se_err: parseNumber(r.max_abs_se_err, 0.0),
    max_p_log_diff: parseOptionalNumber(r.max_p_log_diff),
    classification: r.classification || 'unknown',
    evidence_source: r.evidence_source || ''
  }));

  cache.set(cacheKey, results);
  return results;
}

/**
 * Load dataset-size scaling across all 9 fixed-cohort tiers (10MB to 50GB).
 */
export async function loadDatasetScaling(): Promise<DatasetScalingRun[]> {
  const cacheKey = 'data/benchmarks/dataset_scaling.csv';
  if (cache.has(cacheKey)) {
    return cache.get(cacheKey) as DatasetScalingRun[];
  }

  const rawCSV = await fetchAsset(cacheKey);
  const rows = parseCSV(rawCSV);

  const results: DatasetScalingRun[] = rows.map(r => ({
    tier: r.tier,
    model: r.model as 'linear' | 'logistic',
    genotype_bytes: parseIntNumber(r.genotype_bytes, 0),
    samples: parseIntNumber(r.samples, 2048),
    original_variants: parseIntNumber(r.original_variants, 0),
    retained_analyzed_variants: parseIntNumber(r.retained_analyzed_variants, 0),
    chunk_size: parseIntNumber(r.chunk_size, 512),
    measured_repetitions: parseIntNumber(r.measured_repetitions, 3),
    mean_program_runtime_s: parseNumber(r.mean_program_runtime_s, 0.0),
    program_runtime_std_s: parseNumber(r.program_runtime_std_s, 0.0),
    mean_kernel_runtime_ms: parseNumber(r.mean_kernel_runtime_ms, 0.0),
    kernel_runtime_std_ms: parseNumber(r.kernel_runtime_std_ms, 0.0),
    mean_streaming_scan_ms: parseOptionalNumber(r.mean_streaming_scan_ms),
    kernel_throughput_v_s: parseNumber(r.kernel_throughput_v_s, 0.0),
    program_throughput_v_s: parseNumber(r.program_throughput_v_s, 0.0),
    observed_gpu_memory_mib: parseOptionalNumber(r.observed_gpu_memory_mib),
    memory_measurement_scope: (r.memory_measurement_scope as 'device_wide' | 'process_specific' | 'unavailable') || 'unavailable',
    numerical_concordance_status: r.numerical_concordance_status || '',
    classification: r.classification || '',
    evidence_source: r.evidence_source || ''
  }));

  cache.set(cacheKey, results);
  return results;
}

/**
 * Load consolidated runtime benchmarks across all 9 fixed-cohort tiers.
 */
export async function loadConsolidatedRuntime(): Promise<ConsolidatedRuntimeRun[]> {
  const cacheKey = 'data/benchmarks/consolidated_runtime.csv';
  if (cache.has(cacheKey)) {
    return cache.get(cacheKey) as ConsolidatedRuntimeRun[];
  }

  const rawCSV = await fetchAsset(cacheKey);
  const rows = parseCSV(rawCSV);

  const results: ConsolidatedRuntimeRun[] = rows.map(r => ({
    tier: r.tier,
    model: r.model as 'linear' | 'logistic',
    samples: parseIntNumber(r.samples, 2048),
    variants: parseIntNumber(r.variants, 0),
    retained_variants: parseIntNumber(r.retained_variants, 0),
    genotype_bytes: parseIntNumber(r.genotype_bytes, 0),
    chunk_size: parseIntNumber(r.chunk_size, 512),
    repetitions: parseIntNumber(r.repetitions, 3),
    wall_s_mean: parseNumber(r.wall_s_mean, 0.0),
    wall_s_median: parseNumber(r.wall_s_median, 0.0),
    wall_s_std: parseNumber(r.wall_s_std, 0.0),
    wall_s_min: parseNumber(r.wall_s_min, 0.0),
    wall_s_max: parseNumber(r.wall_s_max, 0.0),
    kernel_ms_mean: parseNumber(r.kernel_ms_mean, 0.0),
    kernel_ms_median: parseNumber(r.kernel_ms_median, 0.0),
    kernel_ms_std: parseNumber(r.kernel_ms_std, 0.0),
    kernel_ms_min: parseNumber(r.kernel_ms_min, 0.0),
    kernel_ms_max: parseNumber(r.kernel_ms_max, 0.0),
    scan_ms_mean: parseOptionalNumber(r.scan_ms_mean),
    classification: r.classification || '',
    evidence_source: r.evidence_source || ''
  }));

  cache.set(cacheKey, results);
  return results;
}

/**
 * Load consolidated memory metrics across all 9 tiers.
 */
export async function loadConsolidatedMemory(): Promise<ConsolidatedMemoryRun[]> {
  const cacheKey = 'data/benchmarks/consolidated_memory.csv';
  if (cache.has(cacheKey)) {
    return cache.get(cacheKey) as ConsolidatedMemoryRun[];
  }

  const rawCSV = await fetchAsset(cacheKey);
  const rows = parseCSV(rawCSV);

  const results: ConsolidatedMemoryRun[] = rows.map(r => ({
    tier: r.tier,
    model: r.model as 'linear' | 'logistic',
    samples: parseIntNumber(r.samples, 2048),
    analyzed_variants: parseIntNumber(r.analyzed_variants, 0),
    vram_mib_mean: parseOptionalNumber(r.vram_mib_mean),
    vram_mib_max: parseOptionalNumber(r.vram_mib_max),
    vram_measurement_scope: (r.vram_measurement_scope as 'device_wide' | 'process_specific' | 'unavailable') || 'unavailable',
    classification: r.classification || '',
    evidence_source: r.evidence_source || ''
  }));

  cache.set(cacheKey, results);
  return results;
}

/**
 * Load end-to-end encryption validation report (synthetic 10MB verification run).
 */
export async function loadEncryptionValidationReport(): Promise<EncryptionValidationReport> {
  return await fetchJSON<EncryptionValidationReport>('data/encryption/encryption_validation_report.json');
}

/**
 * Load consolidated primitive encryption benchmark summary tiers.
 */
export async function loadEncryptionSummaryTiers(): Promise<EncryptionSummaryTier[]> {
  const cacheKey = 'data/encryption/encryption_summary.csv';
  if (cache.has(cacheKey)) {
    return cache.get(cacheKey) as EncryptionSummaryTier[];
  }

  const rawCSV = await fetchAsset(cacheKey);
  const rows = parseCSV(rawCSV);

  const results: EncryptionSummaryTier[] = rows.map(r => ({
    tier: r.tier,
    plaintext_bytes: parseIntNumber(r.plaintext_bytes, 0),
    repetitions: parseIntNumber(r.repetitions, 3),
    mean_encrypt_ms: parseNumber(r.mean_encrypt_ms, 0.0),
    mean_decrypt_ms: parseNumber(r.mean_decrypt_ms, 0.0),
    mean_encrypt_mb_s: parseNumber(r.mean_encrypt_mb_s, 0.0),
    mean_decrypt_mb_s: parseNumber(r.mean_decrypt_mb_s, 0.0),
    sha256_verified: parseBoolean(r.sha256_verified),
    classification: r.classification || '',
    evidence_source: r.evidence_source || ''
  }));

  cache.set(cacheKey, results);
  return results;
}

/**
 * Load sustained 30-minute workload telemetry summary.
 */
export async function loadSustainedTelemetry(): Promise<SustainedTelemetrySummary> {
  return await fetchJSON<SustainedTelemetrySummary>('data/telemetry/sustained_workload_telemetry.json');
}

/**
 * Load dataset generation manifest.
 */
export async function loadDatasetManifest(): Promise<DatasetManifest> {
  return await fetchJSON<DatasetManifest>('data/metadata/dataset_manifest.json');
}
