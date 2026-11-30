import { useState, useEffect, useCallback } from 'react';
import * as loaders from '@/lib/data/loaders';
import type {
  DataCatalog,
  LinearVariantResult,
  LogisticVariantResult,
  BenchmarkRun,
  ScalingSummaryAllTiers,
  SustainedTelemetrySummary,
  EncryptionBenchmarkRun,
  ValidationRecord,
  StatisticalSummary,
  RankedTopAssociation,
  VariantMetadata,
  CausalVariant,
  VariantQC,
  DatasetManifest,
  ValidationSummaryTier,
  DatasetScalingRun,
  ConsolidatedRuntimeRun,
  ConsolidatedMemoryRun,
  EncryptionValidationReport,
  EncryptionSummaryTier,
} from '@/lib/data/types';

export interface AsyncDataState<T> {
  data: T | null;
  loading: boolean;
  error: Error | null;
  isUnavailable: boolean;
  reload: () => void;
}

/**
 * Generic reusable hook for asynchronous client-side research data fetching.
 */
export function useAsyncData<T>(
  loader: () => Promise<T>,
  deps: React.DependencyList = []
): AsyncDataState<T> {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<Error | null>(null);
  const [isUnavailable, setIsUnavailable] = useState<boolean>(false);
  const [tick, setTick] = useState<number>(0);

  const reload = useCallback(() => {
    setLoading(true);
    setError(null);
    setIsUnavailable(false);
    setTick((t) => t + 1);
  }, []);

  useEffect(() => {
    let isCancelled = false;

    loader()
      .then((res) => {
        if (!isCancelled) {
          setData(res);
          setLoading(false);
        }
      })
      .catch((err: Error) => {
        if (!isCancelled) {
          setError(err);
          setLoading(false);
          if (err.message.toLowerCase().includes('unavailable') || err.message.toLowerCase().includes('not found')) {
            setIsUnavailable(true);
          }
        }
      });

    return () => {
      isCancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tick, ...deps]);

  return { data, loading, error, isUnavailable, reload };
}

/**
 * Hook to load the authoritative SHA-256 data catalog.
 */
export function useDataCatalog(): AsyncDataState<DataCatalog> {
  return useAsyncData(loaders.loadDataCatalog);
}

/**
 * Hook to load baseline 10MB Linear GWAS association results (1,221 SNPs).
 */
export function useLinearGWAS(): AsyncDataState<LinearVariantResult[]> {
  return useAsyncData(loaders.loadLinearGWAS);
}

/**
 * Hook to load baseline 10MB Logistic GWAS association results (1,221 SNPs).
 */
export function useLogisticGWAS(): AsyncDataState<LogisticVariantResult[]> {
  return useAsyncData(loaders.loadLogisticGWAS);
}

/**
 * Hook to load repeated GPU benchmark runs (32 runs across 4 tiers).
 */
export function useRepeatedBenchmarks(): AsyncDataState<BenchmarkRun[]> {
  return useAsyncData(loaders.loadRepeatedBenchmarks);
}

/**
 * Hook to load baseline 4-tier single-pass benchmark runs.
 */
export function useSinglePassBenchmarks(): AsyncDataState<BenchmarkRun[]> {
  return useAsyncData(loaders.loadSinglePassBenchmarks);
}

/**
 * Hook to load 4-tier scaling summary.
 */
export function useBenchmarkSummary(): AsyncDataState<ScalingSummaryAllTiers> {
  return useAsyncData(loaders.loadScalingSummary);
}

/**
 * Hook to load sustained 30-minute workload telemetry summary.
 */
export function useTelemetrySummary(): AsyncDataState<SustainedTelemetrySummary> {
  return useAsyncData(loaders.loadSustainedTelemetry);
}

/**
 * Hook to load AES-128-GCM encryption benchmarks.
 */
export function useEncryptionSummary(): AsyncDataState<EncryptionBenchmarkRun[]> {
  return useAsyncData(loaders.loadEncryptionBenchmarks);
}

/**
 * Hook to load statistical concordance numerical validation records.
 * Supports tier filter: '10mb' | '4gb' | '16gb' | '32gb' | 'all'.
 */
export function useValidationResults(
  tier: '10mb' | '4gb' | '16gb' | '32gb' | 'all' = '10mb'
): AsyncDataState<ValidationRecord[]> {
  const fetcher = useCallback(() => loaders.loadValidationResults(tier), [tier]);
  return useAsyncData(fetcher);
}

/**
 * Hook to load consolidated numerical concordance summary across 6 tiers (200 checks).
 */
export function useValidationSummary(): AsyncDataState<ValidationSummaryTier[]> {
  return useAsyncData(loaders.loadValidationSummary);
}

/**
 * Hook to load dataset-size scaling runs across all 9 fixed-cohort tiers (10MB to 50GB).
 */
export function useDatasetScaling(): AsyncDataState<DatasetScalingRun[]> {
  return useAsyncData(loaders.loadDatasetScaling);
}

/**
 * Hook to load consolidated runtime measurements across 9 tiers.
 */
export function useConsolidatedRuntime(): AsyncDataState<ConsolidatedRuntimeRun[]> {
  return useAsyncData(loaders.loadConsolidatedRuntime);
}

/**
 * Hook to load consolidated memory telemetry across 9 tiers.
 */
export function useConsolidatedMemory(): AsyncDataState<ConsolidatedMemoryRun[]> {
  return useAsyncData(loaders.loadConsolidatedMemory);
}

/**
 * Hook to load end-to-end encryption workflow validation report.
 */
export function useEncryptionValidationReport(): AsyncDataState<EncryptionValidationReport> {
  return useAsyncData(loaders.loadEncryptionValidationReport);
}

/**
 * Hook to load consolidated encryption throughput summary tiers.
 */
export function useEncryptionSummaryTiers(): AsyncDataState<EncryptionSummaryTier[]> {
  return useAsyncData(loaders.loadEncryptionSummaryTiers);
}

/**
 * Hook to load statistical summary (linear & logistic metrics, lambda_gc, causal recovery).
 */
export function useStatisticalSummary(): AsyncDataState<StatisticalSummary> {
  return useAsyncData(loaders.loadStatisticalSummary);
}

/**
 * Hook to load ranked top linear associations.
 */
export function useTopLinearAssociations(): AsyncDataState<RankedTopAssociation[]> {
  return useAsyncData(loaders.loadTopLinearAssociations);
}

/**
 * Hook to load ranked top logistic associations.
 */
export function useTopLogisticAssociations(): AsyncDataState<RankedTopAssociation[]> {
  return useAsyncData(loaders.loadTopLogisticAssociations);
}

/**
 * Hook to load variant coordinates, chromosome, and target MAF.
 */
export function useVariantsMetadata(): AsyncDataState<VariantMetadata[]> {
  return useAsyncData(loaders.loadVariantsMetadata);
}

/**
 * Hook to load the 5 verified causal variants.
 */
export function useCausalVariants(): AsyncDataState<CausalVariant[]> {
  return useAsyncData(loaders.loadCausalVariants);
}

/**
 * Hook to load quality control variant metrics.
 */
export function useVariantQC(): AsyncDataState<VariantQC[]> {
  return useAsyncData(loaders.loadVariantQC);
}

/**
 * Hook to load dataset generation manifest.
 */
export function useDatasetManifest(): AsyncDataState<DatasetManifest> {
  return useAsyncData(loaders.loadDatasetManifest);
}
