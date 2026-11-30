/**
 * src/lib/transformations/performance.ts
 *
 * Data transformations for GPU performance benchmarks and scaling charts.
 */

import type { ScalingSummaryAllTiers, BenchmarkRun } from '../data/types';
import { groupBenchmarkRuns } from '../statistics/performance';

export interface ScalingCurvePoint {
  workloadTier: string;
  payloadMb: number;
  linearKernelMs: number;
  linearWallMs: number;
  linearThroughputVps: number;
  logisticKernelMs: number;
  logisticWallMs: number;
  logisticThroughputVps: number;
}

export interface PerformancePlotData {
  fourTierScaling: ScalingCurvePoint[];
  experimentA: {
    samplesN: number[];
    linearKernelMs: number[];
    logisticKernelMs: number[];
    linearWallS: number[];
    logisticWallS: number[];
  };
  experimentB: {
    variantsM: number[];
    linearKernelMs: number[];
    linearThroughputVps: number[];
    logisticKernelMs: number[];
    logisticThroughputVps: number[];
  };
  largeScaleSummary: {
    tierLabels: string[];
    variantsM: number[];
    linearKernelS: number[];
    linearThroughputVps: number[];
    logisticKernelS: number[];
    logisticThroughputVps: number[];
  };
}

/**
 * Transform scaling summaries into chart-ready series for Plotly.
 */
export function preparePerformancePlotData(
  scaling: ScalingSummaryAllTiers
): PerformancePlotData {
  const fourTierScaling: ScalingCurvePoint[] = scaling.four_tier_repeated_benchmarks.map(t => ({
    workloadTier: t.tier,
    payloadMb: t.raw_size_mb,
    linearKernelMs: t.linear_kernel_mean_ms,
    linearWallMs: t.linear_wall_mean_ms,
    linearThroughputVps: t.linear_throughput_vps,
    logisticKernelMs: t.logistic_kernel_mean_ms,
    logisticWallMs: t.logistic_wall_mean_ms,
    logisticThroughputVps: t.logistic_throughput_vps
  }));

  const expA = {
    samplesN: scaling.experiment_a_cohort_scaling.map(a => a.samples_n),
    linearKernelMs: scaling.experiment_a_cohort_scaling.map(a => a.linear_kernel_ms),
    logisticKernelMs: scaling.experiment_a_cohort_scaling.map(a => a.logistic_kernel_ms),
    linearWallS: scaling.experiment_a_cohort_scaling.map(a => a.linear_wall_s),
    logisticWallS: scaling.experiment_a_cohort_scaling.map(a => a.logistic_wall_s)
  };

  const expB = {
    variantsM: scaling.experiment_b_variant_scaling.map(b => b.variants_m),
    linearKernelMs: scaling.experiment_b_variant_scaling.map(b => b.linear_kernel_ms),
    linearThroughputVps: scaling.experiment_b_variant_scaling.map(b => b.linear_throughput_vps),
    logisticKernelMs: scaling.experiment_b_variant_scaling.map(b => b.logistic_kernel_ms),
    logisticThroughputVps: scaling.experiment_b_variant_scaling.map(b => b.logistic_throughput_vps)
  };

  const largeScaleSummary = {
    tierLabels: scaling.large_scale_scaling.map(l => l.tier),
    variantsM: scaling.large_scale_scaling.map(l => l.variants_m),
    linearKernelS: scaling.large_scale_scaling.map(l => l.linear_kernel_s),
    linearThroughputVps: scaling.large_scale_scaling.map(l => l.linear_throughput_vps),
    logisticKernelS: scaling.large_scale_scaling.map(l => l.logistic_kernel_s),
    logisticThroughputVps: scaling.large_scale_scaling.map(l => l.logistic_throughput_vps)
  };

  return {
    fourTierScaling,
    experimentA: expA,
    experimentB: expB,
    largeScaleSummary
  };
}

/**
 * Transform repeated benchmark runs into repetition variability error-bar series.
 */
export function prepareRepetitionVariabilityData(runs: BenchmarkRun[]) {
  const grouped = groupBenchmarkRuns(runs);

  return grouped.map(g => ({
    tier: g.datasetTier,
    model: g.model,
    meanKernelMs: g.kernelMs.mean,
    stdDevKernelMs: g.kernelMs.stdDev,
    minKernelMs: g.kernelMs.min,
    maxKernelMs: g.kernelMs.max,
    meanWallMs: g.wallMs.mean,
    stdDevWallMs: g.wallMs.stdDev,
    meanThroughputVps: g.throughputVps.mean
  }));
}
