/**
 * src/lib/statistics/performance.ts
 *
 * Performance analytics and benchmark aggregation utilities.
 * Handles grouping, warmup exclusion, variance calculations, speedups and unit conversions.
 */

import { computeMean, computeSampleStdDev, computeMedian } from './descriptive';
import type { BenchmarkRun } from '../data/types';

export interface GroupedBenchmarkStats {
  datasetTier: string;
  model: 'linear' | 'logistic';
  totalRuns: number;
  measuredReps: number;
  kernelMs: {
    mean: number | null;
    median: number | null;
    stdDev: number | null;
    min: number;
    max: number;
  };
  wallMs: {
    mean: number | null;
    median: number | null;
    stdDev: number | null;
    min: number;
    max: number;
  };
  throughputVps: {
    mean: number | null;
    min: number;
    max: number;
  };
  peakVramBytes: number;
}

/**
 * Filter out warm-up repetitions from benchmark runs.
 */
export function excludeWarmupRuns(runs: BenchmarkRun[]): BenchmarkRun[] {
  return runs.filter(r => !r.is_warmup && r.benchmark_accepted);
}

/**
 * Group repeated benchmark runs by tier and model, calculating mean, variance and throughput.
 */
export function groupBenchmarkRuns(runs: BenchmarkRun[]): GroupedBenchmarkStats[] {
  const groups = new Map<string, BenchmarkRun[]>();

  for (const r of runs) {
    const key = `${r.dataset_tier}__${r.model}`;
    if (!groups.has(key)) {
      groups.set(key, []);
    }
    groups.get(key)!.push(r);
  }

  const result: GroupedBenchmarkStats[] = [];

  for (const [key, groupRuns] of groups.entries()) {
    const [datasetTier, model] = key.split('__') as [string, 'linear' | 'logistic'];
    const measured = groupRuns.filter(r => !r.is_warmup);

    const kernelTimes = measured.map(r => r.gpu_regression_ms);
    const wallTimes = measured.map(r => r.total_wall_ms);
    const vpsValues = measured.map(r => r.variants_per_sec_kernel);
    const peakVram = Math.max(...groupRuns.map(r => r.observed_peak_vram_bytes), 0);

    result.push({
      datasetTier,
      model,
      totalRuns: groupRuns.length,
      measuredReps: measured.length,
      kernelMs: {
        mean: computeMean(kernelTimes),
        median: computeMedian(kernelTimes),
        stdDev: computeSampleStdDev(kernelTimes),
        min: kernelTimes.length > 0 ? Math.min(...kernelTimes) : 0,
        max: kernelTimes.length > 0 ? Math.max(...kernelTimes) : 0
      },
      wallMs: {
        mean: computeMean(wallTimes),
        median: computeMedian(wallTimes),
        stdDev: computeSampleStdDev(wallTimes),
        min: wallTimes.length > 0 ? Math.min(...wallTimes) : 0,
        max: wallTimes.length > 0 ? Math.max(...wallTimes) : 0
      },
      throughputVps: {
        mean: computeMean(vpsValues),
        min: vpsValues.length > 0 ? Math.min(...vpsValues) : 0,
        max: vpsValues.length > 0 ? Math.max(...vpsValues) : 0
      },
      peakVramBytes: peakVram
    });
  }

  return result;
}

/**
 * Calculate speedup ratio: baselineTime / acceleratedTime.
 * Returns null if acceleratedTime <= 0 or baselineTime <= 0.
 */
export function computeSpeedup(baselineTimeMs: number, acceleratedTimeMs: number): number | null {
  if (acceleratedTimeMs <= 0 || baselineTimeMs <= 0) return null;
  return baselineTimeMs / acceleratedTimeMs;
}

/**
 * Convert bytes to formatted human-readable decimal units (MB, GB).
 */
export function formatBytesDecimal(bytes: number, decimals = 2): string {
  if (bytes === 0) return '0 B';
  const k = 1000;
  const sizes = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${(bytes / Math.pow(k, i)).toFixed(decimals)} ${sizes[i]}`;
}

/**
 * Convert bytes to binary units (KiB, MiB, GiB).
 */
export function formatBytesBinary(bytes: number, decimals = 2): string {
  if (bytes === 0) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${(bytes / Math.pow(k, i)).toFixed(decimals)} ${sizes[i]}`;
}

/**
 * Format throughput in variants/sec.
 */
export function formatThroughput(vps: number): string {
  if (vps >= 1_000_000) {
    return `${(vps / 1_000_000).toFixed(3)}M variants/s`;
  }
  if (vps >= 1_000) {
    return `${(vps / 1_000).toFixed(1)}k variants/s`;
  }
  return `${vps.toFixed(0)} variants/s`;
}
