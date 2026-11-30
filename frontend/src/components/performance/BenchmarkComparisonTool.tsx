/**
 * src/components/performance/BenchmarkComparisonTool.tsx
 *
 * Interactive pairwise comparison between benchmark configurations.
 * Calculates runtime ratios and throughput deltas with rigorous scientific qualification
 * (labeled "Runtime Ratio" / "Throughput Delta", avoiding misleading "speedup" terminology).
 */

import React, { useState, useMemo } from 'react';
import { GitCompare, ShieldAlert } from 'lucide-react';
import type { BenchmarkRun } from '@/lib/data/types';

export interface BenchmarkComparisonToolProps {
  runs: BenchmarkRun[];
  className?: string;
}

export const BenchmarkComparisonTool: React.FC<BenchmarkComparisonToolProps> = ({
  runs,
  className = '',
}) => {
  // Use measured accepted runs
  const validRuns = useMemo(() => {
    return runs.filter((r) => !r.is_warmup && r.benchmark_accepted);
  }, [runs]);

  const [runAId, setRunAId] = useState<string>(validRuns[0]?.run_id || '');
  const [runBId, setRunBId] = useState<string>(validRuns[validRuns.length - 1]?.run_id || '');

  const runA = useMemo(() => validRuns.find((r) => r.run_id === runAId), [validRuns, runAId]);
  const runB = useMemo(() => validRuns.find((r) => r.run_id === runBId), [validRuns, runBId]);

  // Comparison metrics
  const comparison = useMemo(() => {
    if (!runA || !runB) return null;

    const kernelRatio = runA.gpu_regression_ms > 0
      ? (runB.gpu_regression_ms / runA.gpu_regression_ms)
      : null;

    const wallRatio = runA.total_wall_ms > 0
      ? (runB.total_wall_ms / runA.total_wall_ms)
      : null;

    const throughputRatio = runA.variants_per_sec_kernel > 0
      ? (runB.variants_per_sec_kernel / runA.variants_per_sec_kernel)
      : null;

    const vramDeltaBytes = runB.observed_peak_vram_bytes - runA.observed_peak_vram_bytes;

    return {
      kernelRatio,
      wallRatio,
      throughputRatio,
      vramDeltaBytes,
    };
  }, [runA, runB]);

  return (
    <div
      className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}
    >
      <div className="p-4 md:p-5 border-b border-neutral-200 dark:border-neutral-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <GitCompare className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
            <h3 className="font-mono text-base font-bold text-neutral-950 dark:text-neutral-50 tracking-tight">
              Pairwise Benchmark Comparison Tool
            </h3>
          </div>
          <p className="mt-1 text-xs text-neutral-600 dark:text-neutral-400">
            Compare two experimental runs to evaluate empirical runtime ratios, throughput differences, and memory changes.
          </p>
        </div>

        <div className="text-xs font-mono text-neutral-500">
          Comparing Measured Runs (No Warmup)
        </div>
      </div>

      <div className="p-4 md:p-5 space-y-6">
        {/* Run Selectors */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="space-y-2">
            <label className="block text-xs font-mono font-bold text-neutral-700 dark:text-neutral-300 uppercase tracking-wider">
              Baseline / Reference Configuration (Run A)
            </label>
            <select
              value={runAId}
              onChange={(e) => setRunAId(e.target.value)}
              className="w-full px-3 py-2 bg-neutral-50 dark:bg-neutral-800 border border-neutral-200 dark:border-neutral-700 rounded-lg text-xs font-mono text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-1 focus:ring-neutral-400"
            >
              {validRuns.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.dataset_tier} — {r.model.toUpperCase()} (Run {r.repetition_index}) [N={r.sample_count}, M={r.analyzed_variants}]
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-2">
            <label className="block text-xs font-mono font-bold text-neutral-700 dark:text-neutral-300 uppercase tracking-wider">
              Comparison Target Configuration (Run B)
            </label>
            <select
              value={runBId}
              onChange={(e) => setRunBId(e.target.value)}
              className="w-full px-3 py-2 bg-neutral-50 dark:bg-neutral-800 border border-neutral-200 dark:border-neutral-700 rounded-lg text-xs font-mono text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-1 focus:ring-neutral-400"
            >
              {validRuns.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.dataset_tier} — {r.model.toUpperCase()} (Run {r.repetition_index}) [N={r.sample_count}, M={r.analyzed_variants}]
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Comparison Dashboard */}
        {runA && runB && comparison && (
          <div className="space-y-4">
            <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
              {/* Kernel Runtime Ratio */}
              <div className="p-3.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/40 rounded-lg">
                <div className="text-[10px] font-mono uppercase text-neutral-500">Kernel Runtime Ratio</div>
                <div className="mt-1 font-mono text-xl font-bold text-neutral-900 dark:text-neutral-100">
                  {comparison.kernelRatio !== null ? `${comparison.kernelRatio.toFixed(2)}×` : '—'}
                </div>
                <div className="text-[11px] font-mono text-neutral-500 mt-1">
                  {runA.gpu_regression_ms.toFixed(1)} ms → {runB.gpu_regression_ms.toFixed(1)} ms
                </div>
              </div>

              {/* Wall Time Ratio */}
              <div className="p-3.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/40 rounded-lg">
                <div className="text-[10px] font-mono uppercase text-neutral-500">Wall-Clock Ratio</div>
                <div className="mt-1 font-mono text-xl font-bold text-neutral-900 dark:text-neutral-100">
                  {comparison.wallRatio !== null ? `${comparison.wallRatio.toFixed(2)}×` : '—'}
                </div>
                <div className="text-[11px] font-mono text-neutral-500 mt-1">
                  {runA.total_wall_ms.toFixed(1)} ms → {runB.total_wall_ms.toFixed(1)} ms
                </div>
              </div>

              {/* Throughput Ratio */}
              <div className="p-3.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/40 rounded-lg">
                <div className="text-[10px] font-mono uppercase text-neutral-500">Throughput Ratio</div>
                <div className="mt-1 font-mono text-xl font-bold text-neutral-900 dark:text-neutral-100">
                  {comparison.throughputRatio !== null ? `${comparison.throughputRatio.toFixed(2)}×` : '—'}
                </div>
                <div className="text-[11px] font-mono text-neutral-500 mt-1">
                  {Math.round(runA.variants_per_sec_kernel).toLocaleString()} → {Math.round(runB.variants_per_sec_kernel).toLocaleString()} v/s
                </div>
              </div>

              {/* VRAM Delta */}
              <div className="p-3.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/40 rounded-lg">
                <div className="text-[10px] font-mono uppercase text-neutral-500">Peak VRAM Delta</div>
                <div className="mt-1 font-mono text-xl font-bold text-neutral-900 dark:text-neutral-100">
                  {comparison.vramDeltaBytes >= 0 ? '+' : ''}
                  {(comparison.vramDeltaBytes / (1024 * 1024)).toFixed(1)} MiB
                </div>
                <div className="text-[11px] font-mono text-neutral-500 mt-1">
                  {(runA.observed_peak_vram_bytes / (1024 * 1024)).toFixed(1)} → {(runB.observed_peak_vram_bytes / (1024 * 1024)).toFixed(1)} MiB
                </div>
              </div>
            </div>

            {/* Scientific Qualification Warning */}
            <div className="p-3 bg-neutral-50 dark:bg-neutral-950/40 border border-neutral-200 dark:border-neutral-800 rounded-lg text-xs font-mono text-neutral-600 dark:text-neutral-400 flex items-start gap-2">
              <ShieldAlert className="w-4 h-4 text-neutral-500 shrink-0 mt-0.5" />
              <p>
                <strong>Scientific Labeling Qualification:</strong> Ratios reflect relative execution duration (T_B / T_A) between two specific laboratory configurations. They must not be conflated with CPU-to-GPU speedup factors unless comparing identical algorithms and problem dimensions against an established CPU baseline.
              </p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
