/**
 * src/components/performance/RepeatedBenchmarkSection.tsx
 *
 * Four-Tier Repeated Benchmarks Analysis.
 * Evaluates 3 measured repetitions per tier (10MB to 1GB) on NVIDIA RTX 2000 Ada.
 * Excludes warmups from aggregate statistics by default with an inspection toggle.
 */

import React, { useState, useMemo } from 'react';
import { Layers, Info, Eye, EyeOff } from 'lucide-react';
import type { BenchmarkRun, ScalingSummaryAllTiers } from '@/lib/data/types';

export interface RepeatedBenchmarkSectionProps {
  repeatedRuns: BenchmarkRun[];
  singlePassRuns?: BenchmarkRun[];
  summary?: ScalingSummaryAllTiers | null;
  className?: string;
}

export const RepeatedBenchmarkSection: React.FC<RepeatedBenchmarkSectionProps> = ({
  repeatedRuns,
  summary,
  className = '',
}) => {
  const [showWarmupInspection, setShowWarmupInspection] = useState<boolean>(false);
  const [activeModel, setActiveModel] = useState<'both' | 'linear' | 'logistic'>('both');

  // Extract warmup runs for separate inspection
  const warmupRuns = useMemo(() => {
    return repeatedRuns.filter((r) => r.is_warmup);
  }, [repeatedRuns]);

  const tiers = summary?.four_tier_repeated_benchmarks || [];

  return (
    <div
      className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}
    >
      {/* Header */}
      <div className="p-4 md:p-5 border-b border-neutral-200 dark:border-neutral-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Layers className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
            <h3 className="font-mono text-base font-bold text-neutral-950 dark:text-neutral-50 tracking-tight">
              Four-Tier Repeated Benchmark Profiling (10MB – 1GB)
            </h3>
          </div>
          <p className="mt-1 text-xs text-neutral-600 dark:text-neutral-400">
            Statistical aggregation over 3 accepted measured repetitions per tier (N = 2,048 samples,
            M from 1,221 to 122,070 variants). Warmup iteration 1 excluded from all averages.
          </p>
        </div>

        {/* View Controls */}
        <div className="flex flex-wrap items-center gap-2.5">
          {/* Model Toggle */}
          <div className="inline-flex p-0.5 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-950 text-xs font-mono">
            <button
              type="button"
              onClick={() => setActiveModel('both')}
              className={`px-2.5 py-1 rounded transition-colors ${
                activeModel === 'both'
                  ? 'bg-white dark:bg-neutral-800 font-bold text-neutral-950 dark:text-neutral-50 shadow-xs'
                  : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-100'
              }`}
            >
              Both Models
            </button>
            <button
              type="button"
              onClick={() => setActiveModel('linear')}
              className={`px-2.5 py-1 rounded transition-colors ${
                activeModel === 'linear'
                  ? 'bg-white dark:bg-neutral-800 font-bold text-neutral-950 dark:text-neutral-50 shadow-xs'
                  : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-100'
              }`}
            >
              Linear OLS
            </button>
            <button
              type="button"
              onClick={() => setActiveModel('logistic')}
              className={`px-2.5 py-1 rounded transition-colors ${
                activeModel === 'logistic'
                  ? 'bg-white dark:bg-neutral-800 font-bold text-neutral-950 dark:text-neutral-50 shadow-xs'
                  : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-100'
              }`}
            >
              Logistic IRLS
            </button>
          </div>

          {/* Warmup Toggle */}
          <button
            type="button"
            onClick={() => setShowWarmupInspection(!showWarmupInspection)}
            className="inline-flex items-center gap-1.5 px-3 py-1 text-xs font-mono rounded-lg border border-neutral-300 dark:border-neutral-700 bg-white dark:bg-neutral-950 hover:bg-neutral-50 dark:hover:bg-neutral-900 text-neutral-700 dark:text-neutral-300 transition-colors cursor-pointer"
          >
            {showWarmupInspection ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
            <span>{showWarmupInspection ? 'Hide Warmups' : 'Inspect Warmups'}</span>
          </button>
        </div>
      </div>

      {/* Main Aggregated Table */}
      <div className="p-4 md:p-5 overflow-x-auto">
        <table className="w-full text-left text-xs font-mono">
          <thead>
            <tr className="border-b border-neutral-200 dark:border-neutral-800 text-neutral-500 uppercase tracking-wider text-[11px]">
              <th className="py-2.5 pr-3">Tier</th>
              <th className="py-2.5 px-2">Payload (MB)</th>
              <th className="py-2.5 px-2 text-right">Variants (M)</th>
              <th className="py-2.5 px-2 text-right">Linear Kernel (ms)</th>
              <th className="py-2.5 px-2 text-right">Linear Wall (ms)</th>
              <th className="py-2.5 px-2 text-right">Linear Throughput</th>
              <th className="py-2.5 px-2 text-right">Logistic Kernel (ms)</th>
              <th className="py-2.5 px-2 text-right">Logistic Wall (ms)</th>
              <th className="py-2.5 px-2 text-right">Logistic Throughput</th>
              <th className="py-2.5 pl-2 text-right">Peak VRAM</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-neutral-100 dark:divide-neutral-800/60">
            {tiers.map((t) => (
              <tr
                key={t.tier}
                className="hover:bg-neutral-50 dark:hover:bg-neutral-800/40 transition-colors"
              >
                <td className="py-2.5 pr-3 font-bold text-neutral-950 dark:text-neutral-50">
                  {t.tier}
                </td>
                <td className="py-2.5 px-2 text-neutral-600 dark:text-neutral-400">
                  {t.raw_size_mb.toFixed(1)} MB
                </td>
                <td className="py-2.5 px-2 text-right font-semibold text-neutral-900 dark:text-neutral-100">
                  {t.variants_m.toLocaleString()}
                </td>

                {/* Linear Stats */}
                <td className="py-2.5 px-2 text-right text-neutral-900 dark:text-neutral-100">
                  <span className="font-bold">{t.linear_kernel_mean_ms.toFixed(2)}</span>
                  <span className="text-[10px] text-neutral-500 block">
                    ± {t.linear_kernel_std_ms.toFixed(2)} (1s)
                  </span>
                </td>
                <td className="py-2.5 px-2 text-right text-neutral-700 dark:text-neutral-300">
                  <span>{t.linear_wall_mean_ms.toFixed(1)}</span>
                  <span className="text-[10px] text-neutral-500 block">
                    ± {t.linear_wall_std_ms.toFixed(1)}
                  </span>
                </td>
                <td className="py-2.5 px-2 text-right text-neutral-900 dark:text-neutral-100">
                  {(t.linear_throughput_vps / 1000).toFixed(1)}k v/s
                </td>

                {/* Logistic Stats */}
                <td className="py-2.5 px-2 text-right text-neutral-900 dark:text-neutral-100">
                  <span className="font-bold">{t.logistic_kernel_mean_ms.toFixed(1)}</span>
                  <span className="text-[10px] text-neutral-500 block">
                    ± {t.logistic_kernel_std_ms.toFixed(1)} (1s)
                  </span>
                </td>
                <td className="py-2.5 px-2 text-right text-neutral-700 dark:text-neutral-300">
                  <span>{t.logistic_wall_mean_ms.toFixed(1)}</span>
                  <span className="text-[10px] text-neutral-500 block">
                    ± {t.logistic_wall_std_ms.toFixed(1)}
                  </span>
                </td>
                <td className="py-2.5 px-2 text-right text-neutral-900 dark:text-neutral-100">
                  {(t.logistic_throughput_vps / 1000).toFixed(1)}k v/s
                </td>

                <td className="py-2.5 pl-2 text-right font-semibold text-neutral-900 dark:text-neutral-100">
                  {t.peak_vram_mib.toFixed(1)} MiB
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Warmup Runs Inspection Table (Toggled) */}
      {showWarmupInspection && (
        <div className="p-4 md:p-5 border-t border-neutral-200 dark:border-neutral-800 bg-neutral-50/60 dark:bg-neutral-950/60 space-y-3">
          <div className="flex items-center justify-between">
            <h4 className="text-xs font-mono uppercase tracking-wider font-bold text-neutral-900 dark:text-neutral-100 flex items-center gap-1.5">
              <Eye className="w-4 h-4" />
              Excluded Warmup Runs (Run 1 / Unaccepted Benchmark Iterations)
            </h4>
            <span className="text-[11px] font-mono text-neutral-500">
              {warmupRuns.length} warmup runs isolated
            </span>
          </div>
          <p className="text-xs text-neutral-600 dark:text-neutral-400 leading-relaxed">
            As standard in high-performance computing protocols, the initial iteration in each benchmark
            tier experiences one-time CUDA driver initialization and PCIe page-table locking overheads.
            These runs are recorded below for complete auditability but excluded from all summary statistics.
          </p>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead>
                <tr className="border-b border-neutral-200 dark:border-neutral-800 text-neutral-500 text-[10px] uppercase">
                  <th className="py-2">Tier</th>
                  <th className="py-2">Model</th>
                  <th className="py-2 text-right">Warmup Wall Time (ms)</th>
                  <th className="py-2 text-right">Warmup Kernel Time (ms)</th>
                  <th className="py-2 text-right">Subsequent Mean Wall (ms)</th>
                  <th className="py-2 text-right">Initial Overhead Delta</th>
                  <th className="py-2 text-center">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-200/60 dark:divide-neutral-800/60">
                {warmupRuns.map((w) => {
                  const match = tiers.find((t) => t.tier.toLowerCase() === w.dataset_tier.toLowerCase());
                  const meanWall =
                    w.model === 'linear'
                      ? match?.linear_wall_mean_ms ?? 0
                      : match?.logistic_wall_mean_ms ?? 0;
                  const delta = w.total_wall_ms - meanWall;

                  return (
                    <tr key={`${w.dataset_tier}_${w.model}_warmup`}>
                      <td className="py-2 font-bold text-neutral-900 dark:text-neutral-100 uppercase">
                        {w.dataset_tier}
                      </td>
                      <td className="py-2 text-neutral-600 dark:text-neutral-400 capitalize">
                        {w.model}
                      </td>
                      <td className="py-2 text-right font-semibold text-neutral-900 dark:text-neutral-100">
                        {w.total_wall_ms.toFixed(2)} ms
                      </td>
                      <td className="py-2 text-right text-neutral-700 dark:text-neutral-300">
                        {w.gpu_regression_ms.toFixed(2)} ms
                      </td>
                      <td className="py-2 text-right text-neutral-500">
                        {meanWall.toFixed(2)} ms
                      </td>
                      <td className="py-2 text-right font-semibold text-neutral-900 dark:text-neutral-100">
                        +{delta > 0 ? delta.toFixed(1) : 0} ms (+{((delta / meanWall) * 100).toFixed(1)}%)
                      </td>
                      <td className="py-2 text-center">
                        <span className="px-2 py-0.5 rounded text-[10px] bg-neutral-200 dark:bg-neutral-800 text-neutral-700 dark:text-neutral-300">
                          WARMUP (EXCLUDED)
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Methodological Transparency Note */}
      <div className="p-4 md:p-5 border-t border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-950/50 text-xs text-neutral-600 dark:text-neutral-400 leading-relaxed flex items-start gap-2.5">
        <Info className="w-4 h-4 text-neutral-500 shrink-0 mt-0.5" />
        <div>
          <strong className="text-neutral-900 dark:text-neutral-100">Statistical Variance & Dispersion Definition:</strong>{' '}
          All error margins reported as ± values represent the <strong>sample standard deviation (s = √(1/(n-1) ∑(x_i - x̄)²))</strong> computed
          across the 3 accepted measurement repetitions. They describe empirical run-to-run execution variance on the
          workstation hardware, and are <em>not</em> inferential confidence intervals.
        </div>
      </div>
    </div>
  );
};
