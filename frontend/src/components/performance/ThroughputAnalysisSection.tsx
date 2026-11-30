/**
 * src/components/performance/ThroughputAnalysisSection.tsx
 *
 * Interactive throughput analysis for variants/second and observations/second.
 * Compares CUDA Kernel Throughput vs Wall-Clock Throughput across models and workload scales.
 */

import React, { useState, useMemo } from 'react';
import { Zap } from 'lucide-react';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { useTheme } from '@/lib/theme';
import { getChartPalette } from '@/lib/charts/theme';
import type { ScalingSummaryAllTiers } from '@/lib/data/types';

export interface ThroughputAnalysisSectionProps {
  summary?: ScalingSummaryAllTiers | null;
  className?: string;
}

export const ThroughputAnalysisSection: React.FC<ThroughputAnalysisSectionProps> = ({
  summary,
  className = '',
}) => {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);

  const [metricType, setMetricType] = useState<'variants' | 'observations'>('variants');
  const [timingScope, setTimingScope] = useState<'kernel' | 'wall'>('kernel');

  // Combine standard 4 tiers with large scale tiers
  const combinedTiers = useMemo(() => {
    const fourTiers = summary?.four_tier_repeated_benchmarks || [];
    const largeScale = summary?.large_scale_scaling || [];

    const list = [...fourTiers.map(t => ({
      tier: t.tier,
      payloadMb: t.raw_size_mb,
      variants: t.variants_m,
      samples: t.samples_n,
      linearKernelVps: t.linear_throughput_vps,
      linearWallVps: (t.variants_m / (t.linear_wall_mean_ms / 1000)),
      logisticKernelVps: t.logistic_throughput_vps,
      logisticWallVps: (t.variants_m / (t.logistic_wall_mean_ms / 1000)),
    }))];

    if (largeScale.length > 0) {
      for (const ls of largeScale) {
        list.push({
          tier: ls.tier,
          payloadMb: ls.tier === '10GB' ? 10000 : 50000,
          variants: ls.variants_m,
          samples: ls.samples_n,
          linearKernelVps: ls.linear_throughput_vps,
          linearWallVps: ls.variants_m / ls.linear_wall_s,
          logisticKernelVps: ls.logistic_throughput_vps,
          logisticWallVps: ls.variants_m / ls.logistic_wall_s,
        });
      }
    }

    return list;
  }, [summary]);

  // Generate Plotly traces
  const plotData = useMemo(() => {
    const isDark = theme === 'dark';
    const xLabels = combinedTiers.map(t => t.tier);

    const getVal = (vps: number, samples: number) => {
      return metricType === 'variants' ? vps : vps * samples;
    };

    const linearY = combinedTiers.map(t =>
      getVal(timingScope === 'kernel' ? t.linearKernelVps : t.linearWallVps, t.samples)
    );

    const logisticY = combinedTiers.map(t =>
      getVal(timingScope === 'kernel' ? t.logisticKernelVps : t.logisticWallVps, t.samples)
    );

    return [
      {
        type: 'bar',
        name: `Linear GWAS (OLS) — ${timingScope === 'kernel' ? 'Kernel' : 'Wall'}`,
        x: xLabels,
        y: linearY,
        marker: { color: isDark ? '#ffffff' : '#0a0a0a' },
      },
      {
        type: 'bar',
        name: `Logistic GWAS (IRLS) — ${timingScope === 'kernel' ? 'Kernel' : 'Wall'}`,
        x: xLabels,
        y: logisticY,
        marker: { color: isDark ? '#737373' : '#525252' },
      },
    ];
  }, [combinedTiers, metricType, timingScope, theme]);

  return (
    <div
      className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}
    >
      <div className="p-4 md:p-5 border-b border-neutral-200 dark:border-neutral-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Zap className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
            <h3 className="font-mono text-base font-bold text-neutral-950 dark:text-neutral-50 tracking-tight">
              Throughput Scaling (Variants & Observations / sec)
            </h3>
          </div>
          <p className="mt-1 text-xs text-neutral-600 dark:text-neutral-400">
            Computational processing rate across tiers from 10MB to 50GB (M from 1,221 to 6,103,516 variants).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Metric Type */}
          <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5 text-xs font-mono">
            <button
              onClick={() => setMetricType('variants')}
              className={`px-2.5 py-1 rounded-md transition-colors ${
                metricType === 'variants'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Variants / sec
            </button>
            <button
              onClick={() => setMetricType('observations')}
              className={`px-2.5 py-1 rounded-md transition-colors ${
                metricType === 'observations'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Observations / sec
            </button>
          </div>

          {/* Timing Scope */}
          <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5 text-xs font-mono">
            <button
              onClick={() => setTimingScope('kernel')}
              className={`px-2.5 py-1 rounded-md transition-colors ${
                timingScope === 'kernel'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Kernel Only
            </button>
            <button
              onClick={() => setTimingScope('wall')}
              className={`px-2.5 py-1 rounded-md transition-colors ${
                timingScope === 'wall'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Total Wall-Clock
            </button>
          </div>
        </div>
      </div>

      <div className="p-4 md:p-5">
        <div className="h-80 w-full">
          <LazyPlotlyChart
            data={plotData}
            layout={{
              barmode: 'group',
              xaxis: {
                title: { text: 'Workload Tier (10MB to 50GB)' },
                gridcolor: palette.grid,
                color: palette.muted,
              },
              yaxis: {
                title: {
                  text: metricType === 'variants'
                    ? `Variants / sec (${timingScope})`
                    : `Observations / sec (${timingScope})`,
                },
                gridcolor: palette.grid,
                color: palette.muted,
              },
              margin: { t: 20, r: 20, b: 50, l: 75 },
              legend: {
                orientation: 'h',
                y: -0.22,
                x: 0,
                font: { size: 11, color: palette.muted },
              },
            }}
          />
        </div>

        {/* Throughput Highlights Cards */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mt-6">
          <div className="p-3.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/30 rounded-lg">
            <div className="text-[11px] font-mono uppercase tracking-wider text-neutral-500">Peak Linear Throughput</div>
            <div className="mt-1 font-mono text-xl font-bold text-neutral-900 dark:text-neutral-100">
              1,012,352 <span className="text-xs font-normal text-neutral-500">variants/s</span>
            </div>
            <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
              50GB workload (6,103,516 variants, N=2,048)
            </div>
          </div>

          <div className="p-3.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/30 rounded-lg">
            <div className="text-[11px] font-mono uppercase tracking-wider text-neutral-500">Peak Logistic Throughput</div>
            <div className="mt-1 font-mono text-xl font-bold text-neutral-900 dark:text-neutral-100">
              48,887 <span className="text-xs font-normal text-neutral-500">variants/s</span>
            </div>
            <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
              Exp B 250k variants (IRLS multi-iteration convergence)
            </div>
          </div>

          <div className="p-3.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/30 rounded-lg">
            <div className="text-[11px] font-mono uppercase tracking-wider text-neutral-500">Max Observation Rate</div>
            <div className="mt-1 font-mono text-xl font-bold text-neutral-900 dark:text-neutral-100">
              2.073 × 10⁹ <span className="text-xs font-normal text-neutral-500">obs/s</span>
            </div>
            <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
              1.012M v/s × 2,048 subjects = 2.07B genotype evaluations/s
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
