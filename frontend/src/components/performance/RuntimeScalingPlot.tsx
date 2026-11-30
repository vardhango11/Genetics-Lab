/**
 * src/components/performance/RuntimeScalingPlot.tsx
 *
 * Primary interactive Plotly visualization for execution runtime scaling.
 * Supports Wall-Clock vs CUDA Kernel, Linear vs Logarithmic scale, and Model filters.
 */

import React, { useState, useMemo } from 'react';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { useTheme } from '@/lib/theme';
import { getChartPalette } from '@/lib/charts/theme';
import type { ScalingSummaryAllTiers } from '@/lib/data/types';

export interface RuntimeScalingPlotProps {
  summary?: ScalingSummaryAllTiers | null;
  className?: string;
}

export const RuntimeScalingPlot: React.FC<RuntimeScalingPlotProps> = ({
  summary,
  className = '',
}) => {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);

  const [timingMetric, setTimingMetric] = useState<'kernel' | 'wall'>('kernel');
  const [scaleType, setScaleType] = useState<'linear' | 'log'>('linear');
  const [modelFilter, setModelFilter] = useState<'both' | 'linear' | 'logistic'>('both');

  // Plotly data series
  const plotData = useMemo(() => {
    const tiers = summary?.four_tier_repeated_benchmarks || [];
    if (!tiers || tiers.length === 0) return [];

    const isDark = theme === 'dark';
    const xPayloadMb = tiers.map((t) => t.raw_size_mb);

    const traces: Record<string, unknown>[] = [];

    // 1. Linear GWAS Trace
    if (modelFilter === 'both' || modelFilter === 'linear') {
      const yValues = timingMetric === 'kernel'
        ? tiers.map((t) => t.linear_kernel_mean_ms)
        : tiers.map((t) => t.linear_wall_mean_ms);

      const yErrors = timingMetric === 'kernel'
        ? tiers.map((t) => t.linear_kernel_std_ms)
        : tiers.map((t) => t.linear_wall_std_ms);

      traces.push({
        type: 'scatter',
        mode: 'lines+markers',
        name: `Linear GWAS (OLS) — ${timingMetric === 'kernel' ? 'Kernel' : 'Wall'}`,
        x: xPayloadMb,
        y: yValues,
        error_y: {
          type: 'data',
          array: yErrors,
          visible: true,
          thickness: 1.5,
          width: 5,
          color: isDark ? '#ffffff' : '#000000',
        },
        line: {
          color: isDark ? '#ffffff' : '#000000',
          width: 2.5,
        },
        marker: {
          symbol: 'circle',
          size: 8,
          color: isDark ? '#ffffff' : '#000000',
        },
        hoverinfo: 'text',
        text: tiers.map(
          (t, i) =>
            `<b>Tier: ${t.tier} (${t.raw_size_mb} MB)</b><br>` +
            `Model: Linear OLS<br>` +
            `Variants: ${t.variants_m.toLocaleString()} | Samples: 2,048<br>` +
            `${timingMetric === 'kernel' ? 'CUDA Kernel' : 'Wall-Clock'}: ${yValues[i].toFixed(2)} ms (±${yErrors[i].toFixed(2)} s.d.)<br>` +
            `Throughput: ${(t.linear_throughput_vps / 1000).toFixed(1)}k variants/s`
        ),
      });
    }

    // 2. Logistic GWAS Trace
    if (modelFilter === 'both' || modelFilter === 'logistic') {
      const yValues = timingMetric === 'kernel'
        ? tiers.map((t) => t.logistic_kernel_mean_ms)
        : tiers.map((t) => t.logistic_wall_mean_ms);

      const yErrors = timingMetric === 'kernel'
        ? tiers.map((t) => t.logistic_kernel_std_ms)
        : tiers.map((t) => t.logistic_wall_std_ms);

      traces.push({
        type: 'scatter',
        mode: 'lines+markers',
        name: `Logistic GWAS (IRLS) — ${timingMetric === 'kernel' ? 'Kernel' : 'Wall'}`,
        x: xPayloadMb,
        y: yValues,
        error_y: {
          type: 'data',
          array: yErrors,
          visible: true,
          thickness: 1.5,
          width: 5,
          color: isDark ? '#a3a3a3' : '#737373',
        },
        line: {
          color: isDark ? '#a3a3a3' : '#737373',
          width: 2,
          dash: 'dash',
        },
        marker: {
          symbol: 'diamond',
          size: 8,
          color: isDark ? '#a3a3a3' : '#737373',
        },
        hoverinfo: 'text',
        text: tiers.map(
          (t, i) =>
            `<b>Tier: ${t.tier} (${t.raw_size_mb} MB)</b><br>` +
            `Model: Logistic IRLS<br>` +
            `Variants: ${t.variants_m.toLocaleString()} | Samples: 2,048<br>` +
            `${timingMetric === 'kernel' ? 'CUDA Kernel' : 'Wall-Clock'}: ${yValues[i].toFixed(2)} ms (±${yErrors[i].toFixed(2)} s.d.)<br>` +
            `Throughput: ${(t.logistic_throughput_vps / 1000).toFixed(1)}k variants/s`
        ),
      });
    }

    return traces;
  }, [summary, timingMetric, modelFilter, theme]);

  const plotLayout = useMemo(() => {
    return {
      title: {
        text: `Execution Runtime vs Workload Payload Size (10MB – 1GB)`,
        font: { size: 13, family: 'monospace', color: palette.primary },
        x: 0.05,
      },
      height: 380,
      margin: { l: 65, r: 25, t: 45, b: 50 },
      paper_bgcolor: 'transparent',
      plot_bgcolor: 'transparent',
      xaxis: {
        title: {
          text: 'Numerical Workload Size (MB of Genotype Matrix)',
          font: { size: 11, family: 'monospace', color: palette.secondary },
        },
        type: scaleType === 'log' ? ('log' as const) : ('linear' as const),
        tickvals: [10, 100, 250, 1000],
        ticktext: ['10 MB', '100 MB', '250 MB', '1,000 MB (1GB)'],
        tickfont: { family: 'monospace', size: 10, color: palette.secondary },
        gridcolor: palette.grid,
        linecolor: palette.border,
      },
      yaxis: {
        title: {
          text: `Execution Time (${timingMetric === 'kernel' ? 'Kernel Time' : 'Wall-Clock Time'} in ms)`,
          font: { size: 11, family: 'monospace', color: palette.secondary },
        },
        type: scaleType === 'log' ? ('log' as const) : ('linear' as const),
        tickfont: { family: 'monospace', size: 10, color: palette.secondary },
        gridcolor: palette.grid,
        linecolor: palette.border,
      },
      legend: {
        orientation: 'h' as const,
        x: 0.05,
        y: 1.15,
        font: { size: 10, family: 'monospace' },
      },
    };
  }, [palette, scaleType, timingMetric]);

  return (
    <div
      className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}
    >
      {/* Controls Bar */}
      <div className="p-4 border-b border-neutral-200 dark:border-neutral-800 flex flex-wrap items-center justify-between gap-3">
        {/* Metric Switcher */}
        <div className="flex items-center gap-1.5">
          <span className="text-xs font-mono uppercase text-neutral-500 mr-1">Metric:</span>
          <div className="inline-flex p-0.5 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-950 text-xs font-mono">
            <button
              type="button"
              onClick={() => setTimingMetric('kernel')}
              className={`px-3 py-1 rounded transition-colors ${
                timingMetric === 'kernel'
                  ? 'bg-white dark:bg-neutral-800 font-bold text-neutral-950 dark:text-neutral-50 shadow-xs'
                  : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-100'
              }`}
            >
              CUDA Kernel Time
            </button>
            <button
              type="button"
              onClick={() => setTimingMetric('wall')}
              className={`px-3 py-1 rounded transition-colors ${
                timingMetric === 'wall'
                  ? 'bg-white dark:bg-neutral-800 font-bold text-neutral-950 dark:text-neutral-50 shadow-xs'
                  : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-100'
              }`}
            >
              End-to-End Wall Time
            </button>
          </div>
        </div>

        {/* Scale Switcher */}
        <div className="flex items-center gap-1.5">
          <span className="text-xs font-mono uppercase text-neutral-500 mr-1">Scale:</span>
          <div className="inline-flex p-0.5 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-950 text-xs font-mono">
            <button
              type="button"
              onClick={() => setScaleType('linear')}
              className={`px-2.5 py-1 rounded transition-colors ${
                scaleType === 'linear'
                  ? 'bg-white dark:bg-neutral-800 font-bold text-neutral-950 dark:text-neutral-50 shadow-xs'
                  : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-100'
              }`}
            >
              Linear Scale
            </button>
            <button
              type="button"
              onClick={() => setScaleType('log')}
              className={`px-2.5 py-1 rounded transition-colors ${
                scaleType === 'log'
                  ? 'bg-white dark:bg-neutral-800 font-bold text-neutral-950 dark:text-neutral-50 shadow-xs'
                  : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-100'
              }`}
            >
              Logarithmic Scale
            </button>
          </div>
        </div>

        {/* Algorithm Switcher */}
        <div className="flex items-center gap-1.5">
          <span className="text-xs font-mono uppercase text-neutral-500 mr-1">Algorithm:</span>
          <div className="inline-flex p-0.5 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-950 text-xs font-mono">
            <button
              type="button"
              onClick={() => setModelFilter('both')}
              className={`px-2.5 py-1 rounded transition-colors ${
                modelFilter === 'both'
                  ? 'bg-white dark:bg-neutral-800 font-bold text-neutral-950 dark:text-neutral-50 shadow-xs'
                  : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-100'
              }`}
            >
              Both
            </button>
            <button
              type="button"
              onClick={() => setModelFilter('linear')}
              className={`px-2.5 py-1 rounded transition-colors ${
                modelFilter === 'linear'
                  ? 'bg-white dark:bg-neutral-800 font-bold text-neutral-950 dark:text-neutral-50 shadow-xs'
                  : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-100'
              }`}
            >
              Linear OLS
            </button>
            <button
              type="button"
              onClick={() => setModelFilter('logistic')}
              className={`px-2.5 py-1 rounded transition-colors ${
                modelFilter === 'logistic'
                  ? 'bg-white dark:bg-neutral-800 font-bold text-neutral-950 dark:text-neutral-50 shadow-xs'
                  : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-100'
              }`}
            >
              Logistic IRLS
            </button>
          </div>
        </div>
      </div>

      {/* Chart Canvas */}
      <div className="p-4">
        <LazyPlotlyChart data={plotData} layout={plotLayout} />
      </div>
    </div>
  );
};
