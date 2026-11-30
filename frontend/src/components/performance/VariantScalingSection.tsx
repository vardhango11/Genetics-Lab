/**
 * src/components/performance/VariantScalingSection.tsx
 *
 * Dedicated analysis view for Experiment B: Million-Variant Scaling.
 * Evaluates performance as variant count scales to 1,000,000 variants
 * at a fixed cohort size of N=2,048 samples.
 */

import React, { useState, useMemo } from 'react';
import { Dna } from 'lucide-react';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { useTheme } from '@/lib/theme';
import { getChartPalette } from '@/lib/charts/theme';
import type { VariantScalingSummary } from '@/lib/data/types';

export interface VariantScalingSectionProps {
  data?: VariantScalingSummary[];
  className?: string;
}

export const VariantScalingSection: React.FC<VariantScalingSectionProps> = ({
  data = [],
  className = '',
}) => {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);
  const [viewMetric, setViewMetric] = useState<'throughput' | 'runtime'>('throughput');

  const plotData = useMemo(() => {
    if (!data || data.length === 0) return [];

    const isDark = theme === 'dark';
    const xVariants = data.map((d) => d.variants_m);

    if (viewMetric === 'throughput') {
      return [
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Linear GWAS Throughput (v/s)',
          x: xVariants,
          y: data.map((d) => d.linear_throughput_vps),
          line: { color: isDark ? '#ffffff' : '#0a0a0a', width: 2.5 },
          marker: { color: isDark ? '#ffffff' : '#0a0a0a', size: 9 },
        },
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Logistic GWAS Throughput (v/s)',
          x: xVariants,
          y: data.map((d) => d.logistic_throughput_vps),
          line: { color: isDark ? '#737373' : '#525252', width: 2, dash: 'dash' },
          marker: { color: isDark ? '#737373' : '#525252', size: 8 },
        },
      ];
    } else {
      return [
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Linear Kernel Time (ms)',
          x: xVariants,
          y: data.map((d) => d.linear_kernel_ms),
          line: { color: isDark ? '#ffffff' : '#0a0a0a', width: 2.5 },
          marker: { color: isDark ? '#ffffff' : '#0a0a0a', size: 9 },
        },
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Logistic Kernel Time (ms)',
          x: xVariants,
          y: data.map((d) => d.logistic_kernel_ms),
          line: { color: isDark ? '#737373' : '#525252', width: 2, dash: 'dash' },
          marker: { color: isDark ? '#737373' : '#525252', size: 8 },
        },
      ];
    }
  }, [data, viewMetric, theme]);

  return (
    <div
      className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}
    >
      <div className="p-4 md:p-5 border-b border-neutral-200 dark:border-neutral-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Dna className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
            <h3 className="font-mono text-base font-bold text-neutral-950 dark:text-neutral-50 tracking-tight">
              Experiment B: Million-Variant Scaling (M = 250,000 to 1,000,000)
            </h3>
          </div>
          <p className="mt-1 text-xs text-neutral-600 dark:text-neutral-400">
            Fixed cohort load (N = 2,048). Demonstrates throughput saturation surpassing 1,000,000 variants/sec.
          </p>
        </div>

        <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5 text-xs font-mono">
          <button
            onClick={() => setViewMetric('throughput')}
            className={`px-2.5 py-1 rounded-md transition-colors ${
              viewMetric === 'throughput'
                ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                : 'text-neutral-600 dark:text-neutral-400'
            }`}
          >
            Throughput (v/s)
          </button>
          <button
            onClick={() => setViewMetric('runtime')}
            className={`px-2.5 py-1 rounded-md transition-colors ${
              viewMetric === 'runtime'
                ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                : 'text-neutral-600 dark:text-neutral-400'
            }`}
          >
            Runtime (ms)
          </button>
        </div>
      </div>

      <div className="p-4 md:p-5">
        <div className="h-72 w-full">
          <LazyPlotlyChart
            data={plotData}
            layout={{
              xaxis: {
                title: { text: 'Variant Count (M)' },
                gridcolor: palette.grid,
                color: palette.muted,
                tickvals: [250000, 500000, 1000000],
                ticktext: ['250,000', '500,000', '1,000,000'],
              },
              yaxis: {
                title: { text: viewMetric === 'throughput' ? 'Throughput (variants/sec)' : 'Kernel Time (ms)' },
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

        {/* Experiment B Table */}
        <div className="mt-6 overflow-x-auto">
          <table className="w-full text-left font-mono text-xs border border-neutral-200 dark:border-neutral-800">
            <thead className="bg-neutral-100 dark:bg-neutral-800/60 text-neutral-700 dark:text-neutral-300">
              <tr>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800">Variants (M)</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">Linear Kernel (ms)</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right font-semibold">Linear Throughput</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">Logistic Kernel (ms)</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">Logistic Throughput</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">Linear / Logistic Ratio</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-200 dark:divide-neutral-800 text-neutral-800 dark:text-neutral-200">
              {data.map((row) => {
                const ratio = row.logistic_kernel_ms > 0 ? (row.logistic_kernel_ms / row.linear_kernel_ms).toFixed(1) : '—';
                return (
                  <tr key={row.variants_m} className="hover:bg-neutral-50 dark:hover:bg-neutral-800/30">
                    <td className="p-2.5 font-bold">{row.variants_m.toLocaleString()}</td>
                    <td className="p-2.5 text-right font-semibold">{row.linear_kernel_ms.toFixed(1)}</td>
                    <td className="p-2.5 text-right font-bold text-neutral-900 dark:text-neutral-100">
                      {row.linear_throughput_vps.toLocaleString()} v/s
                    </td>
                    <td className="p-2.5 text-right">{row.logistic_kernel_ms.toFixed(1)}</td>
                    <td className="p-2.5 text-right">{row.logistic_throughput_vps.toLocaleString()} v/s</td>
                    <td className="p-2.5 text-right font-mono text-neutral-500 font-semibold">{ratio}× (Logistic / Linear)</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Milestone Callout */}
        <div className="mt-4 p-3 bg-neutral-50 dark:bg-neutral-950/40 border border-neutral-200 dark:border-neutral-800 rounded-lg text-xs font-mono text-neutral-600 dark:text-neutral-400">
          <p>
            <strong>Throughput Saturation Milestone:</strong> At M = 1,000,000 variants, the OLS regression kernel completes in <strong>992.7 ms</strong>, achieving <strong>1,007,353 variants/second</strong>. Logistic regression requires iterative Newton-Raphson re-estimation, operating at ~46.8k v/s (~21.5× runtime ratio compared to closed-form OLS).
          </p>
        </div>
      </div>
    </div>
  );
};
