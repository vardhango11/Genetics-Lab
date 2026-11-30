/**
 * src/components/validation/ErrorDistributionSection.tsx
 *
 * Visualizes numerical divergence between GPU and CPU outputs.
 * Provides ranked error plots (with safe zero handling on log scale),
 * error distribution histograms, and rigorous summary error metrics.
 */

import React, { useState, useMemo } from 'react';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { useTheme } from '@/lib/theme';
import { getChartPalette } from '@/lib/charts/theme';
import type { ValidationRecord } from '@/lib/data/types';
import { computeMean, computeMedian } from '@/lib/statistics/descriptive';
import { computeRMSE } from '@/lib/statistics/validation';

export type ErrorMetricType = 'abs_beta_err' | 'abs_se_err' | 'abs_stat_err' | 'p_log_diff';

export interface ErrorDistributionSectionProps {
  records: ValidationRecord[];
  className?: string;
}

export const ErrorDistributionSection: React.FC<ErrorDistributionSectionProps> = ({
  records,
  className = '',
}) => {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);

  const [activeMetric, setActiveMetric] = useState<ErrorMetricType>('abs_beta_err');
  const [chartType, setChartType] = useState<'ranked' | 'histogram'>('ranked');

  // Compute error metrics for currently selected metric
  const errorStats = useMemo(() => {
    if (records.length === 0) {
      return { max: 0, mean: 0, median: 0, rmse: 0 };
    }
    const values = records.map((r) => r[activeMetric]).filter(Number.isFinite);
    return {
      max: Math.max(...values),
      mean: computeMean(values) || 0,
      median: computeMedian(values) || 0,
      rmse: computeRMSE(values),
    };
  }, [records, activeMetric]);

  const metricLabel = useMemo(() => {
    switch (activeMetric) {
      case 'abs_beta_err':
        return 'Effect Size Absolute Error (|Δβ|)';
      case 'abs_se_err':
        return 'Standard Error Absolute Error (|ΔSE|)';
      case 'abs_stat_err':
        return 'Test Statistic Absolute Error (|ΔStat|)';
      case 'p_log_diff':
        return 'P-Value Log₁₀ Difference (|Δlog₁₀ p|)';
    }
  }, [activeMetric]);

  const plotData = useMemo(() => {
    const isDark = theme === 'dark';
    if (records.length === 0) return [];

    if (chartType === 'ranked') {
      // Sort records by error descending
      const sorted = [...records].sort((a, b) => b[activeMetric] - a[activeMetric]);

      // Safe floor for log scale visualization (if val <= 0, clamp to 1e-16)
      const yValues = sorted.map((r) => {
        const val = r[activeMetric];
        return val > 0 ? val : 1e-16;
      });

      const hoverText = sorted.map(
        (r, i) =>
          `Rank #${i + 1}: <b>${r.variant_id}</b> (${r.model_type})<br>` +
          `Exact Error: ${r[activeMetric].toExponential(4)}<br>` +
          `Causal: ${r.is_causal ? 'Yes' : 'No'}`
      );

      return [
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Ranked Error',
          x: sorted.map((_, i) => i + 1),
          y: yValues,
          text: hoverText,
          hoverinfo: 'text',
          line: { color: isDark ? '#ffffff' : '#0a0a0a', width: 1.5 },
          marker: {
            color: isDark ? '#ffffff' : '#0a0a0a',
            size: 6,
          },
        },
      ];
    } else {
      // Histogram representation
      const values = records.map((r) => r[activeMetric]);
      return [
        {
          type: 'histogram',
          x: values,
          name: 'Records Count',
          marker: {
            color: isDark ? '#525252' : '#a3a3a3',
            line: { color: isDark ? '#ffffff' : '#0a0a0a', width: 1 },
          },
          autobinx: true,
        },
      ];
    }
  }, [records, activeMetric, chartType, theme]);

  return (
    <div className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}>
      <div className="p-4 md:p-5 border-b border-neutral-200 dark:border-neutral-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h3 className="font-mono text-sm font-bold text-neutral-950 dark:text-neutral-50 tracking-tight">
            Numerical Error Distribution & Magnitude Analysis
          </h3>
          <p className="mt-0.5 text-xs text-neutral-600 dark:text-neutral-400">
            Quantifying IEEE 754 single-precision CUDA divergences against double-precision Statsmodels.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Metric Selector */}
          <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5 text-xs font-mono">
            <button
              onClick={() => setActiveMetric('abs_beta_err')}
              className={`px-2 py-1 rounded-md transition-colors ${
                activeMetric === 'abs_beta_err'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              |Δβ|
            </button>
            <button
              onClick={() => setActiveMetric('abs_se_err')}
              className={`px-2 py-1 rounded-md transition-colors ${
                activeMetric === 'abs_se_err'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              |ΔSE|
            </button>
            <button
              onClick={() => setActiveMetric('abs_stat_err')}
              className={`px-2 py-1 rounded-md transition-colors ${
                activeMetric === 'abs_stat_err'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              |ΔStat|
            </button>
            <button
              onClick={() => setActiveMetric('p_log_diff')}
              className={`px-2 py-1 rounded-md transition-colors ${
                activeMetric === 'p_log_diff'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              |Δlog₁₀ p|
            </button>
          </div>

          {/* Plot Type */}
          <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5 text-xs font-mono">
            <button
              onClick={() => setChartType('ranked')}
              className={`px-2.5 py-1 rounded-md transition-colors ${
                chartType === 'ranked'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Ranked (Log)
            </button>
            <button
              onClick={() => setChartType('histogram')}
              className={`px-2.5 py-1 rounded-md transition-colors ${
                chartType === 'histogram'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Histogram
            </button>
          </div>
        </div>
      </div>

      <div className="p-4 md:p-5 space-y-5">
        {/* Metric Overview Row */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono">
          <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-800/30">
            <div className="text-[10px] uppercase text-neutral-500">Max Error</div>
            <div className="mt-1 font-bold text-sm text-neutral-900 dark:text-neutral-100 truncate">
              {errorStats.max.toExponential(3)}
            </div>
          </div>
          <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-800/30">
            <div className="text-[10px] uppercase text-neutral-500">Mean Abs Error (MAE)</div>
            <div className="mt-1 font-bold text-sm text-neutral-900 dark:text-neutral-100 truncate">
              {errorStats.mean.toExponential(3)}
            </div>
          </div>
          <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-800/30">
            <div className="text-[10px] uppercase text-neutral-500">Median Abs Error</div>
            <div className="mt-1 font-bold text-sm text-neutral-900 dark:text-neutral-100 truncate">
              {errorStats.median.toExponential(3)}
            </div>
          </div>
          <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-800/30">
            <div className="text-[10px] uppercase text-neutral-500">Root Mean Sq Error (RMSE)</div>
            <div className="mt-1 font-bold text-sm text-neutral-900 dark:text-neutral-100 truncate">
              {errorStats.rmse.toExponential(3)}
            </div>
          </div>
        </div>

        {/* Plotly Chart */}
        <div className="h-80 w-full">
          <LazyPlotlyChart
            data={plotData}
            layout={{
              xaxis: {
                title: { text: chartType === 'ranked' ? 'Variant Rank (Descending Error)' : metricLabel },
                gridcolor: palette.grid,
                color: palette.muted,
              },
              yaxis: {
                title: { text: chartType === 'ranked' ? `${metricLabel} (Log Scale)` : 'Variant Frequency' },
                type: chartType === 'ranked' ? 'log' : 'linear',
                gridcolor: palette.grid,
                color: palette.muted,
                autorange: true,
              },
              margin: { t: 25, r: 25, b: 65, l: 80 },
              showlegend: false,
            }}
          />
        </div>

        <div className="pt-2 text-[11px] font-mono text-neutral-500">
          Note: In ranked log mode, values with zero recorded discrepancy are clamped to 10⁻¹⁶ for visual clarity without affecting numerical metrics.
        </div>
      </div>
    </div>
  );
};
