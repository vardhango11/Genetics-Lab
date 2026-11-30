/**
 * src/components/statistics-lab/DescriptiveStatsTool.tsx
 *
 * Tool 1: Descriptive Statistics Explorer.
 * Analyzes authoritative research series or custom educational inputs,
 * displaying sample vs population dispersion, five-number summary,
 * and interactive Plotly histogram and box plots.
 */

import React, { useState, useMemo } from 'react';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { useTheme } from '@/lib/theme';
import { getChartPalette } from '@/lib/charts/theme';
import { Card } from '@/components/ui/Card';
import { computeSummaryStatistics } from '@/lib/statistics/descriptive';
import type { GWASVariantResult, ValidationRecord } from '@/lib/data/types';

export interface DescriptiveStatsToolProps {
  linearResults?: GWASVariantResult[];
  logisticResults?: GWASVariantResult[];
  validationRecords?: ValidationRecord[];
  className?: string;
}

type SeriesChoice =
  | 'linear_p'
  | 'logistic_p'
  | 'linear_beta'
  | 'logistic_beta'
  | 'linear_se'
  | 'validation_beta_err'
  | 'custom';

export const DescriptiveStatsTool: React.FC<DescriptiveStatsToolProps> = ({
  linearResults = [],
  logisticResults = [],
  validationRecords = [],
  className = '',
}) => {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);

  const [seriesChoice, setSeriesChoice] = useState<SeriesChoice>('linear_p');
  const [customText, setCustomText] = useState<string>('0.002, 0.015, 0.048, 0.12, 0.25, 0.38, 0.52, 0.67, 0.81, 0.94');
  const [chartMode, setChartMode] = useState<'histogram' | 'box'>('histogram');

  // Extract numbers based on choice
  const numbers: number[] = useMemo(() => {
    switch (seriesChoice) {
      case 'linear_p':
        return linearResults.map((r) => r.p_value).filter(Number.isFinite);
      case 'logistic_p':
        return logisticResults.map((r) => r.p_value).filter(Number.isFinite);
      case 'linear_beta':
        return linearResults.map((r) => r.effect_beta).filter(Number.isFinite);
      case 'logistic_beta':
        return logisticResults.map((r) => r.effect_beta).filter(Number.isFinite);
      case 'linear_se':
        return linearResults.map((r) => r.standard_error).filter(Number.isFinite);
      case 'validation_beta_err':
        return validationRecords.map((r) => r.abs_beta_err).filter(Number.isFinite);
      case 'custom': {
        const parts = customText.split(/[\s,;\n\t]+/).filter(Boolean);
        const parsed = parts.map(Number).filter((v) => !Number.isNaN(v) && Number.isFinite(v));
        return parsed;
      }
    }
  }, [seriesChoice, linearResults, logisticResults, validationRecords, customText]);

  // Summary statistics
  const stats = useMemo(() => computeSummaryStatistics(numbers), [numbers]);

  // Chart data
  const plotData = useMemo(() => {
    const isDark = theme === 'dark';
    if (numbers.length === 0) return [];

    if (chartMode === 'histogram') {
      return [
        {
          type: 'histogram',
          x: numbers,
          name: 'Distribution',
          marker: {
            color: isDark ? '#737373' : '#525252',
            line: { color: isDark ? '#ffffff' : '#0a0a0a', width: 1 },
          },
          autobinx: true,
        },
      ];
    } else {
      return [
        {
          type: 'box',
          y: numbers,
          name: 'Series Boxplot',
          boxpoints: 'outliers',
          jitter: 0.3,
          pointpos: -1.8,
          marker: { color: isDark ? '#ffffff' : '#0a0a0a', size: 5 },
          line: { color: isDark ? '#ffffff' : '#0a0a0a', width: 1.5 },
          fillcolor: isDark ? '#262626' : '#f5f5f5',
        },
      ];
    }
  }, [numbers, chartMode, theme]);

  return (
    <div className={`space-y-6 ${className}`}>
      {/* Series Selector & Custom Controls */}
      <Card className="p-4 md:p-5 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h4 className="font-mono text-sm font-bold text-neutral-950 dark:text-neutral-50">
              Select Data Series
            </h4>
            <p className="text-xs text-neutral-500 font-mono mt-0.5">
              Choose from actual laboratory benchmark series or enter custom numbers.
            </p>
          </div>

          <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5 text-xs font-mono">
            <button
              onClick={() => setChartMode('histogram')}
              className={`px-3 py-1 rounded-md transition-colors ${
                chartMode === 'histogram'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Histogram
            </button>
            <button
              onClick={() => setChartMode('box')}
              className={`px-3 py-1 rounded-md transition-colors ${
                chartMode === 'box'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Box Plot
            </button>
          </div>
        </div>

        {/* Radio/Button Selector */}
        <div className="flex flex-wrap gap-2 text-xs font-mono">
          <button
            onClick={() => setSeriesChoice('linear_p')}
            className={`px-3 py-1.5 rounded-lg border transition-colors ${
              seriesChoice === 'linear_p'
                ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900 font-bold'
                : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/40 text-neutral-700 dark:text-neutral-300'
            }`}
          >
            Linear P-Values ({linearResults.length})
          </button>
          <button
            onClick={() => setSeriesChoice('logistic_p')}
            className={`px-3 py-1.5 rounded-lg border transition-colors ${
              seriesChoice === 'logistic_p'
                ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900 font-bold'
                : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/40 text-neutral-700 dark:text-neutral-300'
            }`}
          >
            Logistic P-Values ({logisticResults.length})
          </button>
          <button
            onClick={() => setSeriesChoice('linear_beta')}
            className={`px-3 py-1.5 rounded-lg border transition-colors ${
              seriesChoice === 'linear_beta'
                ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900 font-bold'
                : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/40 text-neutral-700 dark:text-neutral-300'
            }`}
          >
            Linear Effect Sizes (β)
          </button>
          <button
            onClick={() => setSeriesChoice('logistic_beta')}
            className={`px-3 py-1.5 rounded-lg border transition-colors ${
              seriesChoice === 'logistic_beta'
                ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900 font-bold'
                : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/40 text-neutral-700 dark:text-neutral-300'
            }`}
          >
            Logistic Log-Odds (β)
          </button>
          <button
            onClick={() => setSeriesChoice('linear_se')}
            className={`px-3 py-1.5 rounded-lg border transition-colors ${
              seriesChoice === 'linear_se'
                ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900 font-bold'
                : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/40 text-neutral-700 dark:text-neutral-300'
            }`}
          >
            Std Errors (SE)
          </button>
          <button
            onClick={() => setSeriesChoice('validation_beta_err')}
            className={`px-3 py-1.5 rounded-lg border transition-colors ${
              seriesChoice === 'validation_beta_err'
                ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900 font-bold'
                : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/40 text-neutral-700 dark:text-neutral-300'
            }`}
          >
            Validation |Δβ| Errors ({validationRecords.length})
          </button>
          <button
            onClick={() => setSeriesChoice('custom')}
            className={`px-3 py-1.5 rounded-lg border transition-colors ${
              seriesChoice === 'custom'
                ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900 font-bold'
                : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/40 text-neutral-700 dark:text-neutral-300'
            }`}
          >
            Custom User Inputs
          </button>
        </div>

        {/* Custom text input */}
        {seriesChoice === 'custom' && (
          <div className="space-y-1.5">
            <label className="block text-xs font-mono text-neutral-600 dark:text-neutral-400">
              Enter numbers (separated by commas, spaces, or line breaks):
            </label>
            <textarea
              rows={3}
              value={customText}
              onChange={(e) => setCustomText(e.target.value)}
              placeholder="e.g., 0.05, 0.12, 0.35, 0.44..."
              className="w-full p-2.5 rounded-lg border border-neutral-300 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-950 font-mono text-xs text-neutral-900 dark:text-neutral-100 focus:outline-hidden focus:ring-1 focus:ring-neutral-900 dark:focus:ring-neutral-100"
            />
          </div>
        )}
      </Card>

      {/* Statistics Cards Grid */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
        <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 rounded-lg">
          <div className="text-[10px] font-mono uppercase text-neutral-500">Sample Count (N)</div>
          <div className="mt-1 font-mono text-lg font-black text-neutral-900 dark:text-neutral-100">
            {stats.count.toLocaleString()}
          </div>
        </div>

        <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 rounded-lg">
          <div className="text-[10px] font-mono uppercase text-neutral-500">Mean (x̄)</div>
          <div className="mt-1 font-mono text-lg font-black text-neutral-900 dark:text-neutral-100 truncate">
            {stats.mean !== null ? (Math.abs(stats.mean) < 0.001 ? stats.mean.toExponential(3) : stats.mean.toFixed(4)) : '—'}
          </div>
        </div>

        <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 rounded-lg">
          <div className="text-[10px] font-mono uppercase text-neutral-500">Median (x̃)</div>
          <div className="mt-1 font-mono text-lg font-black text-neutral-900 dark:text-neutral-100 truncate">
            {stats.median !== null ? (Math.abs(stats.median) < 0.001 ? stats.median.toExponential(3) : stats.median.toFixed(4)) : '—'}
          </div>
        </div>

        <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 rounded-lg">
          <div className="text-[10px] font-mono uppercase text-neutral-500">Sample Std Dev (s)</div>
          <div className="mt-1 font-mono text-lg font-black text-neutral-900 dark:text-neutral-100 truncate">
            {stats.stdDevSample !== null ? (Math.abs(stats.stdDevSample) < 0.001 ? stats.stdDevSample.toExponential(3) : stats.stdDevSample.toFixed(4)) : '—'}
          </div>
          <div className="text-[10px] font-mono text-neutral-400 mt-0.5">df = N - 1</div>
        </div>

        <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 rounded-lg">
          <div className="text-[10px] font-mono uppercase text-neutral-500">Pop Std Dev (σ)</div>
          <div className="mt-1 font-mono text-lg font-black text-neutral-900 dark:text-neutral-100 truncate">
            {stats.stdDevPopulation !== null ? (Math.abs(stats.stdDevPopulation) < 0.001 ? stats.stdDevPopulation.toExponential(3) : stats.stdDevPopulation.toFixed(4)) : '—'}
          </div>
          <div className="text-[10px] font-mono text-neutral-400 mt-0.5">df = N</div>
        </div>

        <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 rounded-lg">
          <div className="text-[10px] font-mono uppercase text-neutral-500">Interquartile (IQR)</div>
          <div className="mt-1 font-mono text-lg font-black text-neutral-900 dark:text-neutral-100 truncate">
            {stats.iqr !== null ? (Math.abs(stats.iqr) < 0.001 ? stats.iqr.toExponential(3) : stats.iqr.toFixed(4)) : '—'}
          </div>
          <div className="text-[10px] font-mono text-neutral-400 mt-0.5">Q3 - Q1</div>
        </div>
      </div>

      {/* 5-Number Summary Table */}
      <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
        <div className="text-xs font-mono font-bold uppercase text-neutral-700 dark:text-neutral-300 mb-2">
          Five-Number Summary (Tukey Convention)
        </div>
        <div className="grid grid-cols-5 gap-2 text-center font-mono text-xs">
          <div className="p-2 border border-neutral-200 dark:border-neutral-800 rounded bg-neutral-50/50 dark:bg-neutral-800/30">
            <span className="text-[10px] text-neutral-500 block">Min</span>
            <span className="font-bold text-neutral-900 dark:text-neutral-100">
              {stats.min !== null ? stats.min.toPrecision(4) : '—'}
            </span>
          </div>
          <div className="p-2 border border-neutral-200 dark:border-neutral-800 rounded bg-neutral-50/50 dark:bg-neutral-800/30">
            <span className="text-[10px] text-neutral-500 block">Q1 (25%)</span>
            <span className="font-bold text-neutral-900 dark:text-neutral-100">
              {stats.q1 !== null ? stats.q1.toPrecision(4) : '—'}
            </span>
          </div>
          <div className="p-2 border border-neutral-200 dark:border-neutral-800 rounded bg-neutral-50/50 dark:bg-neutral-800/30">
            <span className="text-[10px] text-neutral-500 block">Median (50%)</span>
            <span className="font-bold text-neutral-900 dark:text-neutral-100">
              {stats.median !== null ? stats.median.toPrecision(4) : '—'}
            </span>
          </div>
          <div className="p-2 border border-neutral-200 dark:border-neutral-800 rounded bg-neutral-50/50 dark:bg-neutral-800/30">
            <span className="text-[10px] text-neutral-500 block">Q3 (75%)</span>
            <span className="font-bold text-neutral-900 dark:text-neutral-100">
              {stats.q3 !== null ? stats.q3.toPrecision(4) : '—'}
            </span>
          </div>
          <div className="p-2 border border-neutral-200 dark:border-neutral-800 rounded bg-neutral-50/50 dark:bg-neutral-800/30">
            <span className="text-[10px] text-neutral-500 block">Max</span>
            <span className="font-bold text-neutral-900 dark:text-neutral-100">
              {stats.max !== null ? stats.max.toPrecision(4) : '—'}
            </span>
          </div>
        </div>
      </div>

      {/* Plotly Chart */}
      <div className="p-4 md:p-5 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
        <div className="h-72 w-full">
          <LazyPlotlyChart
            data={plotData}
            layout={{
              xaxis: {
                title: { text: chartMode === 'histogram' ? 'Value Range' : 'Series' },
                gridcolor: palette.grid,
                color: palette.muted,
              },
              yaxis: {
                title: { text: chartMode === 'histogram' ? 'Frequency Count' : 'Value Range' },
                gridcolor: palette.grid,
                color: palette.muted,
              },
              margin: { t: 20, r: 20, b: 50, l: 60 },
              showlegend: false,
            }}
          />
        </div>
      </div>
    </div>
  );
};
