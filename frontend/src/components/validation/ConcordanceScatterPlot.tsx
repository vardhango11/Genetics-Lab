/**
 * src/components/validation/ConcordanceScatterPlot.tsx
 *
 * Interactive Plotly concordance scatter plot comparing GPU single-precision
 * against CPU double-precision reference models across statistical metrics.
 * Includes identity line y = x and rich inspection tooltips.
 */

import React, { useState, useMemo } from 'react';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { useTheme } from '@/lib/theme';
import { getChartPalette } from '@/lib/charts/theme';
import type { ValidationRecord } from '@/lib/data/types';

export type ConcordanceMetric = 'beta' | 'se' | 'stat' | 'neg_log_p' | 'or';

export interface ConcordanceScatterPlotProps {
  records: ValidationRecord[];
  onSelectRecord?: (record: ValidationRecord) => void;
  className?: string;
}

export const ConcordanceScatterPlot: React.FC<ConcordanceScatterPlotProps> = ({
  records,
  onSelectRecord,
  className = '',
}) => {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);
  const [metric, setMetric] = useState<ConcordanceMetric>('beta');

  const hasLogistic = useMemo(() => records.some((r) => r.model_type === 'logistic'), [records]);

  // If currently on 'or' and no logistic records, fallback to 'beta'
  const activeMetric: ConcordanceMetric = metric === 'or' && !hasLogistic ? 'beta' : metric;

  const { plotData, xTitle, yTitle } = useMemo(() => {
    const isDark = theme === 'dark';

    let xGetter: (r: ValidationRecord) => number | null;
    let yGetter: (r: ValidationRecord) => number | null;
    let label: string;

    switch (activeMetric) {
      case 'beta':
        xGetter = (r) => r.ref_beta;
        yGetter = (r) => r.gpu_beta;
        label = 'Effect Size (β)';
        break;
      case 'se':
        xGetter = (r) => r.ref_se;
        yGetter = (r) => r.gpu_se;
        label = 'Standard Error (SE)';
        break;
      case 'stat':
        xGetter = (r) => r.ref_stat;
        yGetter = (r) => r.gpu_stat;
        label = 'Test Statistic (t or Wald z)';
        break;
      case 'neg_log_p':
        xGetter = (r) => (r.ref_p > 0 ? -Math.log10(Math.max(r.ref_p, 1e-300)) : 300);
        yGetter = (r) => (r.gpu_p > 0 ? -Math.log10(Math.max(r.gpu_p, 1e-300)) : 300);
        label = '-log₁₀(p-value)';
        break;
      case 'or':
        xGetter = (r) => r.ref_or;
        yGetter = (r) => r.gpu_or;
        label = 'Odds Ratio (OR)';
        break;
    }

    // Filter valid records for this metric
    const validRecords = records.filter((r) => {
      const x = xGetter(r);
      const y = yGetter(r);
      return x !== null && y !== null && Number.isFinite(x) && Number.isFinite(y);
    });

    const causalPoints = validRecords.filter((r) => r.is_causal);
    const nonCausalPoints = validRecords.filter((r) => !r.is_causal);

    // Compute range for identity line y = x
    const allX = validRecords.map(xGetter) as number[];
    const allY = validRecords.map(yGetter) as number[];
    const allVals = [...allX, ...allY];
    const minVal = allVals.length > 0 ? Math.min(...allVals) : 0;
    const maxVal = allVals.length > 0 ? Math.max(...allVals) : 1;
    const padding = (maxVal - minVal) * 0.05 || 0.1;
    const lineMin = minVal - padding;
    const lineMax = maxVal + padding;

    const identityLine = {
      type: 'scatter',
      mode: 'lines',
      name: 'Identity Reference (y = x)',
      x: [lineMin, lineMax],
      y: [lineMin, lineMax],
      line: {
        color: isDark ? '#525252' : '#a3a3a3',
        dash: 'dash',
        width: 1.5,
      },
      hoverinfo: 'none',
      showlegend: true,
    };

    const makeHoverText = (r: ValidationRecord) => {
      const x = xGetter(r);
      const y = yGetter(r);
      const diff = x !== null && y !== null ? Math.abs(y - x) : 0;
      return `<b>${r.variant_id}</b> (${r.model_type.toUpperCase()})<br>` +
        `Causal: ${r.is_causal ? 'Yes (Planted)' : 'No'}<br>` +
        `CPU Ref: ${x?.toPrecision(7)}<br>` +
        `GPU Value: ${y?.toPrecision(7)}<br>` +
        `Abs Diff: ${diff.toExponential(3)}<br>` +
        `Status: ${r.passed ? 'PASSED' : 'REJECTED'}`;
    };

    const nonCausalTrace = {
      type: 'scatter',
      mode: 'markers',
      name: 'Non-Causal Variants',
      x: nonCausalPoints.map(xGetter),
      y: nonCausalPoints.map(yGetter),
      text: nonCausalPoints.map(makeHoverText),
      hoverinfo: 'text',
      marker: {
        color: isDark ? '#a3a3a3' : '#525252',
        size: 7,
        opacity: 0.85,
        line: { color: isDark ? '#ffffff' : '#0a0a0a', width: 0.5 },
      },
      customdata: nonCausalPoints,
    };

    const causalTrace = {
      type: 'scatter',
      mode: 'markers',
      name: 'Planted Causal Loci',
      x: causalPoints.map(xGetter),
      y: causalPoints.map(yGetter),
      text: causalPoints.map(makeHoverText),
      hoverinfo: 'text',
      marker: {
        color: isDark ? '#ffffff' : '#0a0a0a',
        symbol: 'diamond',
        size: 11,
        line: { color: isDark ? '#737373' : '#262626', width: 1.5 },
      },
      customdata: causalPoints,
    };

    return {
      plotData: [identityLine, nonCausalTrace, causalTrace],
      xTitle: `CPU Reference (Statsmodels) — ${label}`,
      yTitle: `GPU Accelerated (CUDA) — ${label}`,
    };
  }, [records, activeMetric, theme]);

  const handlePlotClick = (eventData: any) => {
    if (!onSelectRecord || !eventData?.points?.[0]) return;
    const pt = eventData.points[0];
    if (pt.customdata) {
      onSelectRecord(pt.customdata as ValidationRecord);
    }
  };

  return (
    <div className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}>
      <div className="p-4 md:p-5 border-b border-neutral-200 dark:border-neutral-800 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h3 className="font-mono text-sm font-bold text-neutral-950 dark:text-neutral-50 tracking-tight">
            GPU vs. CPU Concordance Scatter Plot
          </h3>
          <p className="mt-0.5 text-xs text-neutral-600 dark:text-neutral-400">
            Evaluating CUDA kernel outputs against independent double-precision Statsmodels baselines.
          </p>
        </div>

        {/* Metric Selector Tabs */}
        <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5 text-xs font-mono overflow-x-auto">
          <button
            onClick={() => setMetric('beta')}
            className={`px-2.5 py-1 rounded-md transition-colors ${
              activeMetric === 'beta'
                ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-200'
            }`}
          >
            Effect (β)
          </button>
          <button
            onClick={() => setMetric('se')}
            className={`px-2.5 py-1 rounded-md transition-colors ${
              activeMetric === 'se'
                ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-200'
            }`}
          >
            Std Error (SE)
          </button>
          <button
            onClick={() => setMetric('stat')}
            className={`px-2.5 py-1 rounded-md transition-colors ${
              activeMetric === 'stat'
                ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-200'
            }`}
          >
            Statistic (t / z)
          </button>
          <button
            onClick={() => setMetric('neg_log_p')}
            className={`px-2.5 py-1 rounded-md transition-colors ${
              activeMetric === 'neg_log_p'
                ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-200'
            }`}
          >
            -log₁₀(p)
          </button>
          {hasLogistic && (
            <button
              onClick={() => setMetric('or')}
              className={`px-2.5 py-1 rounded-md transition-colors ${
                activeMetric === 'or'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-200'
              }`}
            >
              Odds Ratio (OR)
            </button>
          )}
        </div>
      </div>

      <div className="p-4 md:p-5">
        <div className="h-80 w-full">
          <LazyPlotlyChart
            data={plotData}
            layout={{
              xaxis: {
                title: { text: xTitle },
                gridcolor: palette.grid,
                color: palette.muted,
                zeroline: false,
              },
              yaxis: {
                title: { text: yTitle },
                gridcolor: palette.grid,
                color: palette.muted,
                zeroline: false,
              },
              margin: { t: 20, r: 20, b: 50, l: 60 },
              legend: {
                orientation: 'h',
                y: -0.22,
                x: 0,
                font: { size: 11, color: palette.muted },
              },
              hovermode: 'closest',
            }}
            onClick={handlePlotClick}
          />
        </div>

        <div className="mt-3 flex items-center justify-between text-[11px] font-mono text-neutral-500">
          <span>Click any marker to inspect variant parameters.</span>
          <span>Dashed line denotes perfect concordance (y = x).</span>
        </div>
      </div>
    </div>
  );
};
