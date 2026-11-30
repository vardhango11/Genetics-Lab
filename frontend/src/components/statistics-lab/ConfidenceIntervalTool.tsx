/**
 * src/components/statistics-lab/ConfidenceIntervalTool.tsx
 *
 * Tool 3: Effect Size & Confidence Intervals Sandbox.
 * Interactive Wald confidence interval calculator and horizontal forest plot.
 * Supports selecting actual GWAS variants or entering custom effect parameters.
 */

import React, { useState, useMemo } from 'react';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { useTheme } from '@/lib/theme';
import { getChartPalette } from '@/lib/charts/theme';
import { Card } from '@/components/ui/Card';
import { Badge } from '@/components/ui/Badge';
import { computeWaldInterval, type ConfidenceLevel } from '@/lib/statistics/confidenceInterval';
import type { GWASVariantResult } from '@/lib/data/types';

export interface ConfidenceIntervalToolProps {
  linearResults?: GWASVariantResult[];
  logisticResults?: GWASVariantResult[];
  className?: string;
}

const CAUSAL_IDS = new Set(['rs00000334', 'rs00000526', 'rs00000663', 'rs00000830', 'rs00001059']);

export const ConfidenceIntervalTool: React.FC<ConfidenceIntervalToolProps> = ({
  linearResults = [],
  logisticResults = [],
  className = '',
}) => {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);

  const [inputMode, setInputMode] = useState<'preset' | 'custom'>('preset');
  const [modelType, setModelType] = useState<'linear' | 'logistic'>('linear');
  const [selectedVariantId, setSelectedVariantId] = useState<string>('rs00000334');
  const [customBeta, setCustomBeta] = useState<number>(0.4109);
  const [customSe, setCustomSe] = useState<number>(0.0452);
  const [confidenceLevel, setConfidenceLevel] = useState<ConfidenceLevel>(0.95);

  const activeDataset = modelType === 'linear' ? linearResults : logisticResults;

  // Selected variant data if preset mode
  const activeVariant = useMemo(() => {
    if (inputMode === 'custom') return null;
    return activeDataset.find((r) => r.variant_id === selectedVariantId) || activeDataset[0] || null;
  }, [inputMode, activeDataset, selectedVariantId]);

  const beta = inputMode === 'preset' ? (activeVariant?.effect_beta ?? 0) : customBeta;
  const se = inputMode === 'preset' ? (activeVariant?.standard_error ?? 0.05) : customSe;
  const isLogistic = modelType === 'logistic';

  // Compute Wald interval
  const interval = useMemo(() => {
    return computeWaldInterval(beta, se, confidenceLevel, isLogistic);
  }, [beta, se, confidenceLevel, isLogistic]);

  // Forest Plotly chart
  const plotData = useMemo(() => {
    const isDark = theme === 'dark';

    // Horizontal error bar
    const trace = {
      type: 'scatter',
      mode: 'markers',
      name: isLogistic ? 'Odds Ratio (OR)' : 'Effect Size (β)',
      x: [isLogistic ? (interval.oddsRatio ?? Math.exp(beta)) : beta],
      y: ['Estimated Effect'],
      error_x: {
        type: 'data',
        symmetric: false,
        array: [isLogistic ? (interval.oddsRatioUpper ?? Math.exp(interval.betaUpper)) - (interval.oddsRatio ?? Math.exp(beta)) : interval.marginOfError],
        arrayminus: [isLogistic ? (interval.oddsRatio ?? Math.exp(beta)) - (interval.oddsRatioLower ?? Math.exp(interval.betaLower)) : interval.marginOfError],
        color: isDark ? '#ffffff' : '#0a0a0a',
        thickness: 2,
        width: 10,
      },
      marker: {
        color: isDark ? '#ffffff' : '#0a0a0a',
        size: 12,
        symbol: 'square',
      },
      hoverinfo: 'text',
      text: [
        `<b>${inputMode === 'preset' ? activeVariant?.variant_id : 'Custom Variant'}</b><br>` +
        `Point Estimate: ${(isLogistic ? (interval.oddsRatio ?? Math.exp(beta)) : beta).toFixed(4)}<br>` +
        `${confidenceLevel * 100}% CI: [${(isLogistic ? interval.oddsRatioLower : interval.betaLower)?.toFixed(4)}, ${(isLogistic ? interval.oddsRatioUpper : interval.betaUpper)?.toFixed(4)}]`
      ],
    };

    return [trace];
  }, [interval, beta, isLogistic, inputMode, activeVariant, confidenceLevel, theme]);

  return (
    <div className={`space-y-6 ${className}`}>
      {/* Parameter Selection Card */}
      <Card className="p-4 md:p-5 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-neutral-200 dark:border-neutral-800 pb-3">
          <div>
            <h4 className="font-mono text-sm font-bold text-neutral-950 dark:text-neutral-50">
              Confidence Interval Configuration
            </h4>
            <p className="text-xs text-neutral-500 font-mono mt-0.5">
              Normal-approximation Wald intervals for regression effect size β and odds ratio exp(β).
            </p>
          </div>

          <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5 text-xs font-mono">
            <button
              onClick={() => setInputMode('preset')}
              className={`px-3 py-1 rounded-md transition-colors ${
                inputMode === 'preset'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Preset Variant
            </button>
            <button
              onClick={() => setInputMode('custom')}
              className={`px-3 py-1 rounded-md transition-colors ${
                inputMode === 'custom'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Custom Inputs
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 font-mono text-xs">
          {/* Model selection */}
          <div className="space-y-1.5">
            <span className="text-neutral-500">Regression Model:</span>
            <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5">
              <button
                onClick={() => setModelType('linear')}
                className={`flex-1 py-1 rounded-md transition-colors ${
                  modelType === 'linear'
                    ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                    : 'text-neutral-600 dark:text-neutral-400'
                }`}
              >
                Linear (β scale)
              </button>
              <button
                onClick={() => setModelType('logistic')}
                className={`flex-1 py-1 rounded-md transition-colors ${
                  modelType === 'logistic'
                    ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                    : 'text-neutral-600 dark:text-neutral-400'
                }`}
              >
                Logistic (OR scale)
              </button>
            </div>
          </div>

          {/* Variant or Custom inputs */}
          {inputMode === 'preset' ? (
            <div className="space-y-1.5">
              <span className="text-neutral-500">Select GWAS Variant:</span>
              <select
                value={selectedVariantId}
                onChange={(e) => setSelectedVariantId(e.target.value)}
                className="w-full p-1.5 rounded-lg border border-neutral-300 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-950 font-mono text-xs text-neutral-900 dark:text-neutral-100"
              >
                {activeDataset.slice(0, 30).map((r) => (
                  <option key={r.variant_id} value={r.variant_id}>
                    {r.variant_id} {CAUSAL_IDS.has(r.variant_id) ? '★ (Causal)' : ''} (β={r.effect_beta.toFixed(3)})
                  </option>
                ))}
              </select>
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-2">
              <div className="space-y-1">
                <span className="text-neutral-500 text-[11px]">Estimate (β):</span>
                <input
                  type="number"
                  step="0.01"
                  value={customBeta}
                  onChange={(e) => setCustomBeta(parseFloat(e.target.value) || 0)}
                  className="w-full p-1.5 rounded border border-neutral-300 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-950 text-xs font-mono text-neutral-900 dark:text-neutral-100"
                />
              </div>
              <div className="space-y-1">
                <span className="text-neutral-500 text-[11px]">Std Error (SE):</span>
                <input
                  type="number"
                  step="0.005"
                  min="0.0001"
                  value={customSe}
                  onChange={(e) => setCustomSe(Math.max(0.0001, parseFloat(e.target.value) || 0.01))}
                  className="w-full p-1.5 rounded border border-neutral-300 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-950 text-xs font-mono text-neutral-900 dark:text-neutral-100"
                />
              </div>
            </div>
          )}

          {/* Confidence Level */}
          <div className="space-y-1.5">
            <span className="text-neutral-500">Confidence Level (1 - α):</span>
            <div className="flex items-center gap-1">
              {[0.90, 0.95, 0.99].map((lvl) => (
                <button
                  key={lvl}
                  onClick={() => setConfidenceLevel(lvl as ConfidenceLevel)}
                  className={`flex-1 py-1 rounded border text-xs transition-colors ${
                    confidenceLevel === lvl
                      ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900 font-bold'
                      : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/40 text-neutral-600 dark:text-neutral-400'
                  }`}
                >
                  {Math.round(lvl * 100)}%
                </button>
              ))}
            </div>
          </div>
        </div>
      </Card>

      {/* Interval Results Ribbon */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
          <div className="text-[10px] font-mono uppercase text-neutral-500">
            {isLogistic ? 'Log-Odds (β)' : 'Effect Size (β)'}
          </div>
          <div className="mt-1 font-mono text-2xl font-black text-neutral-950 dark:text-neutral-50">
            {beta.toFixed(4)}
          </div>
          <div className="text-[11px] font-mono text-neutral-500 mt-0.5">SE: {se.toFixed(4)}</div>
        </div>

        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
          <div className="text-[10px] font-mono uppercase text-neutral-500">Margin of Error</div>
          <div className="mt-1 font-mono text-2xl font-black text-neutral-950 dark:text-neutral-50">
            ±{interval.marginOfError.toFixed(4)}
          </div>
          <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
            z* critical: {interval.zCritical.toFixed(3)}
          </div>
        </div>

        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
          <div className="text-[10px] font-mono uppercase text-neutral-500">
            {Math.round(confidenceLevel * 100)}% Wald Interval
          </div>
          <div className="mt-1 font-mono text-lg font-black text-neutral-950 dark:text-neutral-50 truncate">
            [{interval.betaLower.toFixed(3)}, {interval.betaUpper.toFixed(3)}]
          </div>
          <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
            {isLogistic && interval.oddsRatioLower && interval.oddsRatioUpper ? (
              <span>OR: [{interval.oddsRatioLower.toFixed(3)}, {interval.oddsRatioUpper.toFixed(3)}]</span>
            ) : (
              <span>Centered on β</span>
            )}
          </div>
        </div>

        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
          <div className="text-[10px] font-mono uppercase text-neutral-500">Significance Test</div>
          <div className="mt-1">
            <Badge
              variant={interval.isSignificantAtLevel ? 'outline' : 'subtle'}
              className="font-mono text-xs font-bold"
            >
              {interval.isSignificantAtLevel ? 'Excludes Null (Significant)' : 'Spans Null (Sub-threshold)'}
            </Badge>
          </div>
          <div className="text-[11px] font-mono text-neutral-500 mt-1">
            {isLogistic ? 'Null OR = 1.0' : 'Null β = 0.0'}
          </div>
        </div>
      </div>

      {/* Forest Plot */}
      <div className="p-4 md:p-5 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
        <div className="h-48 w-full">
          <LazyPlotlyChart
            data={plotData}
            layout={{
              xaxis: {
                title: { text: isLogistic ? 'Odds Ratio (OR = exp(β))' : 'Regression Coefficient (β)' },
                gridcolor: palette.grid,
                color: palette.muted,
                zeroline: !isLogistic,
                zerolinecolor: isLogistic ? undefined : (theme === 'dark' ? '#737373' : '#a3a3a3'),
                zerolinewidth: 2,
              },
              yaxis: {
                showticklabels: false,
                gridcolor: palette.grid,
              },
              shapes: isLogistic
                ? [
                    {
                      type: 'line',
                      x0: 1.0,
                      x1: 1.0,
                      y0: -1,
                      y1: 1,
                      line: {
                        color: theme === 'dark' ? '#737373' : '#a3a3a3',
                        width: 2,
                        dash: 'dash',
                      },
                    },
                  ]
                : undefined,
              margin: { t: 25, r: 25, b: 50, l: 40 },
              showlegend: false,
            }}
          />
        </div>

        <div className="mt-4 pt-1 text-[11px] font-mono text-neutral-500">
          Note: Square marker denotes the point estimate; error bars represent the {Math.round(confidenceLevel * 100)}% normal-approximation Wald confidence interval. In high-throughput GWAS, Wald intervals rely on large sample sizes ensuring asymptotic normality of the maximum likelihood estimator.
        </div>
      </div>
    </div>
  );
};
