/**
 * src/components/statistics-lab/MultipleTestingTool.tsx
 *
 * Tool 2: Multiple Hypothesis Testing Sandbox.
 * Compares Nominal α, Bonferroni FWER control, and Benjamini-Hochberg FDR control
 * across actual laboratory GWAS p-values with interactive α and M adjustment.
 */

import React, { useState, useMemo } from 'react';
import { RotateCcw, Sparkles } from 'lucide-react';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { useTheme } from '@/lib/theme';
import { getChartPalette } from '@/lib/charts/theme';
import { Card } from '@/components/ui/Card';
import { runBenjaminiHochberg } from '@/lib/statistics/multipleTesting';
import type { GWASVariantResult } from '@/lib/data/types';

export interface MultipleTestingToolProps {
  linearResults?: GWASVariantResult[];
  logisticResults?: GWASVariantResult[];
  className?: string;
}

const CAUSAL_IDS = new Set(['rs00000334', 'rs00000526', 'rs00000663', 'rs00000830', 'rs00001059']);

export const MultipleTestingTool: React.FC<MultipleTestingToolProps> = ({
  linearResults = [],
  logisticResults = [],
  className = '',
}) => {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);

  const [modelType, setModelType] = useState<'linear' | 'logistic'>('linear');
  const [alpha, setAlpha] = useState<number>(0.05);
  const [logScale, setLogScale] = useState<boolean>(true);

  // Active dataset
  const activeDataset = modelType === 'linear' ? linearResults : logisticResults;

  // Prepare inputs for multiple testing
  const inputs = useMemo(() => {
    return activeDataset.map((r) => ({
      variantId: r.variant_id,
      pValue: Math.max(r.p_value, 1e-300),
      isCausal: CAUSAL_IDS.has(r.variant_id),
    }));
  }, [activeDataset]);

  // Run Benjamini-Hochberg & Bonferroni
  const results = useMemo(() => {
    return runBenjaminiHochberg(inputs, alpha);
  }, [inputs, alpha]);

  const handleReset = () => {
    setAlpha(0.05);
    setModelType('linear');
  };

  // Plotly traces
  const plotData = useMemo(() => {
    const isDark = theme === 'dark';
    if (results.fdrItems.length === 0) return [];

    const ranks = results.fdrItems.map((item) => item.rank);

    const yCritFdr = results.fdrItems.map((item) =>
      logScale ? -Math.log10(Math.max(item.criticalValue, 1e-300)) : item.criticalValue
    );

    const yBonf = results.fdrItems.map(() =>
      logScale ? -Math.log10(results.bonferroniThreshold) : results.bonferroniThreshold
    );

    const yNom = results.fdrItems.map(() =>
      logScale ? -Math.log10(alpha) : alpha
    );

    // Filter causal points
    const causalItems = results.fdrItems.filter((item) => item.isCausal);

    const traces: any[] = [
      {
        type: 'scatter',
        mode: 'lines',
        name: 'Benjamini-Hochberg Critical Line (k/M × α)',
        x: ranks,
        y: yCritFdr,
        line: { color: isDark ? '#737373' : '#525252', dash: 'dot', width: 2 },
        hoverinfo: 'none',
      },
      {
        type: 'scatter',
        mode: 'lines',
        name: `Bonferroni Line (α/M = ${results.bonferroniThreshold.toExponential(2)})`,
        x: ranks,
        y: yBonf,
        line: { color: isDark ? '#ffffff' : '#0a0a0a', dash: 'dash', width: 2 },
        hoverinfo: 'none',
      },
      {
        type: 'scatter',
        mode: 'lines',
        name: `Nominal α Line (${alpha})`,
        x: ranks,
        y: yNom,
        line: { color: isDark ? '#525252' : '#a3a3a3', dash: 'dashdot', width: 1.5 },
        hoverinfo: 'none',
      },
      {
        type: 'scatter',
        mode: 'markers',
        name: 'GWAS Null Variants',
        x: results.fdrItems.filter((i) => !i.isCausal).map((i) => i.rank),
        y: results.fdrItems
          .filter((i) => !i.isCausal)
          .map((i) => (logScale ? -Math.log10(i.pValue) : i.pValue)),
        text: results.fdrItems
          .filter((i) => !i.isCausal)
          .map(
            (i) =>
              `Rank #${i.rank}: <b>${i.variantId}</b><br>` +
              `p-value: ${i.pValue.toExponential(4)}<br>` +
              `q-value: ${i.adjustedPValue.toExponential(4)}<br>` +
              `FDR Sig: ${i.isSignificant ? 'YES' : 'NO'}`
          ),
        hoverinfo: 'text',
        marker: {
          color: isDark ? '#525252' : '#a3a3a3',
          size: 5,
          opacity: 0.7,
        },
      },
      {
        type: 'scatter',
        mode: 'markers',
        name: 'Planted Causal Loci',
        x: causalItems.map((i) => i.rank),
        y: causalItems.map((i) => (logScale ? -Math.log10(i.pValue) : i.pValue)),
        text: causalItems.map(
          (i) =>
            `<b>${i.variantId}</b> (Planted Causal)<br>` +
            `Rank #${i.rank}<br>` +
            `p-value: ${i.pValue.toExponential(4)}<br>` +
            `q-value: ${i.adjustedPValue.toExponential(4)}<br>` +
            `Bonferroni: ${i.pValue <= results.bonferroniThreshold ? 'RECOVERED' : 'SUB-THRESHOLD'}<br>` +
            `FDR: ${i.isSignificant ? 'RECOVERED' : 'SUB-THRESHOLD'}`
        ),
        hoverinfo: 'text',
        marker: {
          color: isDark ? '#ffffff' : '#0a0a0a',
          symbol: 'diamond',
          size: 10,
          line: { color: isDark ? '#000000' : '#ffffff', width: 1.5 },
        },
      },
    ];

    return traces;
  }, [results, logScale, alpha, theme]);

  return (
    <div className={`space-y-6 ${className}`}>
      {/* Controls Card */}
      <Card className="p-4 md:p-5 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-neutral-200 dark:border-neutral-800 pb-3">
          <div>
            <h4 className="font-mono text-sm font-bold text-neutral-950 dark:text-neutral-50">
              Multiple Testing Parameters & Workload Source
            </h4>
            <p className="text-xs text-neutral-500 font-mono mt-0.5">
              Evaluating Family-Wise Error Rate (FWER) and False Discovery Rate (FDR) on actual GWAS outputs.
            </p>
          </div>

          <button
            onClick={handleReset}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-neutral-300 dark:border-neutral-700 bg-neutral-100 dark:bg-neutral-800 text-neutral-900 dark:text-neutral-100 font-mono text-xs hover:bg-neutral-200 dark:hover:bg-neutral-700 transition-colors shrink-0"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Restore Experiment (α = 0.05)
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 font-mono text-xs">
          {/* Model Selection */}
          <div className="space-y-1.5">
            <span className="text-neutral-500">Dataset Source:</span>
            <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5">
              <button
                onClick={() => setModelType('linear')}
                className={`flex-1 py-1 rounded-md transition-colors ${
                  modelType === 'linear'
                    ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                    : 'text-neutral-600 dark:text-neutral-400'
                }`}
              >
                Linear GWAS (OLS)
              </button>
              <button
                onClick={() => setModelType('logistic')}
                className={`flex-1 py-1 rounded-md transition-colors ${
                  modelType === 'logistic'
                    ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                    : 'text-neutral-600 dark:text-neutral-400'
                }`}
              >
                Logistic GWAS (IRLS)
              </button>
            </div>
          </div>

          {/* Alpha Selector */}
          <div className="space-y-1.5">
            <div className="flex justify-between text-neutral-500">
              <span>Significance Level (α):</span>
              <span className="font-bold text-neutral-900 dark:text-neutral-100">{alpha}</span>
            </div>
            <div className="flex items-center gap-1">
              {[0.05, 0.01, 0.001, 5e-8].map((val) => (
                <button
                  key={val}
                  onClick={() => setAlpha(val)}
                  className={`flex-1 py-1 rounded border text-[11px] transition-colors ${
                    alpha === val
                      ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900 font-bold'
                      : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/40 text-neutral-600 dark:text-neutral-400'
                  }`}
                >
                  {val === 5e-8 ? '5×10⁻⁸' : val}
                </button>
              ))}
            </div>
          </div>

          {/* Axis Scale */}
          <div className="space-y-1.5">
            <span className="text-neutral-500">Plot Metric Scale:</span>
            <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5">
              <button
                onClick={() => setLogScale(true)}
                className={`flex-1 py-1 rounded-md transition-colors ${
                  logScale
                    ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                    : 'text-neutral-600 dark:text-neutral-400'
                }`}
              >
                -log₁₀(p) [Standard]
              </button>
              <button
                onClick={() => setLogScale(false)}
                className={`flex-1 py-1 rounded-md transition-colors ${
                  !logScale
                    ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                    : 'text-neutral-600 dark:text-neutral-400'
                }`}
              >
                Raw p-value
              </button>
            </div>
          </div>
        </div>
      </Card>

      {/* Discovery Summary Ribbon */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
          <div className="text-[10px] font-mono uppercase text-neutral-500">Hypotheses (M)</div>
          <div className="mt-1 font-mono text-2xl font-black text-neutral-950 dark:text-neutral-50">
            {results.totalHypotheses.toLocaleString()}
          </div>
          <div className="text-[11px] font-mono text-neutral-500 mt-0.5">Tested variants</div>
        </div>

        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
          <div className="text-[10px] font-mono uppercase text-neutral-500">Bonferroni Threshold</div>
          <div className="mt-1 font-mono text-xl font-black text-neutral-950 dark:text-neutral-50 truncate" title={`${results.bonferroniThreshold}`}>
            {results.bonferroniThreshold.toExponential(3)}
          </div>
          <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
            FWER discoveries: <strong>{results.bonferroniSignificantCount}</strong>
          </div>
        </div>

        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
          <div className="text-[10px] font-mono uppercase text-neutral-500">Benjamini-Hochberg FDR</div>
          <div className="mt-1 font-mono text-xl font-black text-neutral-950 dark:text-neutral-50 truncate" title={`${results.fdrEffectiveThreshold}`}>
            {results.fdrEffectiveThreshold > 0 ? results.fdrEffectiveThreshold.toExponential(3) : '0'}
          </div>
          <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
            FDR discoveries: <strong>{results.fdrSignificantCount}</strong>
          </div>
        </div>

        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
          <div className="text-[10px] font-mono uppercase text-neutral-500">Causal Loci Recovery</div>
          <div className="mt-1 font-mono text-xl font-black text-neutral-950 dark:text-neutral-50 flex items-center gap-1.5">
            <Sparkles className="w-4 h-4 text-amber-500" />
            {results.causalSummary
              ? `${results.causalSummary.recoveredBonferroni} / ${results.causalSummary.totalPlanted} (Bonf)`
              : '—'}
          </div>
          <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
            FDR: {results.causalSummary ? `${results.causalSummary.recoveredFdr} / ${results.causalSummary.totalPlanted}` : '—'}
          </div>
        </div>
      </div>

      {/* Plotly Step / Rank Curve */}
      <div className="p-4 md:p-5 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
        <div className="h-80 w-full">
          <LazyPlotlyChart
            data={plotData}
            layout={{
              xaxis: {
                title: { text: 'Sorted Variant Rank k (1 to M)' },
                gridcolor: palette.grid,
                color: palette.muted,
              },
              yaxis: {
                title: { text: logScale ? '-log₁₀(p-value)' : 'p-value' },
                gridcolor: palette.grid,
                color: palette.muted,
                autorange: true,
              },
              margin: { t: 20, r: 20, b: 50, l: 60 },
              legend: {
                orientation: 'h',
                y: -0.25,
                x: 0,
                font: { size: 11, color: palette.muted },
              },
              hovermode: 'closest',
            }}
          />
        </div>

        <div className="mt-3 text-[11px] font-mono text-neutral-500 flex flex-wrap justify-between gap-2">
          <span>Diamonds denote 5 ground truth planted causal variants.</span>
          <span>In -log₁₀ scale, points ABOVE a threshold line denote statistical discoveries.</span>
        </div>
      </div>
    </div>
  );
};
