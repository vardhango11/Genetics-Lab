import React, { useMemo } from 'react';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { getChartPalette } from '@/lib/charts/theme';
import { useTheme } from '@/lib/theme';
import { Badge } from '@/components/ui/Badge';
import { prepareQQPlotData, type QQPlotData } from '@/lib/transformations/qq';
import type { BaseVariantResult } from '@/lib/data/types';
import type { ModelType, EnrichedVariant } from './types';

export interface QQPlotProps {
  variants: EnrichedVariant[];
  causalIds: Set<string>;
  model: ModelType;
  lambdaGC: number;
  onSelectVariant: (variantId: string) => void;
  selectedVariantId: string | null;
  className?: string;
}

export function QQPlot({
  variants,
  causalIds,
  model,
  lambdaGC,
  onSelectVariant,
  selectedVariantId,
  className,
}: QQPlotProps): React.JSX.Element {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);

  // Transform into Q-Q points
  const qqData: QQPlotData = useMemo(() => {
    const baseList: BaseVariantResult[] = variants.map((v) => ({
      variant_id: v.variant_id,
      variant_index: v.variant_index,
      chromosome: v.chromosome,
      position: v.position,
      sample_count: v.sample_count,
      effect_beta: v.effect_beta,
      standard_error: v.standard_error,
      statistic: v.statistic,
      p_value: v.p_value,
      neg_log10_p: v.neg_log10_p,
      status: v.status || 'OK',
    }));

    return prepareQQPlotData(baseList, causalIds);
  }, [variants, causalIds]);

  // Build Plotly config
  const chartConfig = useMemo(() => {
    if (qqData.points.length === 0) return null;

    const nonCausal = qqData.points.filter((p) => !p.isCausal);
    const causal = qqData.points.filter((p) => p.isCausal);

    const makeHover = (p: typeof qqData.points[0]) => {
      const causalTag = p.isCausal ? '<br><b>[PLANTED CAUSAL]</b>' : '';
      return (
        `<b>${p.variantId}</b><br>` +
        `Observed -log₁₀ p: ${p.observedNegLog10P.toFixed(2)} (p = ${p.observedP.toExponential(3)})<br>` +
        `Expected -log₁₀ p: ${p.expectedNegLog10P.toFixed(2)}` +
        causalTag +
        '<extra></extra>'
      );
    };

    const traces: Record<string, unknown>[] = [
      // Null diagonal identity line (y = x)
      {
        x: qqData.diagonalLine.x,
        y: qqData.diagonalLine.y,
        mode: 'lines',
        type: 'scatter',
        name: 'Null Expectation (y = x)',
        line: {
          color: palette.primary,
          width: 1.5,
          dash: 'dash',
        },
        hoverinfo: 'none',
      },
      // Non-causal variants
      {
        x: nonCausal.map((p) => p.expectedNegLog10P),
        y: nonCausal.map((p) => p.observedNegLog10P),
        text: nonCausal.map(makeHover),
        customdata: nonCausal.map((p) => p.variantId),
        mode: 'markers',
        type: 'scatter',
        name: 'Evaluated Variants',
        hoverinfo: 'text',
        marker: {
          color: palette.muted,
          size: 5.5,
          opacity: 0.85,
        },
        showlegend: false,
      },
      // Planted causal variants
      {
        x: causal.map((p) => p.expectedNegLog10P),
        y: causal.map((p) => p.observedNegLog10P),
        text: causal.map(makeHover),
        customdata: causal.map((p) => p.variantId),
        mode: 'markers',
        type: 'scatter',
        name: 'Planted Causal Loci (N=5)',
        hoverinfo: 'text',
        marker: {
          symbol: 'diamond',
          size: 10,
          color: theme === 'dark' ? '#ffffff' : '#09090b',
          line: {
            color: theme === 'dark' ? '#09090b' : '#ffffff',
            width: 1.5,
          },
        },
        showlegend: true,
      },
    ];

    // Highlight selected variant if active
    if (selectedVariantId) {
      const match = qqData.points.find((p) => p.variantId === selectedVariantId);
      if (match) {
        traces.push({
          x: [match.expectedNegLog10P],
          y: [match.observedNegLog10P],
          mode: 'markers',
          type: 'scatter',
          name: 'Selected Variant',
          hoverinfo: 'none',
          marker: {
            symbol: 'circle-open',
            size: 18,
            color: palette.primary,
            line: { width: 2.5, color: palette.primary },
          },
          showlegend: false,
        });
      }
    }

    const layout: Record<string, unknown> = {
      title: {
        text: `Q-Q Plot — ${model === 'linear' ? 'Linear GWAS' : 'Logistic GWAS'} (λ_GC = ${lambdaGC.toFixed(4)})`,
        font: { family: 'JetBrains Mono, monospace', size: 12, color: palette.primary },
        x: 0.0,
        y: 0.97,
      },
      height: 440,
      margin: { t: 50, r: 25, b: 50, l: 55 },
      paper_bgcolor: 'transparent',
      plot_bgcolor: 'transparent',
      xaxis: {
        title: {
          text: 'Expected -log₁₀(p-value) under Uniform Null',
          font: { family: 'JetBrains Mono, monospace', size: 11, color: palette.secondary },
        },
        tickfont: { family: 'JetBrains Mono, monospace', size: 10, color: palette.secondary },
        linecolor: palette.border,
        gridcolor: palette.grid,
      },
      yaxis: {
        title: {
          text: 'Observed -log₁₀(p-value)',
          font: { family: 'JetBrains Mono, monospace', size: 11, color: palette.secondary },
        },
        tickfont: { family: 'JetBrains Mono, monospace', size: 10, color: palette.secondary },
        linecolor: palette.border,
        gridcolor: palette.grid,
      },
      legend: {
        x: 0.02,
        y: 0.98,
        bgcolor: palette.hoverBg,
        bordercolor: palette.border,
        borderwidth: 1,
        font: { family: 'JetBrains Mono, monospace', size: 10, color: palette.primary },
      },
    };

    return { traces, layout };
  }, [qqData, model, lambdaGC, selectedVariantId, palette, theme]);

  return (
    <div className={className}>
      {/* Header bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2 border border-b-0 border-neutral-200 dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-900/40 text-xs font-mono">
        <div className="flex items-center gap-2">
          <span className="font-semibold text-neutral-900 dark:text-neutral-100 uppercase text-[11px]">
            Statistical Calibration (Q-Q Plot)
          </span>
          <Badge variant="subtle" className="text-[10px] font-mono">
            λ_GC = {lambdaGC.toFixed(4)}
          </Badge>
        </div>

        <div className="text-[11px] text-neutral-500">
          N = {qqData.totalVariants} valid tests
        </div>
      </div>

      {/* Plotly Canvas Container */}
      <div className="border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950 p-2">
        {chartConfig && (
          <LazyPlotlyChart
            data={chartConfig.traces}
            layout={chartConfig.layout}
            onClick={(event: Readonly<Record<string, any>>) => {
              if (event.points && event.points[0]) {
                const pt = event.points[0];
                const variantId = pt.customdata as string;
                if (variantId) {
                  onSelectVariant(variantId);
                }
              }
            }}
          />
        )}
      </div>

      {/* Interpretation footer */}
      <div className="px-4 py-2 border border-t-0 border-neutral-200 dark:border-neutral-800 bg-neutral-50/40 dark:bg-neutral-950/40 text-[11px] font-mono text-neutral-500 space-y-1">
        <p>
          • Null Calibration: The bulk of non-causal test statistics adhere closely to the diagonal null expectation (y = x), indicating proper covariate adjustment with low genomic inflation (λ_GC = {lambdaGC.toFixed(4)}).
        </p>
        <p>
          • Upper-Tail Divergence: Marked departure above the diagonal in the upper tail reflects authentic association signals from the 5 planted causal loci rather than confounding.
        </p>
      </div>
    </div>
  );
}
