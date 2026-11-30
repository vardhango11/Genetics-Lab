import React, { useMemo, useState } from 'react';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { getChartPalette } from '@/lib/charts/theme';
import { useTheme } from '@/lib/theme';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { toNegLog10P } from '@/lib/data/parsers';
import { prepareManhattanPlotData, type ManhattanPlotData } from '@/lib/transformations/manhattan';
import type { BaseVariantResult } from '@/lib/data/types';
import type { ModelType, SignificanceMethod, EnrichedVariant } from './types';

export interface ManhattanPlotProps {
  variants: EnrichedVariant[];
  causalIds: Set<string>;
  model: ModelType;
  method: SignificanceMethod;
  thresholdP: number;
  thresholdLabel: string;
  onSelectVariant: (variantId: string) => void;
  selectedVariantId: string | null;
  className?: string;
}

export function ManhattanPlot({
  variants,
  causalIds,
  model,
  thresholdP,
  thresholdLabel,
  onSelectVariant,
  selectedVariantId,
  className,
}: ManhattanPlotProps): React.JSX.Element {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);

  // Chromosome view filter (All or specific chromosome)
  const [chrFilter, setChrFilter] = useState<string>('all');

  // Filter variants if specific chromosome is selected
  const filteredVariants = useMemo(() => {
    if (chrFilter === 'all') return variants;
    return variants.filter((v) => v.chromosome === chrFilter);
  }, [variants, chrFilter]);

  // Prepare Manhattan plot cumulative coordinates
  const plotData: ManhattanPlotData = useMemo(() => {
    // Cast to BaseVariantResult
    const baseList: BaseVariantResult[] = filteredVariants.map((v) => ({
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

    return prepareManhattanPlotData(baseList, causalIds);
  }, [filteredVariants, causalIds]);

  // Threshold in -log10 scale
  const thresholdNegLog10 = useMemo(() => {
    return toNegLog10P(Math.max(1e-300, thresholdP));
  }, [thresholdP]);

  // Build Plotly traces
  const chartConfig = useMemo(() => {
    if (plotData.points.length === 0) return null;

    const evenPoints = plotData.points.filter((p) => !p.isCausal && p.colorGroup === 0);
    const oddPoints = plotData.points.filter((p) => !p.isCausal && p.colorGroup === 1);
    const causalPts = plotData.causalPoints;

    // Build hover templates
    const makeHover = (p: typeof plotData.points[0]) => {
      const match = variants.find((v) => v.variant_id === p.variantId);
      const orLine = model === 'logistic' && match?.odds_ratio !== undefined
        ? `<br>Odds Ratio: ${match.odds_ratio.toFixed(4)}`
        : '';
      const causalTag = p.isCausal ? '<br><b>[PLANTED CAUSAL VARIANT]</b>' : '';
      return (
        `<b>${p.variantId}</b> (Chr ${p.chromosome}:${p.position.toLocaleString()})<br>` +
        `p-value: ${p.pValue.toExponential(3)} (-log₁₀ p = ${p.negLog10P.toFixed(2)})<br>` +
        `Effect β: ${p.effectBeta > 0 ? '+' : ''}${p.effectBeta.toFixed(4)} ± ${p.standardError.toFixed(4)}` +
        orLine +
        causalTag +
        '<extra></extra>'
      );
    };

    const traces: Record<string, unknown>[] = [];

    // Trace 0: Even Chromosomes
    if (evenPoints.length > 0) {
      traces.push({
        x: evenPoints.map((p) => p.globalX),
        y: evenPoints.map((p) => p.negLog10P),
        text: evenPoints.map(makeHover),
        customdata: evenPoints.map((p) => p.variantId),
        mode: 'markers',
        type: 'scatter',
        name: 'Even Chromosomes',
        hoverinfo: 'text',
        marker: {
          color: palette.muted,
          size: 6,
          opacity: 0.85,
        },
        showlegend: false,
      });
    }

    // Trace 1: Odd Chromosomes
    if (oddPoints.length > 0) {
      traces.push({
        x: oddPoints.map((p) => p.globalX),
        y: oddPoints.map((p) => p.negLog10P),
        text: oddPoints.map(makeHover),
        customdata: oddPoints.map((p) => p.variantId),
        mode: 'markers',
        type: 'scatter',
        name: 'Odd Chromosomes',
        hoverinfo: 'text',
        marker: {
          color: palette.primary,
          size: 6,
          opacity: 0.85,
        },
        showlegend: false,
      });
    }

    // Trace 2: Planted Causal Variants (Distinct Prominent Markers)
    if (causalPts.length > 0) {
      traces.push({
        x: causalPts.map((p) => p.globalX),
        y: causalPts.map((p) => p.negLog10P),
        text: causalPts.map(makeHover),
        customdata: causalPts.map((p) => p.variantId),
        mode: 'markers',
        type: 'scatter',
        name: 'Planted Causal Loci (N=5)',
        hoverinfo: 'text',
        marker: {
          symbol: 'diamond',
          size: 11,
          color: theme === 'dark' ? '#ffffff' : '#09090b',
          line: {
            color: theme === 'dark' ? '#09090b' : '#ffffff',
            width: 1.5,
          },
        },
        showlegend: true,
      });
    }

    // Trace 3: Selected Variant Halo if active
    if (selectedVariantId) {
      const selectedPt = plotData.points.find((p) => p.variantId === selectedVariantId);
      if (selectedPt) {
        traces.push({
          x: [selectedPt.globalX],
          y: [selectedPt.negLog10P],
          mode: 'markers',
          type: 'scatter',
          name: 'Selected Variant',
          hoverinfo: 'none',
          marker: {
            symbol: 'circle-open',
            size: 18,
            color: palette.primary,
            line: {
              width: 2.5,
              color: palette.primary,
            },
          },
          showlegend: false,
        });
      }
    }

    // Y-Axis Range
    const maxY = Math.max(...plotData.points.map((p) => p.negLog10P), thresholdNegLog10 + 2, 10.0);

    // Shapes: Active Threshold Line
    const shapes = [
      {
        type: 'line',
        xref: 'paper',
        x0: 0,
        x1: 1,
        yref: 'y',
        y0: thresholdNegLog10,
        y1: thresholdNegLog10,
        line: {
          color: palette.primary,
          width: 1.5,
          dash: 'dash',
        },
      },
    ];

    // Annotations for threshold line
    const annotations = [
      {
        xref: 'paper',
        x: 0.99,
        yref: 'y',
        y: thresholdNegLog10,
        xanchor: 'right',
        yanchor: 'bottom',
        text: `${thresholdLabel} (-log₁₀ p = ${thresholdNegLog10.toFixed(2)})`,
        font: { family: 'JetBrains Mono, monospace', size: 10, color: palette.secondary },
        showarrow: false,
        bgcolor: palette.hoverBg,
        bordercolor: palette.border,
        borderwidth: 1,
        borderpad: 2,
      },
    ];

    const layout: Record<string, unknown> = {
      title: {
        text: `Manhattan Plot — ${model === 'linear' ? 'Linear GWAS (Continuous)' : 'Logistic GWAS (Binary)'}`,
        font: { family: 'JetBrains Mono, monospace', size: 13, color: palette.primary },
        x: 0.0,
      },
      height: 440,
      margin: { t: 45, r: 25, b: 50, l: 55 },
      paper_bgcolor: 'transparent',
      plot_bgcolor: 'transparent',
      xaxis: {
        title: {
          text: chrFilter === 'all' ? 'Chromosome (Autosomes 1–22)' : `Chromosome ${chrFilter} Coordinate (bp)`,
          font: { family: 'JetBrains Mono, monospace', size: 11, color: palette.secondary },
        },
        tickvals: chrFilter === 'all' ? plotData.ticks.map((t) => t.tickX) : undefined,
        ticktext: chrFilter === 'all' ? plotData.ticks.map((t) => t.chromosome) : undefined,
        tickfont: { family: 'JetBrains Mono, monospace', size: 9, color: palette.secondary },
        showgrid: false,
        linecolor: palette.border,
      },
      yaxis: {
        title: {
          text: '-log₁₀(p-value)',
          font: { family: 'JetBrains Mono, monospace', size: 11, color: palette.secondary },
        },
        tickfont: { family: 'JetBrains Mono, monospace', size: 10, color: palette.secondary },
        gridcolor: palette.grid,
        linecolor: palette.border,
        range: [0, maxY * 1.05],
      },
      shapes,
      annotations,
      legend: {
        x: 0.01,
        y: 0.98,
        bgcolor: palette.hoverBg,
        bordercolor: palette.border,
        borderwidth: 1,
        font: { family: 'JetBrains Mono, monospace', size: 10, color: palette.primary },
      },
    };

    return { traces, layout };
  }, [
    plotData,
    variants,
    model,
    thresholdNegLog10,
    thresholdLabel,
    selectedVariantId,
    chrFilter,
    palette,
    theme,
  ]);

  return (
    <div className={className}>
      {/* Chart Toolbar Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2 border border-b-0 border-neutral-200 dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-900/40 text-xs font-mono">
        <div className="flex items-center gap-2">
          <span className="text-neutral-500 uppercase tracking-wider text-[11px]">
            Chromosome Scope:
          </span>
          <Select
            value={chrFilter}
            onChange={(e) => setChrFilter(e.target.value)}
            className="w-44 h-7 text-xs font-mono"
          >
            <option value="all">All Chromosomes (1–22)</option>
            {Array.from({ length: 22 }, (_, i) => String(i + 1)).map((c) => (
              <option key={c} value={c}>
                Chromosome {c}
              </option>
            ))}
          </Select>
        </div>

        <div className="flex items-center gap-2">
          <span className="text-[11px] text-neutral-500">
            {plotData.points.length} variants plotted
          </span>
          {chrFilter !== 'all' && (
            <Button
              variant="outline"
              size="sm"
              onClick={() => setChrFilter('all')}
              className="h-6 text-[11px] font-mono px-2"
            >
              Reset to All Chromosomes
            </Button>
          )}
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

      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-1.5 border border-t-0 border-neutral-200 dark:border-neutral-800 bg-neutral-50/40 dark:bg-neutral-950/40 text-[11px] font-mono text-neutral-500">
        <span>Click any marker to inspect variant association statistics and confidence intervals.</span>
        <span>◆ Diamond markers represent 5 planted causal simulation loci.</span>
      </div>
    </div>
  );
}
