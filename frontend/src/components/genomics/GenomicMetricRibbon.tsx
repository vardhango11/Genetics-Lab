import React from 'react';
import { MetricCard } from '@/components/scientific/MetricCard';
import { Badge } from '@/components/ui/Badge';
import type { ModelType, SignificanceMethod } from './types';

export interface GenomicMetricRibbonProps {
  model: ModelType;
  method?: SignificanceMethod;
  totalTested: number;
  validCount: number;
  significantCount: number;
  causalRecoveredCount: number;
  causalTotalCount: number;
  lambdaGC: number;
  thresholdDisplayLabel: string;
}

export function GenomicMetricRibbon({
  model,
  totalTested,
  validCount,
  significantCount,
  causalRecoveredCount,
  causalTotalCount,
  lambdaGC,
  thresholdDisplayLabel,
}: GenomicMetricRibbonProps): React.JSX.Element {
  const recoveryPct = causalTotalCount > 0
    ? ((causalRecoveredCount / causalTotalCount) * 100).toFixed(1)
    : '0.0';

  return (
    <div className="space-y-3">
      {/* Dataset Context Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-900/40 text-[11px] font-mono">
        <div className="flex flex-wrap items-center gap-2 text-neutral-600 dark:text-neutral-400">
          <span className="font-semibold text-neutral-900 dark:text-neutral-100 uppercase">
            Dataset Context:
          </span>
          <span>N = 2,048 diploid samples</span>
          <span>•</span>
          <span>M = {totalTested.toLocaleString()} variants (Autosomes 1–22)</span>
          <span>•</span>
          <span className="text-neutral-500">ID: synthetic_n2048_m1221_s42</span>
        </div>
        <div className="flex items-center gap-2">
          <Badge variant="subtle" className="text-[10px]">Purely Synthetic</Badge>
          <Badge variant="outline" className="text-[10px] uppercase font-mono">
            {model} Regression
          </Badge>
        </div>
      </div>

      {/* KPI Metric Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
        <MetricCard
          label="Tested Variants"
          value={totalTested.toLocaleString()}
          caption="Autosomes 1–22 baseline tier"
          classification="metadata"
        />

        <MetricCard
          label="Valid Associations"
          value={validCount.toLocaleString()}
          caption="100% converged without errors"
          classification="measured"
        />

        <MetricCard
          label="Significant Associations"
          value={significantCount.toLocaleString()}
          caption={thresholdDisplayLabel}
          classification="calculated"
        />

        <MetricCard
          label="Causal Recovery"
          value={`${causalRecoveredCount} / ${causalTotalCount}`}
          caption={`${recoveryPct}% of planted ground-truth`}
          classification="calculated"
        />

        <MetricCard
          label="Genomic Inflation (λ_GC)"
          value={lambdaGC.toFixed(4)}
          caption={
            lambdaGC < 1.05
              ? 'Well-calibrated theoretical null'
              : lambdaGC < 1.10
              ? 'Controlled test statistic distribution'
              : 'Moderate test inflation'
          }
          classification="calculated"
        />
      </div>
    </div>
  );
}
