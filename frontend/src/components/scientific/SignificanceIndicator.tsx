import React from 'react';
import { cn } from '@/lib/utils';
import { Tooltip } from '@/components/ui/Tooltip';

export interface SignificanceIndicatorProps {
  pValue: number;
  isCausal?: boolean;
  bonferroniThreshold?: number;
  className?: string;
}

export function SignificanceIndicator({
  pValue,
  isCausal = false,
  bonferroniThreshold = 0.05 / 1221,
  className,
}: SignificanceIndicatorProps): React.JSX.Element {
  const isGenomeWide = pValue < 5e-8;
  const isSuggestive = pValue < 1e-5;
  const isBonferroni = pValue < bonferroniThreshold;

  let label = 'NOT SIGNIFICANT';
  let badgeClass = 'text-neutral-500 bg-neutral-100 dark:bg-neutral-900 border-neutral-300 dark:border-neutral-800';
  let tooltipText = `p = ${pValue.toExponential(3)} (Did not exceed statistical significance threshold)`;

  if (isGenomeWide) {
    label = 'GENOME-WIDE';
    badgeClass = 'text-neutral-950 dark:text-neutral-100 bg-neutral-200 dark:bg-neutral-900 border-neutral-400 dark:border-neutral-700 font-semibold';
    tooltipText = `p < 5×10⁻⁸ (Conventional genome-wide discovery threshold)`;
  } else if (isSuggestive) {
    label = 'SUGGESTIVE';
    badgeClass = 'text-neutral-800 dark:text-neutral-300 bg-neutral-200/60 dark:bg-neutral-900 border-neutral-400 dark:border-neutral-700';
    tooltipText = `p < 1×10⁻⁵ (Conventional suggestive association threshold)`;
  } else if (isBonferroni) {
    label = 'BONFERRONI';
    badgeClass = 'text-neutral-700 dark:text-neutral-400 bg-neutral-100 dark:bg-neutral-900 border-neutral-300 dark:border-neutral-800';
    tooltipText = `p < ${bonferroniThreshold.toExponential(2)} (Experiment-specific Bonferroni correction for 1,221 tests)`;
  }

  return (
    <div className={cn('inline-flex items-center gap-1.5', className)}>
      {isCausal && (
        <Tooltip content="Simulation Ground Truth: Planted causal variant in synthetic cohort generation">
          <span className="inline-flex items-center px-1.5 py-0.5 text-[10px] font-mono tracking-wider border uppercase rounded-none select-none text-neutral-950 dark:text-neutral-100 bg-neutral-200 dark:bg-neutral-800 border-neutral-400 dark:border-neutral-600 font-semibold">
            CAUSAL LOCUS
          </span>
        </Tooltip>
      )}
      <Tooltip content={tooltipText}>
        <span
          className={cn(
            'inline-flex items-center px-1.5 py-0.5 text-[10px] font-mono tracking-wider border uppercase rounded-none select-none',
            badgeClass
          )}
        >
          {label}
        </span>
      </Tooltip>
    </div>
  );
}
