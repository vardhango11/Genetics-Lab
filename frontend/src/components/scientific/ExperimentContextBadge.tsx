import React from 'react';
import { getContextDisclaimer } from '@/lib/data/metadata';
import type { ExperimentalContext } from '@/lib/data/types';
import { Tooltip } from '@/components/ui/Tooltip';
import { cn } from '@/lib/utils';

export interface ExperimentContextBadgeProps {
  context: ExperimentalContext;
  label?: string;
  className?: string;
}

export function ExperimentContextBadge({
  context,
  label,
  className,
}: ExperimentContextBadgeProps): React.JSX.Element {
  const disclaimer = getContextDisclaimer(context);

  const defaultLabels: Record<ExperimentalContext, string> = {
    laboratory_execution: 'LAB RUN (RTX 2000 ADA)',
    laboratory_summary: 'LAB SUMMARY STATISTIC',
    development_prototype: 'DEV PROTOTYPE (N=1,024)',
    simulation_ground_truth: 'SIMULATION GROUND TRUTH',
    experimental_plan: 'EXPERIMENTAL PLAN',
    runtime_configuration: 'CUDA RUNTIME CONFIG',
  };

  const displayText = label || defaultLabels[context] || context.toUpperCase();

  return (
    <Tooltip content={disclaimer}>
      <span
        className={cn(
          'inline-flex items-center px-1.5 py-0.5 text-[10px] font-mono tracking-wider border border-neutral-800 bg-neutral-900/60 text-neutral-400 uppercase rounded-none select-none cursor-help',
          className
        )}
      >
        {displayText}
      </span>
    </Tooltip>
  );
}
