import React from 'react';
import { cn } from '@/lib/utils';
import type { DataClassification } from '@/lib/data/types';
import { DataProvenanceBadge } from './DataProvenanceBadge';
import { MeasurementUnit } from './MeasurementUnit';
import { ScientificNotation } from './ScientificNotation';

export interface MetricCardProps {
  label: string;
  value: number | string | null | undefined;
  unit?: string;
  isScientific?: boolean;
  scientificDigits?: number;
  decimals?: number;
  caption?: string;
  classification?: DataClassification;
  delta?: {
    value: string;
    isPositive?: boolean;
    label?: string;
  };
  className?: string;
  flat?: boolean;
}

export function MetricCard({
  label,
  value,
  unit,
  isScientific = false,
  scientificDigits = 2,
  decimals = 2,
  caption,
  classification,
  delta,
  className,
  flat = false,
}: MetricCardProps): React.JSX.Element {
  return (
    <div
      className={cn(
        'flex flex-col justify-between p-4 space-y-2 transition-colors',
        flat
          ? 'bg-transparent border-b border-neutral-200 dark:border-neutral-800'
          : 'border border-neutral-200 dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-900/40 rounded-none',
        className
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-mono uppercase tracking-wider text-neutral-500 font-medium">
          {label}
        </span>
        {classification && <DataProvenanceBadge classification={classification} />}
      </div>

      <div className="py-1">
        {isScientific && typeof value === 'number' ? (
          <div className="text-2xl font-mono text-neutral-900 dark:text-neutral-100 font-medium">
            <ScientificNotation value={value} digits={scientificDigits} />
            {unit && <span className="text-xs text-neutral-500 font-normal ml-1.5">{unit}</span>}
          </div>
        ) : unit ? (
          <div className="text-2xl font-mono">
            <MeasurementUnit value={value} unit={unit} decimals={decimals} />
          </div>
        ) : (
          <div className="text-2xl font-mono text-neutral-900 dark:text-neutral-100 font-medium tabular-numbers">
            {value !== null && value !== undefined ? value : '—'}
          </div>
        )}
      </div>

      {(caption || delta) && (
        <div className="flex items-center justify-between gap-2 pt-1 text-[11px] font-mono text-neutral-500">
          {caption && <span className="line-clamp-1">{caption}</span>}
          {delta && (
            <span
              className={cn(
                'ml-auto shrink-0',
                delta.isPositive ? 'text-emerald-600 dark:text-emerald-400' : 'text-neutral-500'
              )}
            >
              {delta.value} {delta.label && <span className="text-neutral-500">{delta.label}</span>}
            </span>
          )}
        </div>
      )}
    </div>
  );
}
