import React from 'react';
import { cn } from '@/lib/utils';

export interface MeasurementUnitProps {
  value: number | string | null | undefined;
  unit: string;
  decimals?: number;
  className?: string;
  unitClassName?: string;
}

export function MeasurementUnit({
  value,
  unit,
  decimals = 2,
  className,
  unitClassName,
}: MeasurementUnitProps): React.JSX.Element {
  if (value === null || value === undefined) {
    return <span className={cn('font-mono text-neutral-500', className)}>—</span>;
  }

  const formattedValue =
    typeof value === 'number'
      ? value.toLocaleString(undefined, {
          minimumFractionDigits: 0,
          maximumFractionDigits: decimals,
        })
      : value;

  return (
    <span className={cn('font-mono tabular-numbers inline-flex items-baseline gap-1', className)}>
      <span className="font-medium text-neutral-900 dark:text-neutral-100">{formattedValue}</span>
      <span className={cn('text-neutral-500 text-xs font-normal', unitClassName)}>{unit}</span>
    </span>
  );
}
