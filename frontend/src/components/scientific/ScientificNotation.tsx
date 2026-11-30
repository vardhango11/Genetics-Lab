import React from 'react';
import { cn } from '@/lib/utils';

export interface ScientificNotationProps {
  value: number | string | null | undefined;
  digits?: number;
  className?: string;
  threshold?: number;
}

export function ScientificNotation({
  value,
  digits = 3,
  className,
  threshold = 0.001,
}: ScientificNotationProps): React.JSX.Element {
  if (value === null || value === undefined) {
    return <span className={cn('font-mono text-neutral-500', className)}>—</span>;
  }

  const num = typeof value === 'number' ? value : parseFloat(value);
  if (isNaN(num)) {
    return <span className={cn('font-mono text-neutral-500', className)}>NaN</span>;
  }

  if (num === 0) {
    return <span className={cn('font-mono tabular-numbers', className)}>0</span>;
  }

  const absNum = Math.abs(num);

  // If number is within normal readable range, display standard decimal
  if (absNum >= threshold && absNum < 10000) {
    return <span className={cn('font-mono tabular-numbers', className)}>{num.toFixed(digits)}</span>;
  }

  // Format as scientific notation
  const expStr = num.toExponential(digits);
  const [mantissa, exponent] = expStr.split('e');
  const expInt = parseInt(exponent, 10);

  return (
    <span className={cn('font-mono tabular-numbers inline-flex items-baseline', className)}>
      <span>{mantissa}</span>
      <span className="text-neutral-500 mx-0.5">×</span>
      <span>10</span>
      <sup className="text-[10px] text-neutral-300 ml-0.5">{expInt}</sup>
    </span>
  );
}
