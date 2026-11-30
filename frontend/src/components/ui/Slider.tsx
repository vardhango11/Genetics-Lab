import React from 'react';
import { cn } from '@/lib/utils';

export interface SliderProps {
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (val: number) => void;
  label?: string;
  unit?: string;
  disabled?: boolean;
  className?: string;
}

export function Slider({
  value,
  min,
  max,
  step = 1,
  onChange,
  label,
  unit = '',
  disabled = false,
  className,
}: SliderProps): React.JSX.Element {
  return (
    <div className={cn('w-full space-y-1.5', disabled && 'opacity-40', className)}>
      {(label || unit) && (
        <div className="flex items-center justify-between text-xs font-mono">
          {label && <span className="uppercase tracking-wider text-neutral-400">{label}</span>}
          <span className="text-neutral-200 tabular-numbers">
            {value} {unit}
          </span>
        </div>
      )}
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full h-1.5 bg-neutral-800 appearance-none cursor-pointer accent-neutral-100 focus:outline-none focus-visible:ring-1 focus-visible:ring-neutral-400"
      />
    </div>
  );
}
