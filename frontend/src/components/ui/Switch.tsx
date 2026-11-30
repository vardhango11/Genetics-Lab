import React from 'react';
import { cn } from '@/lib/utils';

export interface SwitchProps {
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
  label?: string;
  description?: string;
  disabled?: boolean;
  className?: string;
  id?: string;
}

export function Switch({
  checked,
  onCheckedChange,
  label,
  description,
  disabled = false,
  className,
  id,
}: SwitchProps): React.JSX.Element {
  const switchId = id || (label ? label.toLowerCase().replace(/\s+/g, '-') : undefined);

  return (
    <div className={cn('flex items-center justify-between gap-3 select-none', disabled && 'opacity-40', className)}>
      {(label || description) && (
        <label htmlFor={switchId} className="cursor-pointer space-y-0.5">
          {label && <span className="block text-xs font-mono uppercase tracking-wider text-neutral-300">{label}</span>}
          {description && <span className="block text-[11px] text-neutral-500 font-sans">{description}</span>}
        </label>
      )}
      <button
        id={switchId}
        type="button"
        role="switch"
        aria-checked={checked}
        disabled={disabled}
        onClick={() => onCheckedChange(!checked)}
        className={cn(
          'relative inline-flex h-5 w-9 shrink-0 cursor-pointer items-center border border-neutral-700 bg-neutral-900 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-neutral-400 disabled:cursor-not-allowed',
          checked && 'bg-neutral-100 border-neutral-100'
        )}
      >
        <span
          className={cn(
            'pointer-events-none block h-3.5 w-3.5 bg-neutral-400 transition-transform duration-150',
            checked ? 'translate-x-4 bg-neutral-950' : 'translate-x-0.5'
          )}
        />
      </button>
    </div>
  );
}
