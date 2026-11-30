import React, { forwardRef } from 'react';
import { Check } from 'lucide-react';
import { cn } from '@/lib/utils';

export interface CheckboxProps extends Omit<React.InputHTMLAttributes<HTMLInputElement>, 'type'> {
  label?: string;
  description?: string;
}

export const Checkbox = forwardRef<HTMLInputElement, CheckboxProps>(
  ({ className, label, description, checked, id, disabled, ...props }, ref) => {
    const checkId = id || (label ? label.toLowerCase().replace(/\s+/g, '-') : undefined);

    return (
      <label
        htmlFor={checkId}
        className={cn(
          'flex items-start gap-2.5 cursor-pointer select-none text-xs text-neutral-300 group',
          disabled && 'opacity-40 cursor-not-allowed',
          className
        )}
      >
        <div className="relative flex items-center justify-center mt-0.5">
          <input
            id={checkId}
            ref={ref}
            type="checkbox"
            checked={checked}
            disabled={disabled}
            className="peer sr-only"
            {...props}
          />
          <div
            className={cn(
              'w-4 h-4 border border-neutral-700 bg-neutral-900 group-hover:border-neutral-500 transition-colors flex items-center justify-center rounded-none peer-focus-visible:ring-1 peer-focus-visible:ring-neutral-400',
              checked && 'bg-neutral-100 border-neutral-100 text-neutral-950'
            )}
          >
            {checked && <Check className="w-3 h-3 stroke-[2.5]" />}
          </div>
        </div>
        {(label || description) && (
          <div className="space-y-0.5">
            {label && <div className="font-sans font-medium text-neutral-200">{label}</div>}
            {description && <div className="text-[11px] text-neutral-500 font-normal">{description}</div>}
          </div>
        )}
      </label>
    );
  }
);

Checkbox.displayName = 'Checkbox';
