import React, { forwardRef } from 'react';
import { ChevronDown } from 'lucide-react';
import { cn } from '@/lib/utils';

export interface SelectOption {
  value: string;
  label: string;
  disabled?: boolean;
}

export interface SelectProps extends React.SelectHTMLAttributes<HTMLSelectElement> {
  label?: string;
  options?: SelectOption[];
  error?: string;
}

export const Select = forwardRef<HTMLSelectElement, SelectProps>(
  ({ className, label, options = [], error, id, children, ...props }, ref) => {
    const selectId = id || (label ? label.toLowerCase().replace(/\s+/g, '-') : undefined);

    return (
      <div className="w-full space-y-1">
        {label && (
          <label htmlFor={selectId} className="block text-xs font-mono uppercase tracking-wider text-neutral-600 dark:text-neutral-400">
            {label}
          </label>
        )}
        <div className="relative">
          <select
            id={selectId}
            ref={ref}
            className={cn(
              'w-full h-8 pl-2.5 pr-8 text-xs font-mono bg-white dark:bg-neutral-900/80 border border-neutral-300 dark:border-neutral-800 text-neutral-900 dark:text-neutral-200 focus:outline-none focus:border-neutral-500 focus:ring-1 focus:ring-neutral-500 disabled:opacity-40 appearance-none rounded-none cursor-pointer transition-colors duration-150',
              error && 'border-rose-600 focus:border-rose-600',
              className
            )}
            {...props}
          >
            {options.map((opt) => (
              <option key={opt.value} value={opt.value} disabled={opt.disabled} className="bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-200">
                {opt.label}
              </option>
            ))}
            {children}
          </select>
          <div className="absolute inset-y-0 right-0 pr-2 flex items-center pointer-events-none text-neutral-500">
            <ChevronDown className="w-3.5 h-3.5" />
          </div>
        </div>
        {error && <p className="text-[11px] text-rose-600 dark:text-rose-400 font-mono mt-0.5">{error}</p>}
      </div>
    );
  }
);

Select.displayName = 'Select';
