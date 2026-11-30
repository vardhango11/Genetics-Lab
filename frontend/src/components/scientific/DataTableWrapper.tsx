import React from 'react';
import { cn } from '@/lib/utils';

export interface DataTableWrapperProps {
  title?: string;
  count?: number;
  totalCount?: number;
  caption?: string;
  actions?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}

export function DataTableWrapper({
  title,
  count,
  totalCount,
  caption,
  actions,
  children,
  className,
}: DataTableWrapperProps): React.JSX.Element {
  const countText =
    count !== undefined
      ? `(${count.toLocaleString()}${totalCount !== undefined ? ` of ${totalCount.toLocaleString()}` : ''} records)`
      : null;

  return (
    <div className={cn('border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900/20 rounded-none overflow-hidden transition-colors', className)}>
      {(title || countText || actions) && (
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 border-b border-neutral-200 dark:border-neutral-800 bg-neutral-100/70 dark:bg-neutral-900/40 text-xs font-mono">
          <div className="flex items-center gap-2">
            {title && <span className="uppercase tracking-wider text-neutral-800 dark:text-neutral-300 font-medium">{title}</span>}
            {countText && <span className="text-[11px] text-neutral-500 tabular-numbers">{countText}</span>}
          </div>
          {actions && <div className="flex items-center gap-2">{actions}</div>}
        </div>
      )}

      <div className="overflow-x-auto w-full">{children}</div>

      {caption && (
        <div className="px-4 py-2 border-t border-neutral-200 dark:border-neutral-800/80 bg-neutral-50/50 dark:bg-neutral-950/40 text-[11px] font-mono text-neutral-500">
          {caption}
        </div>
      )}
    </div>
  );
}
