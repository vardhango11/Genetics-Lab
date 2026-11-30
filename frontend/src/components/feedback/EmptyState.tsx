import React from 'react';
import { Layers } from 'lucide-react';
import { cn } from '@/lib/utils';

export interface EmptyStateProps {
  title?: string;
  description?: string;
  icon?: React.ReactNode;
  action?: React.ReactNode;
  className?: string;
}

export function EmptyState({
  title = 'No records found',
  description = 'No experimental results match the specified filter criteria.',
  icon,
  action,
  className,
}: EmptyStateProps): React.JSX.Element {
  return (
    <div
      className={cn(
        'flex flex-col items-center justify-center p-12 text-center border border-dashed border-neutral-300 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/20 space-y-3 transition-colors',
        className
      )}
    >
      <div className="text-neutral-400 dark:text-neutral-500 mb-1">
        {icon || <Layers className="w-8 h-8 stroke-[1.5]" />}
      </div>
      <h3 className="text-sm font-sans font-medium text-neutral-800 dark:text-neutral-200">{title}</h3>
      <p className="text-xs text-neutral-500 max-w-md leading-relaxed">{description}</p>
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}
