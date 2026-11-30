import React from 'react';
import { AlertCircle, RotateCcw } from 'lucide-react';
import { cn } from '@/lib/utils';
import { Button } from '@/components/ui/Button';

export interface ErrorStateProps {
  title?: string;
  error?: string | Error;
  onRetry?: () => void;
  className?: string;
}

export function ErrorState({
  title = 'Failed to load research data',
  error,
  onRetry,
  className,
}: ErrorStateProps): React.JSX.Element {
  const errorMessage = error instanceof Error ? error.message : error || 'An unexpected error occurred while parsing data.';

  return (
    <div
      role="alert"
      className={cn(
        'p-6 border border-rose-200 dark:border-rose-900/40 bg-rose-50/50 dark:bg-rose-950/20 text-neutral-900 dark:text-neutral-200 space-y-3 transition-colors',
        className
      )}
    >
      <div className="flex items-center gap-2 text-rose-700 dark:text-rose-400">
        <AlertCircle className="w-4 h-4 stroke-[2]" />
        <h3 className="text-xs font-mono uppercase tracking-wider font-semibold">{title}</h3>
      </div>
      <p className="text-xs font-mono text-neutral-700 dark:text-neutral-400 bg-white/80 dark:bg-neutral-950/60 p-2.5 border border-rose-200 dark:border-rose-900/30 overflow-x-auto">
        {errorMessage}
      </p>
      {onRetry && (
        <Button variant="secondary" size="sm" onClick={onRetry} className="mt-2">
          <RotateCcw className="w-3.5 h-3.5 mr-1.5" />
          Retry Operation
        </Button>
      )}
    </div>
  );
}
