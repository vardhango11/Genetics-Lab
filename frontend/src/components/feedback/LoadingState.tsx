import React from 'react';
import { cn } from '@/lib/utils';

export interface LoadingStateProps {
  message?: string;
  className?: string;
}

export function LoadingState({ message = 'Loading research data...', className }: LoadingStateProps): React.JSX.Element {
  return (
    <div
      role="status"
      aria-live="polite"
      className={cn('flex flex-col items-center justify-center p-8 text-center space-y-3', className)}
    >
      <div className="w-5 h-5 border-2 border-neutral-600 border-t-neutral-200 rounded-full animate-spin" />
      <p className="text-xs font-mono uppercase tracking-wider text-neutral-400">{message}</p>
    </div>
  );
}
