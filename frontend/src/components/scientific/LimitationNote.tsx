import React from 'react';
import { Info } from 'lucide-react';
import { cn } from '@/lib/utils';

export interface LimitationNoteProps {
  title?: string;
  children: React.ReactNode;
  className?: string;
}

export function LimitationNote({
  title = 'Scientific Scope & Methodology Constraint',
  children,
  className,
}: LimitationNoteProps): React.JSX.Element {
  return (
    <div
      role="note"
      className={cn(
        'p-3.5 border-l-2 border-neutral-400 dark:border-neutral-600 bg-neutral-100/60 dark:bg-neutral-900/30 text-[13px] text-neutral-600 dark:text-neutral-400 space-y-1 transition-colors',
        className
      )}
    >
      <div className="flex items-center gap-1.5 text-neutral-800 dark:text-neutral-300 font-mono text-[11px] uppercase tracking-wider font-semibold">
        <Info className="w-3.5 h-3.5 text-neutral-500" />
        <span>{title}</span>
      </div>
      <div className="font-sans leading-relaxed text-neutral-600 dark:text-neutral-400 pl-5">{children}</div>
    </div>
  );
}
