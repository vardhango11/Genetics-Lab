import React from 'react';
import { cn } from '@/lib/utils';

export function Table({ className, ...props }: React.TableHTMLAttributes<HTMLTableElement>): React.JSX.Element {
  return (
    <div className="relative w-full overflow-auto">
      <table className={cn('w-full caption-bottom text-xs text-left font-mono border-collapse', className)} {...props} />
    </div>
  );
}

export function TableHeader({ className, ...props }: React.HTMLAttributes<HTMLTableSectionElement>): React.JSX.Element {
  return <thead className={cn('border-b border-neutral-200 dark:border-neutral-800 bg-neutral-100/70 dark:bg-neutral-900/50 text-neutral-600 dark:text-neutral-400 font-medium', className)} {...props} />;
}

export function TableBody({ className, ...props }: React.HTMLAttributes<HTMLTableSectionElement>): React.JSX.Element {
  return <tbody className={cn('divide-y divide-neutral-200/60 dark:divide-neutral-900', className)} {...props} />;
}

export function TableRow({ className, ...props }: React.HTMLAttributes<HTMLTableRowElement>): React.JSX.Element {
  return (
    <tr
      className={cn(
        'border-b border-neutral-200/60 dark:border-neutral-900 hover:bg-neutral-100/50 dark:hover:bg-neutral-900/40 transition-colors data-[state=selected]:bg-neutral-100 dark:data-[state=selected]:bg-neutral-900',
        className
      )}
      {...props}
    />
  );
}

export function TableHead({ className, ...props }: React.ThHTMLAttributes<HTMLTableCellElement>): React.JSX.Element {
  return (
    <th
      className={cn(
        'h-8 px-3 text-left align-middle font-medium uppercase tracking-wider text-[11px] text-neutral-600 dark:text-neutral-400 whitespace-nowrap',
        className
      )}
      {...props}
    />
  );
}

export function TableCell({ className, ...props }: React.TdHTMLAttributes<HTMLTableCellElement>): React.JSX.Element {
  return <td className={cn('p-3 align-middle text-neutral-800 dark:text-neutral-200 tabular-numbers whitespace-nowrap', className)} {...props} />;
}
