import React from 'react';
import { cn } from '@/lib/utils';

export interface PageContainerProps {
  children: React.ReactNode;
  className?: string;
}

export function PageContainer({ children, className }: PageContainerProps): React.JSX.Element {
  return (
    <div className={cn('w-full max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8', className)}>
      {children}
    </div>
  );
}

export interface PageHeaderProps {
  title: string;
  description?: string;
  category?: string;
  actions?: React.ReactNode;
  className?: string;
}

export function PageHeader({
  title,
  description,
  category,
  actions,
  className,
}: PageHeaderProps): React.JSX.Element {
  return (
    <div className={cn('border-b border-neutral-200 dark:border-neutral-800 pb-6 space-y-3', className)}>
      {category && (
        <span className="text-[11px] font-mono uppercase tracking-widest text-neutral-500 block">
          {category}
        </span>
      )}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div className="space-y-1.5">
          <h1 className="text-2xl font-light tracking-tight text-neutral-900 dark:text-neutral-100 font-sans">{title}</h1>
          {description && (
            <p className="text-[13px] text-neutral-600 dark:text-neutral-400 max-w-3xl leading-relaxed font-sans">{description}</p>
          )}
        </div>
        {actions && <div className="flex items-center gap-2 shrink-0">{actions}</div>}
      </div>
    </div>
  );
}

export interface SectionHeadingProps {
  title: string;
  description?: string;
  badge?: React.ReactNode;
  actions?: React.ReactNode;
  className?: string;
}

export function SectionHeading({
  title,
  description,
  badge,
  actions,
  className,
}: SectionHeadingProps): React.JSX.Element {
  return (
    <div className={cn('flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-2', className)}>
      <div className="space-y-0.5">
        <div className="flex items-center gap-2">
          <h2 className="text-xs font-mono uppercase tracking-wider text-neutral-800 dark:text-neutral-200 font-medium">{title}</h2>
          {badge}
        </div>
        {description && <p className="text-xs text-neutral-500 font-sans">{description}</p>}
      </div>
      {actions && <div className="flex items-center gap-2 shrink-0">{actions}</div>}
    </div>
  );
}

export interface ResponsiveGridProps {
  children: React.ReactNode;
  cols?: 1 | 2 | 3 | 4;
  className?: string;
}

export function ResponsiveGrid({ children, cols = 4, className }: ResponsiveGridProps): React.JSX.Element {
  const colClasses = {
    1: 'grid-cols-1',
    2: 'grid-cols-1 md:grid-cols-2',
    3: 'grid-cols-1 md:grid-cols-2 lg:grid-cols-3',
    4: 'grid-cols-1 sm:grid-cols-2 lg:grid-cols-4',
  };

  return <div className={cn('grid gap-4', colClasses[cols], className)}>{children}</div>;
}

export interface ToolbarProps {
  children: React.ReactNode;
  className?: string;
}

export function Toolbar({ children, className }: ToolbarProps): React.JSX.Element {
  return (
    <div
      className={cn(
        'flex flex-wrap items-center justify-between gap-3 p-3 bg-neutral-100/70 dark:bg-neutral-900/40 border border-neutral-200 dark:border-neutral-800 text-xs font-mono',
        className
      )}
    >
      {children}
    </div>
  );
}

export interface FilterGroupProps {
  label?: string;
  children: React.ReactNode;
  className?: string;
}

export function FilterGroup({ label, children, className }: FilterGroupProps): React.JSX.Element {
  return (
    <div className={cn('flex items-center gap-2', className)}>
      {label && <span className="text-[11px] font-mono uppercase text-neutral-500">{label}:</span>}
      <div className="flex items-center gap-1.5">{children}</div>
    </div>
  );
}

export interface PanelProps {
  children: React.ReactNode;
  className?: string;
}

export function Panel({ children, className }: PanelProps): React.JSX.Element {
  return (
    <div className={cn('border border-neutral-200 dark:border-neutral-800 bg-neutral-50/60 dark:bg-neutral-900/30 p-5 rounded-none space-y-4', className)}>
      {children}
    </div>
  );
}
