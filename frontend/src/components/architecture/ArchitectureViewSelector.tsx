/**
 * src/components/architecture/ArchitectureViewSelector.tsx
 *
 * Tab selector for the four architecture views: Gyosa, Phase 1, Phase 2, Genetic Lab.
 */
import React from 'react';
import { cn } from '@/lib/utils';

export type ArchitectureView = 'gyosa' | 'phase1' | 'phase2' | 'geneticlab';

export interface ArchitectureViewSelectorProps {
  activeView: ArchitectureView;
  onViewChange: (view: ArchitectureView) => void;
  className?: string;
}

const VIEWS: { id: ArchitectureView; label: string; description: string }[] = [
  {
    id: 'gyosa',
    label: 'Gyosa',
    description: 'Intel SGX + Apache Spark reference architecture',
  },
  {
    id: 'phase1',
    label: 'Phase 1',
    description: 'GPU-accelerated privacy-aware GWAS (implemented)',
  },
  {
    id: 'phase2',
    label: 'Phase 2',
    description: 'Proposed distributed + hardware TEE architecture',
  },
  {
    id: 'geneticlab',
    label: 'Genetic Lab',
    description: 'Application data flow and component architecture',
  },
];

export function ArchitectureViewSelector({
  activeView,
  onViewChange,
  className,
}: ArchitectureViewSelectorProps): React.JSX.Element {
  return (
    <div className={cn('space-y-2', className)}>
      <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
        Architecture View
      </div>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
        {VIEWS.map((view) => (
          <button
            key={view.id}
            onClick={() => onViewChange(view.id)}
            className={cn(
              'text-left p-3 border transition-colors focus:outline-none focus:ring-1 focus:ring-neutral-400',
              activeView === view.id
                ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-neutral-100 dark:text-neutral-900'
                : 'border-neutral-200 dark:border-neutral-800 bg-transparent text-neutral-700 dark:text-neutral-300 hover:border-neutral-400 dark:hover:border-neutral-600'
            )}
          >
            <div className="text-xs font-mono font-semibold uppercase tracking-wider">
              {view.label}
            </div>
            <div
              className={cn(
                'text-[11px] font-sans leading-tight mt-1',
                activeView === view.id
                  ? 'text-neutral-400 dark:text-neutral-600'
                  : 'text-neutral-500 dark:text-neutral-500'
              )}
            >
              {view.description}
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}
