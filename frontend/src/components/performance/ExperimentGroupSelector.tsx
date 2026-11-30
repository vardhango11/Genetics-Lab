/**
 * src/components/performance/ExperimentGroupSelector.tsx
 *
 * Experiment group selection controls.
 * Separates distinct experimental configurations to prevent conflation of incompatible scaling setups.
 */

import React from 'react';
import { Layers, Users, Dna, Database, LayoutGrid } from 'lucide-react';
import { cn } from '@/lib/utils';

export type ExperimentGroup =
  | 'four_tier'
  | 'experiment_a'
  | 'experiment_b'
  | 'large_scale'
  | 'all';

export interface ExperimentGroupSelectorProps {
  selectedGroup: ExperimentGroup;
  onSelectGroup: (group: ExperimentGroup) => void;
  className?: string;
}

export const ExperimentGroupSelector: React.FC<ExperimentGroupSelectorProps> = ({
  selectedGroup,
  onSelectGroup,
  className = '',
}) => {
  const groups: {
    id: ExperimentGroup;
    label: string;
    badge: string;
    icon: React.ReactNode;
    description: string;
  }[] = [
    {
      id: 'four_tier',
      label: 'Four-Tier Benchmarks',
      badge: '10MB – 1GB',
      icon: <Layers className="w-4 h-4" />,
      description: '3 repeated runs per tier (N=2,048; M=1,221 to 122,070) with warmup separation',
    },
    {
      id: 'experiment_a',
      label: 'Cohort Scaling (Exp A)',
      badge: 'N = 4k – 16k',
      icon: <Users className="w-4 h-4" />,
      description: 'Sample scaling holding variants fixed (M=122,070; 2GB to 8GB payloads)',
    },
    {
      id: 'experiment_b',
      label: 'Variant Scaling (Exp B)',
      badge: 'M = 250k – 1M',
      icon: <Dna className="w-4 h-4" />,
      description: 'Variant scaling holding cohort fixed (N=2,048; 2.05GB to 8.19GB payloads)',
    },
    {
      id: 'large_scale',
      label: 'Large-Scale Workloads',
      badge: '4GB – 50GB',
      icon: <Database className="w-4 h-4" />,
      description: 'Large cohorts up to 6.10M variants (synchronous 512-SNP streaming chunks)',
    },
    {
      id: 'all',
      label: 'All Experiments Overview',
      badge: 'Consolidated',
      icon: <LayoutGrid className="w-4 h-4" />,
      description: 'Side-by-side view across all four distinct experimental evaluation series',
    },
  ];

  return (
    <div className={cn('space-y-2', className)}>
      <div className="flex flex-wrap items-center gap-1.5 p-1 border border-neutral-200 dark:border-neutral-800 bg-neutral-100/70 dark:bg-neutral-900/50 rounded-lg">
        {groups.map((g) => {
          const isActive = selectedGroup === g.id;
          return (
            <button
              key={g.id}
              type="button"
              onClick={() => onSelectGroup(g.id)}
              className={cn(
                'flex items-center gap-2 px-3.5 py-2 text-xs font-mono tracking-tight transition-all rounded-md cursor-pointer',
                isActive
                  ? 'bg-white dark:bg-neutral-950 text-neutral-950 dark:text-neutral-50 font-bold shadow-xs border border-neutral-300 dark:border-neutral-700'
                  : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100 border border-transparent'
              )}
            >
              {g.icon}
              <span>{g.label}</span>
              <span
                className={cn(
                  'text-[10px] px-1.5 py-0.5 rounded font-mono',
                  isActive
                    ? 'bg-neutral-100 dark:bg-neutral-800 text-neutral-800 dark:text-neutral-200'
                    : 'bg-neutral-200/60 dark:bg-neutral-800/60 text-neutral-500'
                )}
              >
                {g.badge}
              </span>
            </button>
          );
        })}
      </div>

      {/* Active Group Description */}
      <div className="text-[11px] font-mono text-neutral-500 px-1 flex items-center gap-2">
        <span className="font-semibold text-neutral-700 dark:text-neutral-300 uppercase">
          Active Series:
        </span>
        <span>{groups.find((g) => g.id === selectedGroup)?.description}</span>
      </div>
    </div>
  );
};
