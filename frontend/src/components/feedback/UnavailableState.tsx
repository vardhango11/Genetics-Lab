import React from 'react';
import { AlertTriangle, FileText } from 'lucide-react';
import { cn } from '@/lib/utils';

export interface UnavailableStateProps {
  title?: string;
  reason?: string;
  provenanceNote?: string;
  className?: string;
}

export function UnavailableState({
  title = 'Research Artifact Unavailable',
  reason = 'This raw artifact was permanently removed prior to laboratory archival due to workstation storage limits.',
  provenanceNote = 'Reconciled summary statistics and step metrics remain authoritative in data_catalog.json.',
  className,
}: UnavailableStateProps): React.JSX.Element {
  return (
    <div
      className={cn(
        'p-5 border border-amber-300 dark:border-amber-900/40 bg-amber-50/40 dark:bg-neutral-900/30 text-neutral-800 dark:text-neutral-300 space-y-2.5 transition-colors',
        className
      )}
    >
      <div className="flex items-center gap-2 text-amber-700 dark:text-amber-400">
        <AlertTriangle className="w-4 h-4 stroke-[2]" />
        <h4 className="text-xs font-mono uppercase tracking-wider font-semibold text-neutral-900 dark:text-neutral-200">{title}</h4>
      </div>
      <p className="text-xs text-neutral-600 dark:text-neutral-400 leading-relaxed font-sans">{reason}</p>
      {provenanceNote && (
        <div className="flex items-start gap-1.5 pt-1 text-[11px] font-mono text-neutral-500">
          <FileText className="w-3.5 h-3.5 shrink-0 mt-0.5" />
          <span>{provenanceNote}</span>
        </div>
      )}
    </div>
  );
}
