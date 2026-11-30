import React from 'react';
import { getClassificationBadge } from '@/lib/data/metadata';
import type { DataClassification } from '@/lib/data/types';
import { Tooltip } from '@/components/ui/Tooltip';
import { cn } from '@/lib/utils';

export interface DataProvenanceBadgeProps {
  classification: DataClassification;
  showTooltip?: boolean;
  className?: string;
}

export function DataProvenanceBadge({
  classification,
  showTooltip = true,
  className,
}: DataProvenanceBadgeProps): React.JSX.Element {
  const badge = getClassificationBadge(classification);

  const element = (
    <span
      className={cn(
        'inline-flex items-center px-1.5 py-0.5 text-[10px] font-mono uppercase tracking-wider border rounded-none font-medium select-none',
        badge.colorClass,
        className
      )}
    >
      {badge.label}
    </span>
  );

  if (!showTooltip) return element;

  return <Tooltip content={badge.description}>{element}</Tooltip>;
}
