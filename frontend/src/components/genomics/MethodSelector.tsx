import React from 'react';
import { Activity, Binary, ArrowLeftRight } from 'lucide-react';
import { Badge } from '@/components/ui/Badge';
import { cn } from '@/lib/utils';
import type { ModelType } from './types';

export interface MethodSelectorProps {
  model: ModelType;
  onModelChange: (model: ModelType) => void;
  comparisonMode?: boolean;
  onToggleComparison?: () => void;
  className?: string;
}

export function MethodSelector({
  model,
  onModelChange,
  comparisonMode = false,
  onToggleComparison,
  className,
}: MethodSelectorProps): React.JSX.Element {
  return (
    <div className={cn('space-y-3', className)}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        {/* Segmented Control */}
        <div
          role="tablist"
          aria-label="GWAS Regression Model"
          className="inline-flex p-1 border border-neutral-200 dark:border-neutral-800 bg-neutral-100/70 dark:bg-neutral-900/50"
        >
          <button
            type="button"
            role="tab"
            aria-selected={model === 'linear'}
            onClick={() => onModelChange('linear')}
            className={cn(
              'flex items-center gap-2 px-3.5 py-1.5 text-xs font-mono tracking-wider uppercase transition-all cursor-pointer',
              model === 'linear'
                ? 'bg-white dark:bg-neutral-950 text-neutral-950 dark:text-neutral-100 font-semibold shadow-xs border border-neutral-300 dark:border-neutral-700'
                : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-200 border border-transparent'
            )}
          >
            <Activity className="w-3.5 h-3.5" />
            <span>Linear GWAS (Continuous)</span>
            <Badge variant="subtle" className="text-[10px] ml-1">OLS</Badge>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={model === 'logistic'}
            onClick={() => onModelChange('logistic')}
            className={cn(
              'flex items-center gap-2 px-3.5 py-1.5 text-xs font-mono tracking-wider uppercase transition-all cursor-pointer',
              model === 'logistic'
                ? 'bg-white dark:bg-neutral-950 text-neutral-950 dark:text-neutral-100 font-semibold shadow-xs border border-neutral-300 dark:border-neutral-700'
                : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-200 border border-transparent'
            )}
          >
            <Binary className="w-3.5 h-3.5" />
            <span>Logistic GWAS (Binary)</span>
            <Badge variant="subtle" className="text-[10px] ml-1">IRLS</Badge>
          </button>
        </div>

        {/* Optional Comparison Mode Toggle */}
        {onToggleComparison && (
          <button
            type="button"
            onClick={onToggleComparison}
            className={cn(
              'flex items-center gap-1.5 px-3 py-1.5 text-xs font-mono border transition-colors cursor-pointer',
              comparisonMode
                ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950 font-semibold'
                : 'border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950 text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100'
            )}
          >
            <ArrowLeftRight className="w-3.5 h-3.5" />
            <span>Side-by-Side Model Comparison</span>
          </button>
        )}
      </div>

      {/* Model Context Note */}
      <div className="text-xs font-sans text-neutral-600 dark:text-neutral-400 flex items-center justify-between border-l-2 border-neutral-300 dark:border-neutral-700 pl-3 py-0.5">
        <span>
          {model === 'linear' ? (
            <>
              <strong className="text-neutral-900 dark:text-neutral-100 font-semibold font-mono">
                Continuous Phenotype:
              </strong>{' '}
              Fitted via CUDA Frisch-Waugh-Lovell QR decomposition adjusting for 3 environmental covariates (N = 2,048).
            </>
          ) : (
            <>
              <strong className="text-neutral-900 dark:text-neutral-100 font-semibold font-mono">
                Binary Case-Control Phenotype:
              </strong>{' '}
              Fitted via CUDA Newton-Raphson iteratively reweighted least squares (IRLS) for log-odds (N = 2,048).
            </>
          )}
        </span>
        <span className="text-[11px] font-mono text-neutral-500 shrink-0 ml-4 hidden sm:inline">
          Dataset: synthetic_n2048_m1221_s42
        </span>
      </div>
    </div>
  );
}
