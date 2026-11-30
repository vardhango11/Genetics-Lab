import React from 'react';
import { Sliders, HelpCircle } from 'lucide-react';
import { Input } from '@/components/ui/Input';
import { Tooltip } from '@/components/ui/Tooltip';
import { cn } from '@/lib/utils';
import type { SignificanceMethod } from './types';

export interface ThresholdSelectorProps {
  method: SignificanceMethod;
  onMethodChange: (method: SignificanceMethod) => void;
  customThreshold: number;
  onCustomThresholdChange: (val: number) => void;
  fdrAlpha: number;
  onFdrAlphaChange: (val: number) => void;
  totalVariants: number;
  className?: string;
}

export function ThresholdSelector({
  method,
  onMethodChange,
  customThreshold,
  onCustomThresholdChange,
  fdrAlpha,
  onFdrAlphaChange,
  totalVariants,
  className,
}: ThresholdSelectorProps): React.JSX.Element {
  const bonferroniP = 0.05 / (totalVariants || 1221);

  return (
    <div className={cn('p-3.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30 space-y-3', className)}>
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-neutral-200 dark:border-neutral-800 pb-2.5">
        <div className="flex items-center gap-2">
          <Sliders className="w-3.5 h-3.5 text-neutral-700 dark:text-neutral-300" />
          <span className="text-xs font-mono uppercase tracking-wider font-semibold text-neutral-900 dark:text-neutral-100">
            Significance Criterion & Threshold Controls
          </span>
        </div>
        <div className="flex items-center gap-1.5 text-[11px] font-mono text-neutral-500">
          <span>Family: N = {totalVariants.toLocaleString()} tested variants</span>
          <Tooltip content="Multiple testing corrections are strictly evaluated across the complete pre-specified test family (1,221 variants), never subsetted by table or chromosome filters.">
            <HelpCircle className="w-3.5 h-3.5 text-neutral-400 hover:text-neutral-600 dark:hover:text-neutral-300 cursor-help" />
          </Tooltip>
        </div>
      </div>

      {/* Threshold Option Buttons */}
      <div className="flex flex-wrap items-center gap-1.5">
        {/* Bonferroni */}
        <button
          type="button"
          onClick={() => onMethodChange('bonferroni')}
          className={cn(
            'px-2.5 py-1 text-xs font-mono border transition-all cursor-pointer',
            method === 'bonferroni'
              ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950 font-semibold shadow-xs'
              : 'border-neutral-300 dark:border-neutral-700 bg-white dark:bg-neutral-950 text-neutral-700 dark:text-neutral-300 hover:border-neutral-400'
          )}
        >
          Bonferroni (α = 0.05 / M ≈ {bonferroniP.toExponential(2)})
        </button>

        {/* Genome-Wide */}
        <button
          type="button"
          onClick={() => onMethodChange('genome_wide')}
          className={cn(
            'px-2.5 py-1 text-xs font-mono border transition-all cursor-pointer',
            method === 'genome_wide'
              ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950 font-semibold shadow-xs'
              : 'border-neutral-300 dark:border-neutral-700 bg-white dark:bg-neutral-950 text-neutral-700 dark:text-neutral-300 hover:border-neutral-400'
          )}
        >
          Genome-wide (5×10⁻⁸)
        </button>

        {/* Suggestive */}
        <button
          type="button"
          onClick={() => onMethodChange('suggestive')}
          className={cn(
            'px-2.5 py-1 text-xs font-mono border transition-all cursor-pointer',
            method === 'suggestive'
              ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950 font-semibold shadow-xs'
              : 'border-neutral-300 dark:border-neutral-700 bg-white dark:bg-neutral-950 text-neutral-700 dark:text-neutral-300 hover:border-neutral-400'
          )}
        >
          Suggestive (1×10⁻⁵)
        </button>

        {/* FDR */}
        <button
          type="button"
          onClick={() => onMethodChange('fdr')}
          className={cn(
            'px-2.5 py-1 text-xs font-mono border transition-all cursor-pointer',
            method === 'fdr'
              ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950 font-semibold shadow-xs'
              : 'border-neutral-300 dark:border-neutral-700 bg-white dark:bg-neutral-950 text-neutral-700 dark:text-neutral-300 hover:border-neutral-400'
          )}
        >
          Benjamini-Hochberg FDR (q ≤ {fdrAlpha})
        </button>

        {/* Nominal */}
        <button
          type="button"
          onClick={() => onMethodChange('nominal')}
          className={cn(
            'px-2.5 py-1 text-xs font-mono border transition-all cursor-pointer',
            method === 'nominal'
              ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950 font-semibold shadow-xs'
              : 'border-neutral-300 dark:border-neutral-700 bg-white dark:bg-neutral-950 text-neutral-700 dark:text-neutral-300 hover:border-neutral-400'
          )}
        >
          Nominal (p ≤ 0.05)
        </button>

        {/* Custom */}
        <button
          type="button"
          onClick={() => onMethodChange('custom')}
          className={cn(
            'px-2.5 py-1 text-xs font-mono border transition-all cursor-pointer',
            method === 'custom'
              ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950 font-semibold shadow-xs'
              : 'border-neutral-300 dark:border-neutral-700 bg-white dark:bg-neutral-950 text-neutral-700 dark:text-neutral-300 hover:border-neutral-400'
          )}
        >
          Custom p-value
        </button>
      </div>

      {/* Sub-inputs when Custom or FDR is active */}
      {method === 'custom' && (
        <div className="flex items-center gap-3 pt-1 text-xs font-mono">
          <label htmlFor="custom-p-input" className="text-neutral-600 dark:text-neutral-400">
            Custom Threshold p-value:
          </label>
          <Input
            id="custom-p-input"
            type="number"
            step="any"
            min={1e-300}
            max={1.0}
            value={customThreshold}
            onChange={(e) => onCustomThresholdChange(parseFloat(e.target.value) || 0.05)}
            className="w-40 font-mono text-xs h-7"
          />
          <span className="text-[11px] text-neutral-500">
            -log₁₀(p) = {(-Math.log10(Math.max(1e-300, customThreshold))).toFixed(2)}
          </span>
        </div>
      )}

      {method === 'fdr' && (
        <div className="flex items-center gap-3 pt-1 text-xs font-mono">
          <label htmlFor="fdr-alpha-input" className="text-neutral-600 dark:text-neutral-400">
            FDR Target Rate (α):
          </label>
          <Input
            id="fdr-alpha-input"
            type="number"
            step="0.01"
            min={0.001}
            max={0.5}
            value={fdrAlpha}
            onChange={(e) => onFdrAlphaChange(parseFloat(e.target.value) || 0.05)}
            className="w-28 font-mono text-xs h-7"
          />
          <span className="text-[11px] text-neutral-500">
            Controls expected false discovery rate across all 1,221 hypotheses.
          </span>
        </div>
      )}
    </div>
  );
}
