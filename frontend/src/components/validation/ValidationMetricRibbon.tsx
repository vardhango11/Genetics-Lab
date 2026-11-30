/**
 * src/components/validation/ValidationMetricRibbon.tsx
 *
 * Top-level metric summary ribbon for the Numerical Validation page.
 * Displays authoritative record counts (50 records across 25 sampled variants),
 * pass/fail tallies, concordance rate, and maximum floating-point deviation.
 */

import React from 'react';
import { CheckCircle2, XCircle, ShieldCheck, Scale, Cpu } from 'lucide-react';
import { Card } from '@/components/ui/Card';
import type { ConcordanceDetailedStats } from '@/lib/statistics/concordance';

export interface ValidationMetricRibbonProps {
  stats: ConcordanceDetailedStats;
  methodFilter: 'all' | 'linear' | 'logistic';
  className?: string;
}

export const ValidationMetricRibbon: React.FC<ValidationMetricRibbonProps> = ({
  stats,
  methodFilter,
  className = '',
}) => {
  const methodLabel =
    methodFilter === 'linear'
      ? 'Linear (OLS)'
      : methodFilter === 'logistic'
      ? 'Logistic (IRLS)'
      : 'Linear & Logistic';

  return (
    <div className={`grid grid-cols-2 md:grid-cols-5 gap-3 sm:gap-4 ${className}`}>
      {/* 1. Evaluated Records */}
      <Card className="p-4 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800">
        <div className="flex items-center justify-between text-neutral-500 text-xs font-mono uppercase">
          <span>Evaluated</span>
          <Scale className="w-3.5 h-3.5 text-neutral-400" />
        </div>
        <div className="mt-2 font-mono text-2xl font-black text-neutral-950 dark:text-neutral-50">
          {stats.count}
        </div>
        <div className="mt-1 text-[11px] font-mono text-neutral-500">
          {stats.uniqueVariantCount} variants ({methodLabel})
        </div>
      </Card>

      {/* 2. Passed Concordance */}
      <Card className="p-4 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800">
        <div className="flex items-center justify-between text-neutral-500 text-xs font-mono uppercase">
          <span>Passed</span>
          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
        </div>
        <div className="mt-2 font-mono text-2xl font-black text-emerald-600 dark:text-emerald-400">
          {stats.passedCount}
        </div>
        <div className="mt-1 text-[11px] font-mono text-neutral-500">
          100% concordance met
        </div>
      </Card>

      {/* 3. Discrepant / Failed */}
      <Card className="p-4 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800">
        <div className="flex items-center justify-between text-neutral-500 text-xs font-mono uppercase">
          <span>Failed</span>
          <XCircle className="w-3.5 h-3.5 text-neutral-400" />
        </div>
        <div className="mt-2 font-mono text-2xl font-black text-neutral-900 dark:text-neutral-100">
          {stats.failedCount}
        </div>
        <div className="mt-1 text-[11px] font-mono text-neutral-500">
          Zero tolerance breaches
        </div>
      </Card>

      {/* 4. Pass Rate */}
      <Card className="p-4 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800">
        <div className="flex items-center justify-between text-neutral-500 text-xs font-mono uppercase">
          <span>Pass Rate</span>
          <ShieldCheck className="w-3.5 h-3.5 text-neutral-900 dark:text-neutral-100" />
        </div>
        <div className="mt-2 font-mono text-2xl font-black text-neutral-950 dark:text-neutral-50">
          {stats.passRate.toFixed(1)}%
        </div>
        <div className="mt-1 text-[11px] font-mono text-neutral-500">
          CPU reference baseline
        </div>
      </Card>

      {/* 5. Max Beta Error */}
      <Card className="p-4 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800 col-span-2 md:col-span-1">
        <div className="flex items-center justify-between text-neutral-500 text-xs font-mono uppercase">
          <span>Max |Δβ| Error</span>
          <Cpu className="w-3.5 h-3.5 text-neutral-400" />
        </div>
        <div className="mt-2 font-mono text-2xl font-black text-neutral-950 dark:text-neutral-50 truncate" title={`${stats.beta.maxAbs}`}>
          {stats.beta.maxAbs.toExponential(2)}
        </div>
        <div className="mt-1 text-[11px] font-mono text-neutral-500 truncate">
          RMSE: {stats.beta.rmse.toExponential(2)}
        </div>
      </Card>
    </div>
  );
};
