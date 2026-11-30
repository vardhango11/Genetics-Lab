/**
 * src/components/validation/ValidationDetailDrawer.tsx
 *
 * Detailed side-by-side parameter comparison inspection drawer for an individual
 * validation record. Compares GPU CUDA single-precision vs CPU Statsmodels baseline.
 */

import React, { useEffect } from 'react';
import { X, CheckCircle2, XCircle, Sparkles, Scale, Info } from 'lucide-react';
import { Badge } from '@/components/ui/Badge';
import type { ValidationRecord } from '@/lib/data/types';

export interface ValidationDetailDrawerProps {
  record: ValidationRecord | null;
  onClose: () => void;
}

export const ValidationDetailDrawer: React.FC<ValidationDetailDrawerProps> = ({
  record,
  onClose,
}) => {
  // ESC key handler
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onClose]);

  if (!record) return null;

  const isLogistic = record.model_type === 'logistic';

  return (
    <div className="fixed inset-0 z-50 overflow-hidden bg-neutral-950/40 backdrop-blur-xs flex justify-end animate-in fade-in duration-200">
      <div
        className="w-full max-w-xl bg-white dark:bg-neutral-900 border-l border-neutral-200 dark:border-neutral-800 h-full shadow-2xl flex flex-col"
        role="dialog"
        aria-modal="true"
      >
        {/* Header */}
        <div className="p-5 border-b border-neutral-200 dark:border-neutral-800 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-lg bg-neutral-100 dark:bg-neutral-800 text-neutral-900 dark:text-neutral-100">
              <Scale className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h3 className="font-mono text-base font-bold text-neutral-950 dark:text-neutral-50">
                  {record.variant_id}
                </h3>
                <Badge variant={record.passed ? 'outline' : 'subtle'} className="font-mono text-[10px]">
                  {record.model_type.toUpperCase()}
                </Badge>
                {record.is_causal && (
                  <Badge variant="subtle" className="text-amber-700 dark:text-amber-300 font-mono text-[10px] flex items-center gap-1">
                    <Sparkles className="w-2.5 h-2.5" />
                    Planted Causal Locus
                  </Badge>
                )}
              </div>
              <p className="text-xs font-mono text-neutral-500 mt-0.5">
                Variant Index: #{record.variant_index} • Concordance Inspection
              </p>
            </div>
          </div>

          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors"
            aria-label="Close drawer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Content */}
        <div className="flex-1 overflow-y-auto p-5 space-y-6">
          {/* Status Ribbon */}
          <div
            className={`p-4 rounded-lg border font-mono text-xs flex items-center justify-between ${
              record.passed
                ? 'border-emerald-200 dark:border-emerald-900/60 bg-emerald-50/40 dark:bg-emerald-950/20 text-emerald-900 dark:text-emerald-200'
                : 'border-red-200 dark:border-red-900/60 bg-red-50/40 dark:bg-red-950/20 text-red-900 dark:text-red-200'
            }`}
          >
            <div className="flex items-center gap-2">
              {record.passed ? (
                <CheckCircle2 className="w-5 h-5 text-emerald-600 dark:text-emerald-400" />
              ) : (
                <XCircle className="w-5 h-5 text-red-600 dark:text-red-400" />
              )}
              <div>
                <span className="font-bold">
                  Concordance Status: {record.passed ? 'PASSED' : 'REJECTED'}
                </span>
                <div className="text-[11px] opacity-80 mt-0.5">
                  Evaluation: {record.reasons || 'All tolerances verified'}
                </div>
              </div>
            </div>

            <div className="text-right text-[11px]">
              <div>GPU: <strong>{record.gpu_status}</strong></div>
              <div>CPU: <strong>{record.ref_status}</strong></div>
            </div>
          </div>

          {/* Side-by-Side Comparison Table */}
          <div className="border border-neutral-200 dark:border-neutral-800 rounded-lg overflow-hidden">
            <table className="w-full text-left font-mono text-xs">
              <thead className="bg-neutral-100 dark:bg-neutral-800 text-neutral-700 dark:text-neutral-300">
                <tr>
                  <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800">Metric</th>
                  <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">CUDA GPU</th>
                  <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">CPU Reference</th>
                  <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">Absolute Diff</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-200 dark:divide-neutral-800 text-neutral-800 dark:text-neutral-200">
                {/* Effect Beta */}
                <tr>
                  <td className="p-2.5 font-semibold">Effect Size (β)</td>
                  <td className="p-2.5 text-right">{record.gpu_beta.toFixed(8)}</td>
                  <td className="p-2.5 text-right">{record.ref_beta.toFixed(8)}</td>
                  <td className="p-2.5 text-right font-semibold text-neutral-900 dark:text-neutral-100">
                    {record.abs_beta_err.toExponential(3)}
                  </td>
                </tr>

                {/* Relative Beta */}
                <tr className="bg-neutral-50/50 dark:bg-neutral-800/20 text-[11px] text-neutral-500">
                  <td className="p-2 pl-4">└ Relative Error</td>
                  <td colSpan={2} className="p-2 text-center">—</td>
                  <td className="p-2 text-right">{record.rel_beta_err.toExponential(3)}</td>
                </tr>

                {/* Std Error */}
                <tr>
                  <td className="p-2.5 font-semibold">Standard Error (SE)</td>
                  <td className="p-2.5 text-right">{record.gpu_se.toFixed(8)}</td>
                  <td className="p-2.5 text-right">{record.ref_se.toFixed(8)}</td>
                  <td className="p-2.5 text-right font-semibold text-neutral-900 dark:text-neutral-100">
                    {record.abs_se_err.toExponential(3)}
                  </td>
                </tr>

                {/* Relative SE */}
                <tr className="bg-neutral-50/50 dark:bg-neutral-800/20 text-[11px] text-neutral-500">
                  <td className="p-2 pl-4">└ Relative Error</td>
                  <td colSpan={2} className="p-2 text-center">—</td>
                  <td className="p-2 text-right">{record.rel_se_err.toExponential(3)}</td>
                </tr>

                {/* Statistic */}
                <tr>
                  <td className="p-2.5 font-semibold">
                    {isLogistic ? 'Wald Statistic (z)' : 't-Statistic'}
                  </td>
                  <td className="p-2.5 text-right">{record.gpu_stat.toFixed(6)}</td>
                  <td className="p-2.5 text-right">{record.ref_stat.toFixed(6)}</td>
                  <td className="p-2.5 text-right font-semibold text-neutral-900 dark:text-neutral-100">
                    {record.abs_stat_err.toExponential(3)}
                  </td>
                </tr>

                {/* P-Value */}
                <tr>
                  <td className="p-2.5 font-semibold">P-Value</td>
                  <td className="p-2.5 text-right">{record.gpu_p.toExponential(4)}</td>
                  <td className="p-2.5 text-right">{record.ref_p.toExponential(4)}</td>
                  <td className="p-2.5 text-right font-semibold text-neutral-900 dark:text-neutral-100">
                    {record.p_log_diff.toExponential(3)} (log₁₀)
                  </td>
                </tr>

                {/* Odds Ratio (Logistic only) */}
                {isLogistic && (
                  <tr>
                    <td className="p-2.5 font-semibold">Odds Ratio (OR)</td>
                    <td className="p-2.5 text-right">
                      {record.gpu_or !== null ? record.gpu_or.toFixed(6) : '—'}
                    </td>
                    <td className="p-2.5 text-right">
                      {record.ref_or !== null ? record.ref_or.toFixed(6) : '—'}
                    </td>
                    <td className="p-2.5 text-right font-semibold text-neutral-900 dark:text-neutral-100">
                      {record.gpu_or !== null && record.ref_or !== null
                        ? Math.abs(record.gpu_or - record.ref_or).toExponential(3)
                        : '—'}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          {/* Technical Disclosure */}
          <div className="p-4 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-800/30 rounded-lg space-y-2 text-xs font-mono text-neutral-600 dark:text-neutral-400">
            <div className="flex items-center gap-1.5 font-bold text-neutral-900 dark:text-neutral-100">
              <Info className="w-3.5 h-3.5" />
              Numerical Baseline Architecture
            </div>
            <p className="leading-relaxed">
              The GPU result was produced using custom CUDA C++ kernels compiled with <code>nvcc</code> targeting SM 8.9 (NVIDIA RTX 2000 Ada). The CPU reference model was fitted independently using Python 3.12 with Statsmodels OLS (linear) and GLM Binomial (logistic) in double-precision 64-bit IEEE 754 arithmetic.
            </p>
          </div>
        </div>

        {/* Footer */}
        <div className="p-4 border-t border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-900/60 flex justify-end">
          <button
            onClick={onClose}
            className="px-4 py-2 rounded-lg bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900 font-mono text-xs font-bold hover:bg-neutral-800 dark:hover:bg-neutral-200 transition-colors"
          >
            Close Inspector
          </button>
        </div>
      </div>
    </div>
  );
};
