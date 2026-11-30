/**
 * src/components/genomics/VariantDetailDrawer.tsx
 *
 * Slide-over drawer for inspecting individual variant association statistics,
 * confidence intervals, odds ratios, causal ground-truth recovery, and QC properties.
 */

import React, { useEffect } from 'react';
import {
  X,
  Target,
  Dna,
  Activity,
  CheckCircle2,
  AlertTriangle,
  ArrowRightLeft,
  ShieldCheck,
  Scale,
} from 'lucide-react';
import type { ModelType, EnrichedVariant } from './types';
import type { VariantMetadata, VariantQC } from '@/lib/data/types';
import { formatScientific, formatNumber } from '@/lib/statistics/formatting';

export interface VariantDetailDrawerProps {
  variantId: string | null;
  onClose: () => void;
  activeModel: ModelType;
  onModelChange: (model: ModelType) => void;
  linearVariant?: EnrichedVariant;
  logisticVariant?: EnrichedVariant;
  metadata?: VariantMetadata;
  qc?: VariantQC;
}

export const VariantDetailDrawer: React.FC<VariantDetailDrawerProps> = ({
  variantId,
  onClose,
  activeModel,
  onModelChange,
  linearVariant,
  logisticVariant,
  metadata,
  qc,
}) => {
  // ESC key listener to dismiss drawer
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onClose]);

  if (!variantId) return null;

  const activeVariant = activeModel === 'linear' ? linearVariant : logisticVariant;
  const otherModel: ModelType = activeModel === 'linear' ? 'logistic' : 'linear';
  const otherVariant = activeModel === 'linear' ? logisticVariant : linearVariant;

  const isCausal = activeVariant?.is_causal ?? false;
  const isSignificant = activeVariant?.is_significant ?? false;

  // Causal ground truth calculations
  const trueBeta =
    activeModel === 'linear'
      ? activeVariant?.true_continuous_beta
      : activeVariant?.true_binary_beta;
  const measuredBeta = activeVariant?.effect_beta;
  const estimationError =
    trueBeta !== undefined && measuredBeta !== undefined
      ? Math.abs(measuredBeta - trueBeta)
      : undefined;

  return (
    <div
      className="fixed inset-0 z-50 overflow-hidden bg-black/60 backdrop-blur-xs transition-opacity"
      aria-labelledby="drawer-title"
      role="dialog"
      aria-modal="true"
      onClick={onClose}
    >
      <div className="fixed inset-y-0 right-0 flex max-w-full pl-10">
        <div
          className="w-screen max-w-md md:max-w-xl bg-white dark:bg-neutral-950 border-l border-neutral-200 dark:border-neutral-800 shadow-2xl flex flex-col justify-between overflow-y-auto"
          onClick={(e) => e.stopPropagation()}
        >
          {/* Drawer Header */}
          <div className="p-6 border-b border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/50">
            <div className="flex items-start justify-between">
              <div>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-2xl font-bold tracking-tight text-neutral-950 dark:text-neutral-50">
                    {variantId}
                  </span>
                  {isCausal ? (
                    <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-neutral-900 text-white dark:bg-neutral-100 dark:text-neutral-900">
                      <Target className="w-3 h-3" />
                      Planted Causal Locus
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium bg-neutral-100 text-neutral-700 dark:bg-neutral-800 dark:text-neutral-300">
                      Simulation Locus
                    </span>
                  )}
                </div>

                <div className="mt-2 flex flex-wrap items-center gap-3 text-xs font-mono text-neutral-600 dark:text-neutral-400">
                  <span className="flex items-center gap-1">
                    <Dna className="w-3.5 h-3.5" />
                    Chr {activeVariant?.chromosome ?? '?'}:{formatNumber(activeVariant?.position ?? 0)}
                  </span>
                  {metadata && (
                    <span className="px-2 py-0.5 bg-neutral-100 dark:bg-neutral-800 rounded font-semibold text-neutral-800 dark:text-neutral-200">
                      REF: {metadata.ref} / ALT: {metadata.alt}
                    </span>
                  )}
                  <span>
                    Status:{' '}
                    <span
                      className={`font-semibold ${
                        isSignificant
                          ? 'text-neutral-950 dark:text-neutral-50 underline decoration-2'
                          : 'text-neutral-500'
                      }`}
                    >
                      {isSignificant ? 'SIGNIFICANT' : 'NOT SIGNIFICANT'}
                    </span>
                  </span>
                </div>
              </div>

              <button
                type="button"
                onClick={onClose}
                className="p-2 rounded-md text-neutral-500 hover:text-neutral-950 dark:hover:text-neutral-50 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors"
                title="Close drawer (Esc)"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Model Switcher Tab inside Drawer */}
            <div className="mt-5 flex items-center justify-between pt-4 border-t border-neutral-200 dark:border-neutral-800">
              <span className="text-xs uppercase tracking-wider font-mono text-neutral-500">
                Viewing Association Model:
              </span>
              <div className="inline-flex p-0.5 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-900">
                <button
                  type="button"
                  onClick={() => onModelChange('linear')}
                  className={`px-3 py-1 text-xs font-mono rounded-md transition-colors ${
                    activeModel === 'linear'
                      ? 'bg-white dark:bg-neutral-800 text-neutral-950 dark:text-neutral-50 shadow-xs font-bold'
                      : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-200'
                  }`}
                >
                  Linear (OLS)
                </button>
                <button
                  type="button"
                  onClick={() => onModelChange('logistic')}
                  className={`px-3 py-1 text-xs font-mono rounded-md transition-colors ${
                    activeModel === 'logistic'
                      ? 'bg-white dark:bg-neutral-800 text-neutral-950 dark:text-neutral-50 shadow-xs font-bold'
                      : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-200'
                  }`}
                >
                  Logistic (IRLS)
                </button>
              </div>
            </div>
          </div>

          {/* Drawer Body */}
          <div className="p-6 space-y-6 flex-1">
            {/* Primary Association Statistics Grid */}
            <div>
              <h4 className="text-xs font-mono uppercase tracking-wider text-neutral-500 mb-3 flex items-center gap-1.5">
                <Activity className="w-4 h-4" />
                Regression Association Statistics
              </h4>

              {activeVariant ? (
                <div className="grid grid-cols-2 gap-3">
                  <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30">
                    <span className="text-xs text-neutral-500">Effect Size (β)</span>
                    <div className="font-mono text-lg font-bold text-neutral-950 dark:text-neutral-50">
                      {activeVariant.effect_beta > 0 ? '+' : ''}
                      {activeVariant.effect_beta.toFixed(5)}
                    </div>
                    <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
                      95% CI: [{activeVariant.ci_lower.toFixed(4)}, {activeVariant.ci_upper.toFixed(4)}]
                    </div>
                  </div>

                  <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30">
                    <span className="text-xs text-neutral-500">Standard Error (SE)</span>
                    <div className="font-mono text-lg font-bold text-neutral-950 dark:text-neutral-50">
                      {activeVariant.standard_error.toFixed(5)}
                    </div>
                    <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
                      SE Ratio: {(Math.abs(activeVariant.effect_beta) / activeVariant.standard_error).toFixed(2)}x
                    </div>
                  </div>

                  <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30">
                    <span className="text-xs text-neutral-500">
                      Test Statistic ({activeModel === 'linear' ? 't-stat' : 'Wald z-stat'})
                    </span>
                    <div className="font-mono text-lg font-bold text-neutral-950 dark:text-neutral-50">
                      {activeVariant.statistic.toFixed(4)}
                    </div>
                    <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
                      N = {activeVariant.sample_count} samples
                    </div>
                  </div>

                  <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30">
                    <span className="text-xs text-neutral-500">p-value</span>
                    <div className="font-mono text-lg font-bold text-neutral-950 dark:text-neutral-50">
                      {formatScientific(activeVariant.p_value)}
                    </div>
                    <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
                      -log₁₀(p) = {activeVariant.neg_log10_p.toFixed(3)}
                    </div>
                  </div>

                  {/* Logistic Specific Odds Ratio */}
                  {activeModel === 'logistic' && (
                    <>
                      <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30">
                        <span className="text-xs text-neutral-500">Odds Ratio (OR = e^β)</span>
                        <div className="font-mono text-lg font-bold text-neutral-950 dark:text-neutral-50">
                          {(activeVariant.odds_ratio ?? Math.exp(activeVariant.effect_beta)).toFixed(4)}
                        </div>
                        <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
                          95% CI: [
                          {(activeVariant.or_ci_lower ?? Math.exp(activeVariant.ci_lower)).toFixed(3)},{' '}
                          {(activeVariant.or_ci_upper ?? Math.exp(activeVariant.ci_upper)).toFixed(3)}]
                        </div>
                      </div>

                      <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30">
                        <span className="text-xs text-neutral-500">IRLS Optimization</span>
                        <div className="flex items-center gap-1.5 mt-1 font-mono text-sm font-semibold text-neutral-950 dark:text-neutral-50">
                          {activeVariant.converged !== false ? (
                            <span className="inline-flex items-center gap-1 text-emerald-600 dark:text-emerald-400">
                              <CheckCircle2 className="w-4 h-4" /> Converged
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 text-amber-600 dark:text-amber-400">
                              <AlertTriangle className="w-4 h-4" /> Did not converge
                            </span>
                          )}
                        </div>
                        <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
                          {activeVariant.iterations ?? 4} Newton-Raphson iterations
                        </div>
                      </div>
                    </>
                  )}
                </div>
              ) : (
                <div className="p-4 text-center text-sm font-mono text-neutral-500 border border-dashed border-neutral-300 dark:border-neutral-800 rounded-lg">
                  No association record available for this model.
                </div>
              )}
            </div>

            {/* Planted Causal Ground Truth Comparison */}
            {isCausal && (
              <div className="p-4 rounded-xl border border-neutral-300 dark:border-neutral-700 bg-neutral-100/60 dark:bg-neutral-900/60 space-y-3">
                <div className="flex items-center justify-between">
                  <h4 className="text-xs font-mono uppercase tracking-wider font-bold text-neutral-900 dark:text-neutral-100 flex items-center gap-1.5">
                    <Target className="w-4 h-4" />
                    Planted Simulation Ground Truth
                  </h4>
                  <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-neutral-200 dark:bg-neutral-800 text-neutral-800 dark:text-neutral-200 font-semibold">
                    Known Causal Locus
                  </span>
                </div>

                <div className="grid grid-cols-3 gap-2 text-center pt-1 font-mono">
                  <div className="p-2 rounded bg-white dark:bg-neutral-950 border border-neutral-200 dark:border-neutral-800">
                    <span className="text-[10px] text-neutral-500 uppercase block">Planted β</span>
                    <span className="text-sm font-bold text-neutral-950 dark:text-neutral-50">
                      {trueBeta !== undefined ? (trueBeta > 0 ? `+${trueBeta.toFixed(4)}` : trueBeta.toFixed(4)) : 'N/A'}
                    </span>
                  </div>
                  <div className="p-2 rounded bg-white dark:bg-neutral-950 border border-neutral-200 dark:border-neutral-800">
                    <span className="text-[10px] text-neutral-500 uppercase block">Estimated β</span>
                    <span className="text-sm font-bold text-neutral-950 dark:text-neutral-50">
                      {measuredBeta !== undefined
                        ? (measuredBeta > 0 ? `+${measuredBeta.toFixed(4)}` : measuredBeta.toFixed(4))
                        : 'N/A'}
                    </span>
                  </div>
                  <div className="p-2 rounded bg-white dark:bg-neutral-950 border border-neutral-200 dark:border-neutral-800">
                    <span className="text-[10px] text-neutral-500 uppercase block">Error |β̂ - β*|</span>
                    <span className="text-sm font-bold text-neutral-950 dark:text-neutral-50">
                      {estimationError !== undefined ? estimationError.toFixed(4) : 'N/A'}
                    </span>
                  </div>
                </div>

                <p className="text-xs text-neutral-600 dark:text-neutral-400 leading-relaxed">
                  This variant is one of the 5 deliberately planted causal loci in the benchmark cohort
                  (heritability h² = 0.30). In {activeModel} regression, the estimated effect is{' '}
                  <strong className="text-neutral-900 dark:text-neutral-100 font-mono">
                    {measuredBeta?.toFixed(4)}
                  </strong>{' '}
                  versus the true ground truth of{' '}
                  <strong className="text-neutral-900 dark:text-neutral-100 font-mono">
                    {trueBeta?.toFixed(4)}
                  </strong>
                  .
                </p>
              </div>
            )}

            {/* Quality Control & Allele Frequency */}
            <div>
              <h4 className="text-xs font-mono uppercase tracking-wider text-neutral-500 mb-3 flex items-center gap-1.5">
                <ShieldCheck className="w-4 h-4" />
                Quality Control & Allele Frequency Metrics
              </h4>

              <div className="grid grid-cols-2 gap-3 text-xs font-mono">
                <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30">
                  <span className="text-neutral-500">Minor Allele Frequency (MAF)</span>
                  <div className="text-base font-bold text-neutral-950 dark:text-neutral-50 mt-0.5">
                    {qc ? (qc.maf * 100).toFixed(2) + '%' : metadata ? (metadata.maf_target * 100).toFixed(1) + '%' : 'N/A'}
                  </div>
                  {metadata && (
                    <span className="text-[10px] text-neutral-500">
                      Target MAF: {(metadata.maf_target * 100).toFixed(1)}%
                    </span>
                  )}
                </div>

                <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30">
                  <span className="text-neutral-500">Minor Allele Count (MAC)</span>
                  <div className="text-base font-bold text-neutral-950 dark:text-neutral-50 mt-0.5">
                    {qc ? formatNumber(qc.mac) : 'N/A'}
                  </div>
                  <span className="text-[10px] text-neutral-500">
                    Cohort: 2N = 4,096 alleles
                  </span>
                </div>

                <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30">
                  <span className="text-neutral-500">Call Rate</span>
                  <div className="text-base font-bold text-neutral-950 dark:text-neutral-50 mt-0.5">
                    {qc ? (qc.call_rate * 100).toFixed(1) + '%' : '100.0%'}
                  </div>
                  <span className="text-[10px] text-neutral-500">0 missing genotypes</span>
                </div>

                <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30">
                  <span className="text-neutral-500">Genotype Variance</span>
                  <div className="text-base font-bold text-neutral-950 dark:text-neutral-50 mt-0.5">
                    {qc ? qc.genotype_variance.toFixed(4) : 'N/A'}
                  </div>
                  <span className="text-[10px] text-neutral-500">
                    2·p·(1-p) Hardy-Weinberg
                  </span>
                </div>
              </div>
            </div>

            {/* Cross-Model Comparison Link */}
            {otherVariant && (
              <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-mono uppercase tracking-wider text-neutral-500 flex items-center gap-1.5">
                    <Scale className="w-3.5 h-3.5" />
                    Alternative Model ({otherModel})
                  </span>
                  <button
                    type="button"
                    onClick={() => onModelChange(otherModel)}
                    className="inline-flex items-center gap-1 text-xs font-mono text-neutral-950 dark:text-neutral-50 underline hover:no-underline font-semibold"
                  >
                    Switch to {otherModel} <ArrowRightLeft className="w-3 h-3" />
                  </button>
                </div>

                <div className="mt-2 text-xs font-mono flex items-center justify-between">
                  <span>
                    β = {otherVariant.effect_beta.toFixed(4)} ± {otherVariant.standard_error.toFixed(4)}
                  </span>
                  <span>
                    p = {formatScientific(otherVariant.p_value)} (-log₁₀p = {otherVariant.neg_log10_p.toFixed(2)})
                  </span>
                </div>
              </div>
            )}

            {/* Plain-English Scientific Interpretation */}
            <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 space-y-2">
              <h4 className="text-xs font-mono uppercase tracking-wider font-semibold text-neutral-900 dark:text-neutral-100">
                Scientific Research Interpretation
              </h4>
              <p className="text-xs text-neutral-600 dark:text-neutral-400 leading-relaxed">
                {activeModel === 'linear' ? (
                  <>
                    In continuous ordinary least squares (OLS) regression, variant{' '}
                    <code className="font-mono text-neutral-900 dark:text-neutral-100">{variantId}</code>{' '}
                    exhibits an estimated effect of{' '}
                    <strong className="font-mono text-neutral-900 dark:text-neutral-100">
                      β = {activeVariant?.effect_beta.toFixed(4)}
                    </strong>{' '}
                    standard deviation units per copy of the alternate allele, with standard error{' '}
                    <strong className="font-mono text-neutral-900 dark:text-neutral-100">
                      SE = {activeVariant?.standard_error.toFixed(4)}
                    </strong>
                    . It {isSignificant ? 'achieves statistical significance' : 'does not reach significance'}{' '}
                    under the current threshold criteria (p = {formatScientific(activeVariant?.p_value ?? 1)}).
                  </>
                ) : (
                  <>
                    In binary logistic regression (IRLS), variant{' '}
                    <code className="font-mono text-neutral-900 dark:text-neutral-100">{variantId}</code>{' '}
                    yields a log-odds effect of{' '}
                    <strong className="font-mono text-neutral-900 dark:text-neutral-100">
                      β = {activeVariant?.effect_beta.toFixed(4)}
                    </strong>
                    , corresponding to an odds ratio of{' '}
                    <strong className="font-mono text-neutral-900 dark:text-neutral-100">
                      OR = {(activeVariant?.odds_ratio ?? Math.exp(activeVariant?.effect_beta ?? 0)).toFixed(3)}
                    </strong>{' '}
                    (95% CI: [
                    {(activeVariant?.or_ci_lower ?? Math.exp(activeVariant?.ci_lower ?? 0)).toFixed(3)},{' '}
                    {(activeVariant?.or_ci_upper ?? Math.exp(activeVariant?.ci_upper ?? 0)).toFixed(3)}
                    ]). It {isSignificant ? 'surpasses the significance threshold' : 'remains sub-threshold'}{' '}
                    (p = {formatScientific(activeVariant?.p_value ?? 1)}).
                  </>
                )}
              </p>
              <div className="pt-2 text-[11px] text-neutral-500 border-t border-neutral-100 dark:border-neutral-800">
                * Simulated benchmark data. Variant identifiers matching <code>rs0000...</code> represent
                synthetic simulation markers, not biological human dbSNP entries. Not for clinical or diagnostic use.
              </div>
            </div>
          </div>

          {/* Drawer Footer */}
          <div className="p-4 border-t border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-900 flex items-center justify-between">
            <span className="text-xs font-mono text-neutral-500">
              Locus: Chr {activeVariant?.chromosome}:{activeVariant?.position}
            </span>
            <button
              type="button"
              onClick={onClose}
              className="px-4 py-2 text-xs font-mono font-medium rounded-lg bg-neutral-900 text-white dark:bg-neutral-100 dark:text-neutral-900 hover:bg-neutral-800 dark:hover:bg-neutral-200 transition-colors"
            >
              Done (Close)
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
