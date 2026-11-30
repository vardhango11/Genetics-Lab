/**
 * src/components/performance/RuntimeEstimator.tsx
 *
 * Interactive piecewise-linear interpolation tool for estimating execution runtime.
 * Strictly bounded by empirical laboratory measurements with extrapolation disabled.
 */

import React, { useState, useMemo } from 'react';
import { Calculator, AlertTriangle, CheckCircle, Info } from 'lucide-react';
import { interpolateBenchmarkRuntime } from '@/lib/calculations/interpolation';
import type {
  ScalingSeries,
  RegressionModel,
  TimingMetric,
} from '@/lib/calculations/interpolation';

export interface RuntimeEstimatorProps {
  className?: string;
}

export const RuntimeEstimator: React.FC<RuntimeEstimatorProps> = ({
  className = '',
}) => {
  const [series, setSeries] = useState<ScalingSeries>('four_tier');
  const [model, setModel] = useState<RegressionModel>('linear');
  const [metric, setMetric] = useState<TimingMetric>('kernel');
  const [inputValue, setInputValue] = useState<string>('50000');

  // Input defaults when changing series
  const handleSeriesChange = (newSeries: ScalingSeries) => {
    setSeries(newSeries);
    if (newSeries === 'nine_tier') {
      setInputValue('500000');
    } else if (newSeries === 'four_tier') {
      setInputValue('50000');
    } else if (newSeries === 'cohort_scaling') {
      setInputValue('10000');
    } else if (newSeries === 'variant_scaling') {
      setInputValue('600000');
    }
  };

  const parsedX = parseFloat(inputValue);
  const targetX = isNaN(parsedX) ? 0 : parsedX;

  const result = useMemo(() => {
    return interpolateBenchmarkRuntime(series, model, metric, targetX);
  }, [series, model, metric, targetX]);

  return (
    <div
      className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}
    >
      <div className="p-4 md:p-5 border-b border-neutral-200 dark:border-neutral-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Calculator className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
            <h3 className="font-mono text-base font-bold text-neutral-950 dark:text-neutral-50 tracking-tight">
              Empirical Runtime Estimator
            </h3>
          </div>
          <p className="mt-1 text-xs text-neutral-600 dark:text-neutral-400">
            Piecewise-linear interpolation strictly bounded by verified benchmark anchor points. Extrapolation outside measured ranges is disabled.
          </p>
        </div>

        <div className="flex items-center gap-2 text-xs font-mono text-neutral-500">
          <span className="inline-block w-2 h-2 rounded-full bg-emerald-500" />
          <span>Extrapolation Guard Active</span>
        </div>
      </div>

      <div className="p-4 md:p-5 space-y-6">
        {/* Controls Grid */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {/* Scaling Series */}
          <div className="space-y-1.5">
            <label className="block text-xs font-mono font-bold text-neutral-700 dark:text-neutral-300 uppercase tracking-wider">
              Benchmark Dimension
            </label>
            <select
              value={series}
              onChange={(e) => handleSeriesChange(e.target.value as ScalingSeries)}
              className="w-full px-3 py-2 bg-neutral-50 dark:bg-neutral-800 border border-neutral-200 dark:border-neutral-700 rounded-lg text-xs font-mono text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-1 focus:ring-neutral-400"
            >
              <option value="nine_tier">Fixed-Cohort Full Series (M: 1,221 to 6.10M, 9 Tiers)</option>
              <option value="four_tier">Four-Tier Repeated (M: 1,221 to 122,070)</option>
              <option value="cohort_scaling">Exp A: Cohort (N: 4,096 to 16,384)</option>
              <option value="variant_scaling">Exp B: Variants (M: 250k to 1M)</option>
            </select>
          </div>

          {/* Model */}
          <div className="space-y-1.5">
            <label className="block text-xs font-mono font-bold text-neutral-700 dark:text-neutral-300 uppercase tracking-wider">
              Regression Model
            </label>
            <select
              value={model}
              onChange={(e) => setModel(e.target.value as RegressionModel)}
              className="w-full px-3 py-2 bg-neutral-50 dark:bg-neutral-800 border border-neutral-200 dark:border-neutral-700 rounded-lg text-xs font-mono text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-1 focus:ring-neutral-400"
            >
              <option value="linear">Linear GWAS (OLS)</option>
              <option value="logistic">Logistic GWAS (IRLS)</option>
            </select>
          </div>

          {/* Timing Metric */}
          <div className="space-y-1.5">
            <label className="block text-xs font-mono font-bold text-neutral-700 dark:text-neutral-300 uppercase tracking-wider">
              Timing Metric
            </label>
            <select
              value={metric}
              onChange={(e) => setMetric(e.target.value as TimingMetric)}
              className="w-full px-3 py-2 bg-neutral-50 dark:bg-neutral-800 border border-neutral-200 dark:border-neutral-700 rounded-lg text-xs font-mono text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-1 focus:ring-neutral-400"
            >
              <option value="kernel">CUDA Kernel Time</option>
              <option value="wall">Total Wall-Clock Time</option>
            </select>
          </div>

          {/* Input Value */}
          <div className="space-y-1.5">
            <label className="block text-xs font-mono font-bold text-neutral-700 dark:text-neutral-300 uppercase tracking-wider">
              Target Value ({result.validRange.unit})
            </label>
            <input
              type="number"
              value={inputValue}
              onChange={(e) => setInputValue(e.target.value)}
              className="w-full px-3 py-2 bg-neutral-50 dark:bg-neutral-800 border border-neutral-200 dark:border-neutral-700 rounded-lg text-xs font-mono text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-1 focus:ring-neutral-400"
              placeholder={`e.g. ${result.validRange.min}`}
            />
          </div>
        </div>

        {/* Valid Range Hint */}
        <div className="text-[11px] font-mono text-neutral-500">
          Valid interpolation range: <strong>{result.validRange.min.toLocaleString()}</strong> to{' '}
          <strong>{result.validRange.max.toLocaleString()}</strong> {result.validRange.unit}.
        </div>

        {/* Estimation Result Banner */}
        {result.isValid && result.estimatedMs !== null ? (
          <div className="p-4 rounded-lg border border-neutral-300 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-800/40 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-mono font-bold uppercase tracking-wider text-neutral-600 dark:text-neutral-400">
                Interpolated Runtime Estimate
              </span>
              <span className="flex items-center gap-1.5 text-xs font-mono text-emerald-600 dark:text-emerald-400 font-semibold">
                <CheckCircle className="w-3.5 h-3.5" />
                Empirical Interpolation Valid
              </span>
            </div>

            <div className="flex flex-col sm:flex-row sm:items-baseline gap-2">
              <span className="font-mono text-3xl font-black text-neutral-950 dark:text-neutral-50">
                {result.estimatedMs >= 1000
                  ? `${(result.estimatedMs / 1000).toFixed(3)} s`
                  : `${result.estimatedMs.toFixed(2)} ms`}
              </span>
              <span className="text-xs font-mono text-neutral-500">
                ({result.estimatedMs.toFixed(2)} ms total)
              </span>
            </div>

            {/* Anchors context */}
            {result.lowerAnchor && result.upperAnchor && (
              <div className="text-xs font-mono text-neutral-600 dark:text-neutral-400 pt-2 border-t border-neutral-200 dark:border-neutral-700">
                Interpolated between measured anchor points:{' '}
                <strong>{result.lowerAnchor.x.toLocaleString()} {result.validRange.unit}</strong> (
                {metric === 'kernel' ? result.lowerAnchor.kernelMs : result.lowerAnchor.wallMs} ms) and{' '}
                <strong>{result.upperAnchor.x.toLocaleString()} {result.validRange.unit}</strong> (
                {metric === 'kernel' ? result.upperAnchor.kernelMs : result.upperAnchor.wallMs} ms).
              </div>
            )}
          </div>
        ) : (
          <div className="p-4 rounded-lg border border-red-300 dark:border-red-900/60 bg-red-50/70 dark:bg-red-950/20 text-red-800 dark:text-red-300 space-y-2">
            <div className="flex items-center gap-2 font-mono text-xs font-bold uppercase">
              <AlertTriangle className="w-4 h-4 text-red-600 dark:text-red-400" />
              Extrapolation Disallowed
            </div>
            <p className="text-xs font-mono leading-relaxed">
              {result.message}
            </p>
          </div>
        )}

        {/* Methodological Qualification */}
        <div className="p-3 bg-neutral-50 dark:bg-neutral-950/40 border border-neutral-200 dark:border-neutral-800 rounded-lg text-xs font-mono text-neutral-500 flex items-start gap-2">
          <Info className="w-4 h-4 text-neutral-400 shrink-0 mt-0.5" />
          <p>
            <strong>Mathematical Formulation:</strong> Estimates are calculated via piecewise-linear interpolation y = y₀ + ((x - x₀) / (x₁ - x₀)) · (y₁ - y₀) between adjacent empirical measurement points. Unbounded polynomial extrapolation is disabled to prevent non-physical performance predictions.
          </p>
        </div>
      </div>
    </div>
  );
};
