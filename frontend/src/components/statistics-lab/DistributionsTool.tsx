/**
 * src/components/statistics-lab/DistributionsTool.tsx
 *
 * Tool 4: Statistical Distributions & P-Values Explorer.
 * Interactive PDF curve with shaded tail area for Standard Normal N(0,1),
 * Chi-Square χ² (df=1 for GWAS score tests), and Student's t distributions.
 */

import React, { useState, useMemo } from 'react';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { useTheme } from '@/lib/theme';
import { getChartPalette } from '@/lib/charts/theme';
import { Card } from '@/components/ui/Card';
import { Badge } from '@/components/ui/Badge';
import {
  standardNormalPdf,
  standardNormalCdf,
  standardNormalPValue,
  standardNormalQuantile,
  chiSquarePdf,
  chiSquareCdf,
  chiSquarePValue,
  studentTPdf,
  studentTCdf,
  studentTPValue,
} from '@/lib/statistics/distributions';

export interface DistributionsToolProps {
  className?: string;
}

type DistributionType = 'normal' | 'chisquare' | 'student_t';
type TailType = 'two-sided' | 'upper' | 'lower';

export const DistributionsTool: React.FC<DistributionsToolProps> = ({ className = '' }) => {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);

  const [distType, setDistType] = useState<DistributionType>('normal');
  const [statisticValue, setStatisticValue] = useState<number>(1.96);
  const [degreesOfFreedom, setDegreesOfFreedom] = useState<number>(10);
  const [tailType, setTailType] = useState<TailType>('two-sided');
  const [alpha, setAlpha] = useState<number>(0.05);

  // Compute live probabilities and p-value
  const { pValue, cdfValue, criticalValue, isSignificant } = useMemo(() => {
    let p = 0;
    let cdf = 0;
    let crit = 0;

    switch (distType) {
      case 'normal':
        p = standardNormalPValue(statisticValue, tailType);
        cdf = standardNormalCdf(statisticValue);
        crit =
          tailType === 'two-sided'
            ? standardNormalQuantile(1 - alpha / 2)
            : tailType === 'upper'
            ? standardNormalQuantile(1 - alpha)
            : standardNormalQuantile(alpha);
        break;
      case 'chisquare':
        p = chiSquarePValue(statisticValue, 1);
        cdf = chiSquareCdf(statisticValue, 1);
        // For chi-square df=1, critical value is z^2
        crit = Math.pow(standardNormalQuantile(1 - alpha / 2), 2);
        break;
      case 'student_t':
        p = studentTPValue(statisticValue, degreesOfFreedom, tailType);
        cdf = studentTCdf(statisticValue, degreesOfFreedom);
        // Approximation for t critical value
        crit = standardNormalQuantile(1 - alpha / 2);
        break;
    }

    return {
      pValue: p,
      cdfValue: cdf,
      criticalValue: crit,
      isSignificant: p <= alpha,
    };
  }, [distType, statisticValue, degreesOfFreedom, tailType, alpha]);

  // Generate curve and shaded tail data
  const plotData = useMemo(() => {
    const isDark = theme === 'dark';
    const numPoints = 250;

    let xMin = -4;
    let xMax = 4;
    let pdfFn: (x: number) => number;

    if (distType === 'normal') {
      xMin = -4.5;
      xMax = 4.5;
      pdfFn = standardNormalPdf;
    } else if (distType === 'chisquare') {
      xMin = 0.01;
      xMax = Math.max(12, statisticValue * 1.5);
      pdfFn = (x) => chiSquarePdf(x, 1);
    } else {
      xMin = -4.5;
      xMax = 4.5;
      pdfFn = (x) => studentTPdf(x, degreesOfFreedom);
    }

    const step = (xMax - xMin) / numPoints;
    const xCurve: number[] = [];
    const yCurve: number[] = [];

    for (let i = 0; i <= numPoints; i++) {
      const x = xMin + i * step;
      xCurve.push(x);
      yCurve.push(pdfFn(x));
    }

    // Base PDF line
    const baseLineTrace = {
      type: 'scatter',
      mode: 'lines',
      name: 'Probability Density (PDF)',
      x: xCurve,
      y: yCurve,
      line: {
        color: isDark ? '#ffffff' : '#0a0a0a',
        width: 2,
      },
      hoverinfo: 'none',
    };

    // Shaded tail area
    const xShade: number[] = [];
    const yShade: number[] = [];

    const isTailPoint = (x: number) => {
      if (distType === 'chisquare') {
        return x >= statisticValue;
      }
      if (tailType === 'two-sided') {
        return Math.abs(x) >= Math.abs(statisticValue);
      } else if (tailType === 'upper') {
        return x >= statisticValue;
      } else {
        return x <= statisticValue;
      }
    };

    // For smooth shading, find points matching the tail predicate
    for (let i = 0; i < xCurve.length; i++) {
      const x = xCurve[i];
      if (isTailPoint(x)) {
        xShade.push(x);
        yShade.push(yCurve[i]);
      }
    }

    const shadeTrace = {
      type: 'scatter',
      mode: 'none',
      name: `Tail Area (p = ${pValue < 0.001 ? pValue.toExponential(3) : pValue.toFixed(4)})`,
      x: xShade,
      y: yShade,
      fill: 'tozeroy',
      fillcolor: isDark ? 'rgba(255, 255, 255, 0.25)' : 'rgba(0, 0, 0, 0.25)',
      hoverinfo: 'none',
    };

    // Vertical line at current test statistic
    const statLineTrace = {
      type: 'scatter',
      mode: 'lines',
      name: `Test Statistic (${statisticValue})`,
      x: [statisticValue, statisticValue],
      y: [0, pdfFn(statisticValue) * 1.2 || 0.4],
      line: {
        color: isDark ? '#a3a3a3' : '#525252',
        dash: 'dash',
        width: 1.5,
      },
    };

    return [baseLineTrace, shadeTrace, statLineTrace];
  }, [distType, statisticValue, degreesOfFreedom, tailType, pValue, theme]);

  return (
    <div className={`space-y-6 ${className}`}>
      {/* Configuration Card */}
      <Card className="p-4 md:p-5 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-neutral-200 dark:border-neutral-800 pb-3">
          <div>
            <h4 className="font-mono text-sm font-bold text-neutral-950 dark:text-neutral-50">
              Distribution Selection & Decision Bounds
            </h4>
            <p className="text-xs text-neutral-500 font-mono mt-0.5">
              Explore critical regions and compute continuous tail probabilities.
            </p>
          </div>

          <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5 text-xs font-mono">
            <button
              onClick={() => {
                setDistType('normal');
                setStatisticValue(1.96);
              }}
              className={`px-3 py-1 rounded-md transition-colors ${
                distType === 'normal'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Normal N(0,1)
            </button>
            <button
              onClick={() => {
                setDistType('chisquare');
                setStatisticValue(3.84);
              }}
              className={`px-3 py-1 rounded-md transition-colors ${
                distType === 'chisquare'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Chi-Square χ² (df=1)
            </button>
            <button
              onClick={() => {
                setDistType('student_t');
                setStatisticValue(2.0);
              }}
              className={`px-3 py-1 rounded-md transition-colors ${
                distType === 'student_t'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Student's t
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 font-mono text-xs">
          {/* Statistic input slider */}
          <div className="space-y-1.5">
            <div className="flex justify-between text-neutral-500">
              <span>Test Statistic Value:</span>
              <span className="font-bold text-neutral-900 dark:text-neutral-100">
                {statisticValue.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={distType === 'chisquare' ? '0.1' : '-4.0'}
              max={distType === 'chisquare' ? '15.0' : '4.0'}
              step="0.05"
              value={statisticValue}
              onChange={(e) => setStatisticValue(parseFloat(e.target.value))}
              className="w-full accent-neutral-900 dark:accent-neutral-100 cursor-pointer"
            />
          </div>

          {/* Tail direction (only for normal and t) */}
          {distType !== 'chisquare' ? (
            <div className="space-y-1.5">
              <span className="text-neutral-500">Hypothesis Tail:</span>
              <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5">
                <button
                  onClick={() => setTailType('two-sided')}
                  className={`flex-1 py-1 rounded-md transition-colors ${
                    tailType === 'two-sided'
                      ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                      : 'text-neutral-600 dark:text-neutral-400'
                  }`}
                >
                  Two-Sided
                </button>
                <button
                  onClick={() => setTailType('upper')}
                  className={`flex-1 py-1 rounded-md transition-colors ${
                    tailType === 'upper'
                      ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                      : 'text-neutral-600 dark:text-neutral-400'
                  }`}
                >
                  Upper (Right)
                </button>
                <button
                  onClick={() => setTailType('lower')}
                  className={`flex-1 py-1 rounded-md transition-colors ${
                    tailType === 'lower'
                      ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                      : 'text-neutral-600 dark:text-neutral-400'
                  }`}
                >
                  Lower (Left)
                </button>
              </div>
            </div>
          ) : (
            <div className="space-y-1.5">
              <span className="text-neutral-500">Hypothesis Tail:</span>
              <div className="p-1.5 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 text-neutral-600 dark:text-neutral-400 text-center">
                One-Sided Upper (Standard for χ²)
              </div>
            </div>
          )}

          {/* Degrees of freedom if student_t or alpha selector */}
          {distType === 'student_t' ? (
            <div className="space-y-1.5">
              <div className="flex justify-between text-neutral-500">
                <span>Degrees of Freedom (ν):</span>
                <span className="font-bold text-neutral-900 dark:text-neutral-100">{degreesOfFreedom}</span>
              </div>
              <input
                type="range"
                min="1"
                max="100"
                step="1"
                value={degreesOfFreedom}
                onChange={(e) => setDegreesOfFreedom(parseInt(e.target.value, 10))}
                className="w-full accent-neutral-900 dark:accent-neutral-100 cursor-pointer"
              />
            </div>
          ) : (
            <div className="space-y-1.5">
              <span className="text-neutral-500">Significance Level (α):</span>
              <div className="flex items-center gap-1">
                {[0.05, 0.01, 0.001].map((lvl) => (
                  <button
                    key={lvl}
                    onClick={() => setAlpha(lvl)}
                    className={`flex-1 py-1 rounded border transition-colors ${
                      alpha === lvl
                        ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900 font-bold'
                        : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/40 text-neutral-600 dark:text-neutral-400'
                    }`}
                  >
                    {lvl}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </Card>

      {/* Probability Results Ribbon */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
          <div className="text-[10px] font-mono uppercase text-neutral-500">Test Statistic</div>
          <div className="mt-1 font-mono text-2xl font-black text-neutral-950 dark:text-neutral-50">
            {statisticValue.toFixed(3)}
          </div>
          <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
            {distType === 'normal' ? 'z-score' : distType === 'chisquare' ? 'χ² value' : 't-statistic'}
          </div>
        </div>

        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
          <div className="text-[10px] font-mono uppercase text-neutral-500">Tail P-Value</div>
          <div className="mt-1 font-mono text-2xl font-black text-neutral-950 dark:text-neutral-50 truncate" title={`${pValue}`}>
            {pValue < 0.0001 ? pValue.toExponential(3) : pValue.toFixed(4)}
          </div>
          <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
            -log₁₀(p): {pValue > 0 ? (-Math.log10(pValue)).toFixed(2) : '>300'}
          </div>
        </div>

        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
          <div className="text-[10px] font-mono uppercase text-neutral-500">Cumulative CDF(x)</div>
          <div className="mt-1 font-mono text-2xl font-black text-neutral-950 dark:text-neutral-50">
            {cdfValue.toFixed(4)}
          </div>
          <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
            {(cdfValue * 100).toFixed(2)} percentile
          </div>
        </div>

        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
          <div className="text-[10px] font-mono uppercase text-neutral-500">Decision at α = {alpha}</div>
          <div className="mt-1">
            <Badge
              variant={isSignificant ? 'outline' : 'subtle'}
              className="font-mono text-xs font-bold"
            >
              {isSignificant ? 'Reject H₀ (Significant)' : 'Fail to Reject H₀'}
            </Badge>
          </div>
          <div className="text-[11px] font-mono text-neutral-500 mt-1">
            Critical |val|: {criticalValue.toFixed(2)}
          </div>
        </div>
      </div>

      {/* Plotly PDF Curve with Shaded Area */}
      <div className="p-4 md:p-5 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
        <div className="h-72 w-full">
          <LazyPlotlyChart
            data={plotData}
            layout={{
              xaxis: {
                title: { text: 'Domain Value (x)' },
                gridcolor: palette.grid,
                color: palette.muted,
              },
              yaxis: {
                title: { text: 'Probability Density f(x)' },
                gridcolor: palette.grid,
                color: palette.muted,
              },
              margin: { t: 20, r: 20, b: 50, l: 60 },
              showlegend: true,
              legend: {
                orientation: 'h',
                y: -0.22,
                x: 0,
                font: { size: 11, color: palette.muted },
              },
            }}
          />
        </div>

        <div className="mt-3 text-[11px] font-mono text-neutral-500">
          Note: In GWAS association testing, Wald tests z = β / SE converge to N(0, 1) under H₀, while score and likelihood ratio statistics follow χ²(1). The shaded region represents the tail probability p = P(X ≥ |x|).
        </div>
      </div>
    </div>
  );
};
