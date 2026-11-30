/**
 * src/components/performance/TimingBreakdownSection.tsx
 *
 * Detailed execution stage breakdown across benchmark tiers.
 * Uses grouped stage comparison rather than stacked bars to maintain scientific integrity,
 * explicitly disclosing orchestration overhead and non-additive stage measurements.
 */

import React, { useState, useMemo } from 'react';
import { Clock, ShieldAlert } from 'lucide-react';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { useTheme } from '@/lib/theme';
import { getChartPalette } from '@/lib/charts/theme';
import type { BenchmarkRun } from '@/lib/data/types';

export interface TimingBreakdownSectionProps {
  runs: BenchmarkRun[];
  className?: string;
}

export const TimingBreakdownSection: React.FC<TimingBreakdownSectionProps> = ({
  runs,
  className = '',
}) => {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);
  const [selectedModel, setSelectedModel] = useState<'linear' | 'logistic'>('linear');
  const [scaleMode, setScaleMode] = useState<'linear' | 'log'>('log');

  // Filter measured runs for selected model
  const measuredRuns = useMemo(() => {
    return runs.filter((r) => !r.is_warmup && r.benchmark_accepted && r.model === selectedModel);
  }, [runs, selectedModel]);

  // Group by tier
  const tierAverages = useMemo(() => {
    const tierMap = new Map<string, {
      tier: string;
      rawMb: number;
      h2d: number[];
      precomp: number[];
      kernel: number[];
      d2h: number[];
      wall: number[];
    }>();

    const tierOrder = ['10MB', '100MB', '250MB', '1GB'];
    const mbMap: Record<string, number> = { '10MB': 10, '100MB': 100, '250MB': 250, '1GB': 1000 };

    for (const t of tierOrder) {
      tierMap.set(t, {
        tier: t,
        rawMb: mbMap[t],
        h2d: [],
        precomp: [],
        kernel: [],
        d2h: [],
        wall: [],
      });
    }

    for (const r of measuredRuns) {
      const entry = tierMap.get(r.dataset_tier.toUpperCase());
      if (entry) {
        entry.h2d.push(r.h2d_ms);
        entry.precomp.push(r.gpu_precomputation_ms || 0);
        entry.kernel.push(r.gpu_regression_ms);
        entry.d2h.push(r.d2h_ms);
        entry.wall.push(r.total_wall_ms);
      }
    }

    const avg = (arr: number[]) => (arr.length > 0 ? arr.reduce((a, b) => a + b, 0) / arr.length : 0);

    return Array.from(tierMap.values()).map((e) => ({
      tier: e.tier,
      rawMb: e.rawMb,
      avgH2d: avg(e.h2d),
      avgPrecomp: avg(e.precomp),
      avgKernel: avg(e.kernel),
      avgD2h: avg(e.d2h),
      avgWall: avg(e.wall),
      orchestrationOverhead: Math.max(0, avg(e.wall) - (avg(e.h2d) + avg(e.precomp) + avg(e.kernel) + avg(e.d2h))),
    }));
  }, [measuredRuns]);

  // Prepare Plotly grouped bar traces
  const plotData = useMemo(() => {
    const tiers = tierAverages.map((t) => t.tier);
    const isDark = theme === 'dark';

    return [
      {
        type: 'bar',
        name: 'H2D Transfer (PCIe)',
        x: tiers,
        y: tierAverages.map((t) => t.avgH2d),
        marker: { color: isDark ? '#a3a3a3' : '#737373' },
      },
      {
        type: 'bar',
        name: 'GPU Precomputation',
        x: tiers,
        y: tierAverages.map((t) => t.avgPrecomp),
        marker: { color: isDark ? '#737373' : '#525252' },
      },
      {
        type: 'bar',
        name: 'GPU Regression Kernel',
        x: tiers,
        y: tierAverages.map((t) => t.avgKernel),
        marker: { color: isDark ? '#ffffff' : '#0a0a0a' },
      },
      {
        type: 'bar',
        name: 'D2H Results Transfer',
        x: tiers,
        y: tierAverages.map((t) => t.avgD2h),
        marker: { color: isDark ? '#525252' : '#a3a3a3' },
      },
      {
        type: 'bar',
        name: 'Total Wall-Clock Time',
        x: tiers,
        y: tierAverages.map((t) => t.avgWall),
        marker: {
          color: isDark ? 'rgba(255, 255, 255, 0.25)' : 'rgba(0, 0, 0, 0.15)',
          line: { color: isDark ? '#ffffff' : '#000000', width: 1.5 },
        },
      },
    ];
  }, [tierAverages, theme]);

  return (
    <div
      className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}
    >
      <div className="p-4 md:p-5 border-b border-neutral-200 dark:border-neutral-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Clock className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
            <h3 className="font-mono text-base font-bold text-neutral-950 dark:text-neutral-50 tracking-tight">
              Execution Stage Timing Breakdown
            </h3>
          </div>
          <p className="mt-1 text-xs text-neutral-600 dark:text-neutral-400">
            Stage-wise timing across Host-to-Device transfer, Covariate Precomputation, CUDA Regression Kernel, and Device-to-Host transfer.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Model Toggle */}
          <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5 text-xs font-mono">
            <button
              onClick={() => setSelectedModel('linear')}
              className={`px-2.5 py-1 rounded-md transition-colors ${
                selectedModel === 'linear'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100'
              }`}
            >
              Linear GWAS
            </button>
            <button
              onClick={() => setSelectedModel('logistic')}
              className={`px-2.5 py-1 rounded-md transition-colors ${
                selectedModel === 'logistic'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100'
              }`}
            >
              Logistic GWAS
            </button>
          </div>

          {/* Scale Toggle */}
          <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5 text-xs font-mono">
            <button
              onClick={() => setScaleMode('linear')}
              className={`px-2 py-1 rounded-md transition-colors ${
                scaleMode === 'linear'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Linear Scale
            </button>
            <button
              onClick={() => setScaleMode('log')}
              className={`px-2 py-1 rounded-md transition-colors ${
                scaleMode === 'log'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Log Scale
            </button>
          </div>
        </div>
      </div>

      {/* Methodological Notice */}
      <div className="px-4 py-2.5 bg-neutral-50 dark:bg-neutral-950/50 border-b border-neutral-200 dark:border-neutral-800 flex items-start gap-2.5 text-xs text-neutral-600 dark:text-neutral-400 font-mono">
        <ShieldAlert className="w-4 h-4 text-neutral-500 shrink-0 mt-0.5" />
        <p>
          <strong className="text-neutral-900 dark:text-neutral-200">Non-Additive Grouped Presentation:</strong> Stacked bars are deliberately avoided because total wall-clock time includes Python runtime orchestration, memory allocation, and thread synchronization overheads that do not represent purely additive serial GPU kernel intervals.
        </p>
      </div>

      {/* Plotly Grouped Bar Chart */}
      <div className="p-4 md:p-5">
        <div className="h-80 w-full">
          <LazyPlotlyChart
            data={plotData}
            layout={{
              barmode: 'group',
              xaxis: {
                title: { text: 'Dataset Workload Tier' },
                gridcolor: palette.grid,
                color: palette.muted,
              },
              yaxis: {
                title: { text: `Time (${scaleMode === 'log' ? 'ms, Log Scale' : 'ms'})` },
                type: scaleMode === 'log' ? 'log' : 'linear',
                gridcolor: palette.grid,
                color: palette.muted,
              },
              margin: { t: 20, r: 20, b: 65, l: 60 },
              legend: {
                orientation: 'h',
                y: -0.28,
                x: 0,
                font: { size: 11, color: palette.muted },
              },
            }}
          />
        </div>

        {/* Detailed Breakdown Table */}
        <div className="mt-12 overflow-x-auto">
          <table className="w-full text-left font-mono text-xs border border-neutral-200 dark:border-neutral-800">
            <thead className="bg-neutral-100 dark:bg-neutral-800/60 text-neutral-700 dark:text-neutral-300">
              <tr>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800">Tier</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">H2D (ms)</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">Precomp (ms)</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">Kernel (ms)</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">D2H (ms)</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right font-semibold">Total Wall (ms)</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">Kernel / Wall %</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-200 dark:divide-neutral-800 text-neutral-800 dark:text-neutral-200">
              {tierAverages.map((t) => {
                const kernelPct = t.avgWall > 0 ? ((t.avgKernel / t.avgWall) * 100).toFixed(1) : '0.0';
                return (
                  <tr key={t.tier} className="hover:bg-neutral-50 dark:hover:bg-neutral-800/30">
                    <td className="p-2.5 font-bold">{t.tier}</td>
                    <td className="p-2.5 text-right">{t.avgH2d.toFixed(2)}</td>
                    <td className="p-2.5 text-right">{t.avgPrecomp.toFixed(2)}</td>
                    <td className="p-2.5 text-right font-semibold">{t.avgKernel.toFixed(2)}</td>
                    <td className="p-2.5 text-right">{t.avgD2h.toFixed(3)}</td>
                    <td className="p-2.5 text-right font-bold">{t.avgWall.toFixed(1)}</td>
                    <td className="p-2.5 text-right text-neutral-500">{kernelPct}%</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
