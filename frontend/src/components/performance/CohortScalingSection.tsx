/**
 * src/components/performance/CohortScalingSection.tsx
 *
 * Dedicated analysis view for Experiment A: Cohort Scaling.
 * Evaluates performance as cohort size increases from N=4,096 to N=16,384
 * at a fixed variant load of M=122,070 variants.
 */

import React, { useState, useMemo } from 'react';
import { Users } from 'lucide-react';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { useTheme } from '@/lib/theme';
import { getChartPalette } from '@/lib/charts/theme';
import type { CohortScalingSummary } from '@/lib/data/types';

export interface CohortScalingSectionProps {
  data?: CohortScalingSummary[];
  className?: string;
}

export const CohortScalingSection: React.FC<CohortScalingSectionProps> = ({
  data = [],
  className = '',
}) => {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);
  const [metricView, setMetricView] = useState<'kernel_ms' | 'wall_s'>('kernel_ms');

  const plotData = useMemo(() => {
    if (!data || data.length === 0) return [];

    const isDark = theme === 'dark';
    const xCohort = data.map((d) => d.samples_n);

    if (metricView === 'kernel_ms') {
      return [
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Linear Kernel (ms)',
          x: xCohort,
          y: data.map((d) => d.linear_kernel_ms),
          line: { color: isDark ? '#ffffff' : '#0a0a0a', width: 2 },
          marker: { color: isDark ? '#ffffff' : '#0a0a0a', size: 8 },
        },
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Logistic Kernel (ms)',
          x: xCohort,
          y: data.map((d) => d.logistic_kernel_ms),
          line: { color: isDark ? '#737373' : '#525252', width: 2, dash: 'dash' },
          marker: { color: isDark ? '#737373' : '#525252', size: 8 },
        },
      ];
    } else {
      return [
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Linear Wall Time (s)',
          x: xCohort,
          y: data.map((d) => d.linear_wall_s),
          line: { color: isDark ? '#ffffff' : '#0a0a0a', width: 2 },
          marker: { color: isDark ? '#ffffff' : '#0a0a0a', size: 8 },
        },
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Logistic Wall Time (s)',
          x: xCohort,
          y: data.map((d) => d.logistic_wall_s),
          line: { color: isDark ? '#737373' : '#525252', width: 2, dash: 'dash' },
          marker: { color: isDark ? '#737373' : '#525252', size: 8 },
        },
      ];
    }
  }, [data, metricView, theme]);

  return (
    <div
      className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}
    >
      <div className="p-4 md:p-5 border-b border-neutral-200 dark:border-neutral-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Users className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
            <h3 className="font-mono text-base font-bold text-neutral-950 dark:text-neutral-50 tracking-tight">
              Experiment A: Cohort Scaling (N = 4,096 to 16,384)
            </h3>
          </div>
          <p className="mt-1 text-xs text-neutral-600 dark:text-neutral-400">
            Fixed variant workload (M = 122,070). Evaluates computational complexity across increasing cohort sizes (GPU chunk size: 512 SNPs).
          </p>
        </div>

        <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5 text-xs font-mono">
          <button
            onClick={() => setMetricView('kernel_ms')}
            className={`px-2.5 py-1 rounded-md transition-colors ${
              metricView === 'kernel_ms'
                ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                : 'text-neutral-600 dark:text-neutral-400'
            }`}
          >
            CUDA Kernel (ms)
          </button>
          <button
            onClick={() => setMetricView('wall_s')}
            className={`px-2.5 py-1 rounded-md transition-colors ${
              metricView === 'wall_s'
                ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                : 'text-neutral-600 dark:text-neutral-400'
            }`}
          >
            Wall-Clock (s)
          </button>
        </div>
      </div>

      <div className="p-4 md:p-5">
        <div className="h-72 w-full">
          <LazyPlotlyChart
            data={plotData}
            layout={{
              xaxis: {
                title: { text: 'Cohort Size (Sample Count N)' },
                gridcolor: palette.grid,
                color: palette.muted,
                tickvals: [4096, 8192, 16384],
                ticktext: ['4,096', '8,192', '16,384'],
              },
              yaxis: {
                title: { text: metricView === 'kernel_ms' ? 'Kernel Time (ms)' : 'Wall-Clock Time (s)' },
                gridcolor: palette.grid,
                color: palette.muted,
              },
              margin: { t: 20, r: 20, b: 50, l: 60 },
              legend: {
                orientation: 'h',
                y: -0.22,
                x: 0,
                font: { size: 11, color: palette.muted },
              },
            }}
          />
        </div>

        {/* Experiment A Results Table */}
        <div className="mt-6 overflow-x-auto">
          <table className="w-full text-left font-mono text-xs border border-neutral-200 dark:border-neutral-800">
            <thead className="bg-neutral-100 dark:bg-neutral-800/60 text-neutral-700 dark:text-neutral-300">
              <tr>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800">Cohort Size (N)</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">Fixed Variants (M)</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">Linear Kernel (ms)</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">Linear Wall (s)</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">Logistic Kernel (ms)</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">Logistic Wall (s)</th>
                <th className="p-2.5 border-b border-neutral-200 dark:border-neutral-800 text-right">Scaling Factor</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-200 dark:divide-neutral-800 text-neutral-800 dark:text-neutral-200">
              {data.map((row) => {
                const base = data[0].linear_kernel_ms;
                const ratio = base > 0 ? (row.linear_kernel_ms / base).toFixed(2) : '1.00';
                return (
                  <tr key={row.samples_n} className="hover:bg-neutral-50 dark:hover:bg-neutral-800/30">
                    <td className="p-2.5 font-bold">{row.samples_n.toLocaleString()}</td>
                    <td className="p-2.5 text-right">{row.variants_m.toLocaleString()}</td>
                    <td className="p-2.5 text-right font-semibold">{row.linear_kernel_ms.toFixed(1)}</td>
                    <td className="p-2.5 text-right">{row.linear_wall_s.toFixed(2)}</td>
                    <td className="p-2.5 text-right">{row.logistic_kernel_ms.toFixed(1)}</td>
                    <td className="p-2.5 text-right">{row.logistic_wall_s.toFixed(2)}</td>
                    <td className="p-2.5 text-right text-neutral-500 font-semibold">{ratio}× (from 4k)</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Observation Note */}
        <div className="mt-4 p-3 bg-neutral-50 dark:bg-neutral-950/40 border border-neutral-200 dark:border-neutral-800 rounded-lg text-xs font-mono text-neutral-600 dark:text-neutral-400">
          <p>
            <strong>Observed Scaling Verification:</strong> Based on authoritative benchmark measurements (<code>scaling_summary_all_tiers.json</code>), when cohort size doubles from 4,096 to 8,192 (2.0×), linear kernel time increases from 196.4 ms to 293.5 ms (1.49×). When doubling from 8,192 to 16,384 (2.0×), runtime increases to 488.6 ms (1.66×, 2.49× overall relative to 4k), demonstrating approximately linear observed scaling across the tested cohort range with a fixed GPU chunk size of 512 SNPs.
          </p>
        </div>
      </div>
    </div>
  );
};
