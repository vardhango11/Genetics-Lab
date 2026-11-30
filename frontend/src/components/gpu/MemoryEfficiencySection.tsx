/**
 * src/components/gpu/MemoryEfficiencySection.tsx
 *
 * Technical analysis of GPU VRAM efficiency, peak memory consumption, and chunk-based streaming.
 * Explicitly distinguishes device-wide memory (1,028-1,386 MiB via nvidia-smi, including desktop Xorg baseline)
 * from process-specific allocation (841.5-855 MiB), and documents unavailable log tiers.
 */

import React, { useMemo, useState } from 'react';
import { HardDrive, Cpu } from 'lucide-react';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { useTheme } from '@/lib/theme';
import { getChartPalette } from '@/lib/charts/theme';

export interface MemoryEfficiencySectionProps {
  className?: string;
}

// Empirical VRAM measurements with explicit scope separation
const VRAM_MEASUREMENTS = [
  { tier: '10MB', variants: 1221, deviceWideMib: 1243.0, processSpecificMib: 841.5, scope: 'device_wide' },
  { tier: '100MB', variants: 12207, deviceWideMib: 1242.0, processSpecificMib: 843.0, scope: 'device_wide' },
  { tier: '250MB', variants: 30518, deviceWideMib: 1222.0, processSpecificMib: 847.2, scope: 'device_wide' },
  { tier: '1GB', variants: 122070, deviceWideMib: 1218.0, processSpecificMib: 852.1, scope: 'device_wide' },
  { tier: '4GB', variants: 488281, deviceWideMib: 1038.0, processSpecificMib: null, scope: 'device_wide (new)' },
  { tier: '10GB', variants: 1220703, deviceWideMib: null, processSpecificMib: 854.8, scope: 'unavailable in log' },
  { tier: '16GB', variants: 1953125, deviceWideMib: 1073.0, processSpecificMib: null, scope: 'device_wide (new)' },
  { tier: '32GB', variants: 3906250, deviceWideMib: 1116.0, processSpecificMib: null, scope: 'device_wide (new)' },
  { tier: '50GB', variants: 6103516, deviceWideMib: null, processSpecificMib: 855.0, scope: 'unavailable in log' },
];

export const MemoryEfficiencySection: React.FC<MemoryEfficiencySectionProps> = ({
  className = '',
}) => {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);
  const [activeScope, setActiveScope] = useState<'device_wide' | 'process_specific'>('device_wide');

  const plotData = useMemo(() => {
    const isDark = theme === 'dark';

    const measuredTiers = activeScope === 'device_wide'
      ? VRAM_MEASUREMENTS.filter(d => d.deviceWideMib !== null)
      : VRAM_MEASUREMENTS.filter(d => d.processSpecificMib !== null);

    const yVals = activeScope === 'device_wide'
      ? measuredTiers.map(d => d.deviceWideMib as number)
      : measuredTiers.map(d => d.processSpecificMib as number);

    return [
      {
        type: 'scatter',
        mode: 'lines+markers',
        name: activeScope === 'device_wide' ? 'Device-Wide VRAM (nvidia-smi)' : 'Process-Specific Allocation',
        x: measuredTiers.map((d) => d.tier),
        y: yVals,
        line: { color: isDark ? '#ffffff' : '#0a0a0a', width: 2.5 },
        marker: { color: isDark ? '#ffffff' : '#0a0a0a', size: 8 },
        hovertemplate: '%{x}: %{y:.1f} MiB<extra></extra>',
      },
      {
        type: 'scatter',
        mode: 'lines',
        name: 'Total Device VRAM (16,380 MiB)',
        x: measuredTiers.map((d) => d.tier),
        y: measuredTiers.map(() => 16380),
        line: { color: isDark ? '#525252' : '#a3a3a3', width: 1.5, dash: 'dash' },
        hoverinfo: 'name',
      },
    ];
  }, [theme, activeScope]);

  return (
    <div
      className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}
    >
      <div className="p-4 md:p-5 border-b border-neutral-200 dark:border-neutral-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <HardDrive className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
            <h3 className="font-mono text-base font-bold text-neutral-950 dark:text-neutral-50 tracking-tight">
              GPU VRAM Allocation & Memory Footprint Scaling
            </h3>
          </div>
          <p className="mt-1 text-xs text-neutral-600 dark:text-neutral-400">
            Out-of-core variant chunk streaming maintaining constant working buffers across 10MB to 50GB uncompressed workloads.
          </p>
        </div>

        <div className="flex items-center gap-2 text-xs font-mono">
          <span className="text-neutral-500">Metric Scope:</span>
          <div className="flex rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5">
            <button
              onClick={() => setActiveScope('device_wide')}
              className={`px-2.5 py-1 rounded text-[11px] font-semibold transition-colors ${
                activeScope === 'device_wide'
                  ? 'bg-white dark:bg-neutral-950 text-neutral-900 dark:text-neutral-100 shadow-xs'
                  : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-100'
              }`}
            >
              Device-Wide (nvidia-smi)
            </button>
            <button
              onClick={() => setActiveScope('process_specific')}
              className={`px-2.5 py-1 rounded text-[11px] font-semibold transition-colors ${
                activeScope === 'process_specific'
                  ? 'bg-white dark:bg-neutral-950 text-neutral-900 dark:text-neutral-100 shadow-xs'
                  : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-100'
              }`}
            >
              Process-Specific
            </button>
          </div>
        </div>
      </div>

      <div className="p-4 md:p-5 space-y-6">
        {/* Metric Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div className="p-4 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/30">
            <div className="text-[10px] font-mono uppercase text-neutral-500">Active Chunk Buffer</div>
            <div className="mt-1 font-mono text-2xl font-bold text-neutral-900 dark:text-neutral-100">
              4.19 <span className="text-sm font-normal text-neutral-500">MiB</span>
            </div>
            <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
              512 SNPs × 2,048 samples × 4B float32
            </div>
          </div>

          <div className="p-4 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/30">
            <div className="text-[10px] font-mono uppercase text-neutral-500">Observed Device VRAM</div>
            <div className="mt-1 font-mono text-2xl font-bold text-neutral-900 dark:text-neutral-100">
              1,028–1,386 <span className="text-sm font-normal text-neutral-500">MiB</span>
            </div>
            <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
              Includes ~1,059 MiB Xorg/desktop baseline
            </div>
          </div>

          <div className="p-4 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/30">
            <div className="text-[10px] font-mono uppercase text-neutral-500">VRAM Headroom</div>
            <div className="mt-1 font-mono text-2xl font-bold text-emerald-600 dark:text-emerald-400">
              &gt; 92% <span className="text-sm font-normal text-neutral-500">free</span>
            </div>
            <div className="text-[11px] font-mono text-neutral-500 mt-0.5">
              15+ GiB unused capacity on RTX 2000 Ada
            </div>
          </div>
        </div>

        {/* Plotly Chart */}
        <div className="border border-neutral-200 dark:border-neutral-800 rounded-lg p-3 bg-white dark:bg-neutral-950">
          <LazyPlotlyChart
            data={plotData}
            layout={{
              title: {
                text: activeScope === 'device_wide'
                  ? 'Device-Wide VRAM Allocation across Workloads (10MB to 32GB)'
                  : 'Historical Process-Specific Memory Allocation',
                font: { size: 13, color: palette.primary },
              },
              xaxis: {
                title: { text: 'Workload Payload Tier', font: { size: 11, color: palette.primary } },
                tickfont: { size: 10, color: palette.muted },
                gridcolor: palette.grid,
              },
              yaxis: {
                title: { text: 'Memory Allocation (MiB)', font: { size: 11, color: palette.primary } },
                tickfont: { size: 10, color: palette.muted },
                gridcolor: palette.grid,
                range: [0, 18000],
              },
              showlegend: true,
              legend: { orientation: 'h', y: -0.2, font: { size: 10, color: palette.muted } },
              height: 280,
              margin: { l: 50, r: 20, t: 35, b: 50 },
            }}
          />
        </div>

        {/* Data Table */}
        <div className="border border-neutral-200 dark:border-neutral-800 rounded-lg overflow-x-auto">
          <table className="w-full text-left font-mono text-xs">
            <thead className="bg-neutral-100 dark:bg-neutral-800/60 border-b border-neutral-200 dark:border-neutral-800 text-neutral-600 dark:text-neutral-400">
              <tr>
                <th className="p-2.5">Tier</th>
                <th className="p-2.5 text-right">Variants (M)</th>
                <th className="p-2.5 text-right">Device-Wide VRAM</th>
                <th className="p-2.5 text-right">Process-Specific</th>
                <th className="p-2.5 text-right">Measurement Scope / Source</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-200 dark:divide-neutral-800">
              {VRAM_MEASUREMENTS.map((d) => (
                <tr key={d.tier} className="hover:bg-neutral-50 dark:hover:bg-neutral-800/30">
                  <td className="p-2.5 font-bold text-neutral-900 dark:text-neutral-100">{d.tier}</td>
                  <td className="p-2.5 text-right text-neutral-600 dark:text-neutral-400">
                    {d.variants.toLocaleString()}
                  </td>
                  <td className="p-2.5 text-right font-semibold text-neutral-900 dark:text-neutral-100">
                    {d.deviceWideMib !== null ? `${d.deviceWideMib.toFixed(1)} MiB` : 'unavailable in log'}
                  </td>
                  <td className="p-2.5 text-right text-neutral-600 dark:text-neutral-400">
                    {d.processSpecificMib !== null ? `${d.processSpecificMib.toFixed(1)} MiB` : 'not isolated'}
                  </td>
                  <td className="p-2.5 text-right text-[11px] text-neutral-500">
                    {d.scope}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Technical Explanation */}
        <div className="p-4 bg-neutral-50 dark:bg-neutral-950/40 border border-neutral-200 dark:border-neutral-800 rounded-lg text-xs font-mono text-neutral-600 dark:text-neutral-400 space-y-1.5 leading-relaxed">
          <div className="font-bold text-neutral-900 dark:text-neutral-100 uppercase tracking-wider flex items-center gap-2">
            <Cpu className="w-4 h-4 text-neutral-600 dark:text-neutral-400" />
            Device-Wide VRAM vs Process Allocation Clarification
          </div>
          <p>
            The evidence archive explicitly distinguishes <strong>device-wide memory</strong> from <strong>process-specific memory</strong>. Device-wide polling via <code>nvidia-smi</code> during repeated benchmarks and new 4GB/16GB/32GB experiments reports <strong>1,028–1,386 MiB</strong>, which includes the host display server (Xorg/GNOME baseline ~1,059 MiB). In contrast, earlier single-pass runs reported <strong>~841.5–855 MiB</strong> isolated to the GWAS process. Historical logs for 10GB and 50GB did not record per-repetition VRAM, and are marked <em>unavailable in log</em>. In all workloads, active GPU working memory is strictly bounded by the 512-SNP streaming chunk buffer (~4.19 MiB for N=2,048), transferred synchronously with <code>cudaDeviceSynchronize()</code>.
          </p>
        </div>
      </div>
    </div>
  );
};
