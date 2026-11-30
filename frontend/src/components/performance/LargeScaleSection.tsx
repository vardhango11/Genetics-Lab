/**
 * src/components/performance/LargeScaleSection.tsx
 *
 * Dedicated analysis view for Large-Scale Workloads (4GB, 10GB, 16GB, 32GB & 50GB).
 * Evaluates streaming execution up to 6,103,516 variants, detailing bounded working set buffers
 * and sustained 1M+ v/s linear kernel throughput.
 */

import React from 'react';
import { Database, Cpu, ShieldCheck } from 'lucide-react';
import type { LargeScaleTierSummary } from '@/lib/data/types';

export interface LargeScaleSectionProps {
  data?: LargeScaleTierSummary[];
  className?: string;
}

export const LargeScaleSection: React.FC<LargeScaleSectionProps> = ({
  data = [],
  className = '',
}) => {
  return (
    <div
      className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}
    >
      <div className="p-4 md:p-5 border-b border-neutral-200 dark:border-neutral-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Database className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
            <h3 className="font-mono text-base font-bold text-neutral-950 dark:text-neutral-50 tracking-tight">
              Large-Scale Workload Scaling (4GB to 50GB)
            </h3>
          </div>
          <p className="mt-1 text-xs text-neutral-600 dark:text-neutral-400">
            Out-of-core streaming execution processing up to 6.10 million variants on 16 GB GDDR6 workstation GPU hardware.
          </p>
        </div>

        <div className="flex items-center gap-2 text-xs font-mono text-neutral-500">
          <ShieldCheck className="w-4 h-4 text-neutral-700 dark:text-neutral-300" />
          <span>Chunk-Streamed Production Evaluation</span>
        </div>
      </div>

      <div className="p-4 md:p-5 space-y-6">
        {/* Tier Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {data.map((tier) => (
            <div
              key={tier.tier}
              className="p-5 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-800/20 space-y-4"
            >
              <div className="flex items-center justify-between">
                <span className="font-mono text-xl font-black text-neutral-950 dark:text-neutral-50">
                  {tier.tier} Payload
                </span>
                <span className="px-2 py-0.5 text-xs font-mono font-semibold rounded bg-neutral-200 dark:bg-neutral-800 text-neutral-800 dark:text-neutral-200">
                  {tier.variants_m.toLocaleString()} SNPs
                </span>
              </div>

              <div className="grid grid-cols-2 gap-2.5 text-xs font-mono">
                <div>
                  <div className="text-neutral-500 uppercase text-[10px]">Sample Cohort</div>
                  <div className="font-bold text-neutral-900 dark:text-neutral-100 text-sm">
                    {tier.samples_n.toLocaleString()}
                  </div>
                </div>
                <div>
                  <div className="text-neutral-500 uppercase text-[10px]">Observed VRAM</div>
                  <div className="font-bold text-neutral-900 dark:text-neutral-100 text-sm">
                    {tier.peak_vram_mib > 0 ? `${tier.peak_vram_mib.toFixed(1)} MiB` : 'Log summary'}
                  </div>
                </div>
                <div>
                  <div className="text-neutral-500 uppercase text-[10px]">Linear Kernel</div>
                  <div className="font-bold text-neutral-900 dark:text-neutral-100 text-sm">
                    {tier.linear_kernel_s < 1 ? `${(tier.linear_kernel_s * 1000).toFixed(1)} ms` : `${tier.linear_kernel_s.toFixed(2)} s`}
                  </div>
                </div>
                <div>
                  <div className="text-neutral-500 uppercase text-[10px]">Linear Wall</div>
                  <div className="font-bold text-neutral-900 dark:text-neutral-100 text-sm">
                    {tier.linear_wall_s.toFixed(1)} s
                  </div>
                </div>
                <div>
                  <div className="text-neutral-500 uppercase text-[10px]">Linear Throughput</div>
                  <div className="font-bold text-neutral-900 dark:text-neutral-100 text-sm">
                    {(tier.linear_throughput_vps / 1_000_000).toFixed(2)}M v/s
                  </div>
                </div>
                <div>
                  <div className="text-neutral-500 uppercase text-[10px]">Logistic Wall</div>
                  <div className="font-bold text-neutral-900 dark:text-neutral-100 text-sm">
                    {tier.logistic_wall_s.toFixed(1)} s
                  </div>
                </div>
              </div>

              <div className="pt-2 border-t border-neutral-200 dark:border-neutral-800 text-[11px] font-mono text-neutral-500">
                Chunk Streaming: {Math.ceil(tier.variants_m / 512).toLocaleString()} chunks of 512 SNPs sequentially evaluated via PCIe 4.0.
              </div>
            </div>
          ))}
        </div>

        {/* Streaming Architecture Deep Dive */}
        <div className="p-4 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950 rounded-lg space-y-2">
          <div className="flex items-center gap-2 font-mono text-xs font-bold text-neutral-900 dark:text-neutral-100 uppercase tracking-wider">
            <Cpu className="w-4 h-4 text-neutral-600 dark:text-neutral-400" />
            Out-of-Core Streaming Memory Architecture
          </div>
          <p className="text-xs text-neutral-600 dark:text-neutral-400 font-mono leading-relaxed">
            In standard genomic workflows, processing 50GB uncompressed genotype matrices would exhaust consumer GPU VRAM. Genetic Lab implements a streaming chunk manager that loads fixed chunks of <strong>512 SNPs</strong> (~4.19 MiB for N=2,048) synchronously via <code>cudaDeviceSynchronize()</code>. Consequently, active GPU working memory remains tightly bounded throughout the entire 50GB run, leaving &gt;92% of the device's 16,380 MiB VRAM free while sustaining peak linear kernel throughput of <strong>1,012,266 variants/sec</strong>.
          </p>
        </div>

        {/* Provenance Disclosure */}
        <div className="p-3 bg-neutral-50 dark:bg-neutral-950/40 border border-neutral-200 dark:border-neutral-800 rounded-lg text-xs font-mono text-neutral-500">
          <p>
            <strong>Provenance & Measurement Classification:</strong> 4GB, 16GB, and 32GB tiers represent newly executed experiments with 3 measured repetitions each, recording device-wide VRAM (~1,038–1,116 MiB). 10GB and 50GB tiers are extracted from historical execution logs (<code>experiments_large_sustained.log</code>), where per-repetition VRAM telemetry was not recorded in logs and is preserved separately from isolated process measurements.
          </p>
        </div>
      </div>
    </div>
  );
};
