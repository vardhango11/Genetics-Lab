/**
 * src/components/statistics-lab/GenomicCalculatorTool.tsx
 *
 * Tool 5: Genomic Research & GPU Streaming Memory Calculator.
 * Calculates genotype matrix footprint across 8-bit, 2-bit, and 32-bit float formats,
 * and models the 512-SNP GPU chunk streaming architecture with preset workloads.
 */

import React, { useState, useMemo } from 'react';
import { Database, HardDrive, Cpu, CheckCircle2 } from 'lucide-react';
import { Card } from '@/components/ui/Card';
import {
  computeGenotypeSizing,
  formatMemoryBytes,
  WORKLOAD_PRESETS,
  GPU_STREAMING_CHUNK_SNPS,
} from '@/lib/calculations/genomicSizing';

export interface GenomicCalculatorToolProps {
  className?: string;
}

export const GenomicCalculatorTool: React.FC<GenomicCalculatorToolProps> = ({ className = '' }) => {
  const [samplesN, setSamplesN] = useState<number>(2048);
  const [variantsM, setVariantsM] = useState<number>(122070);
  const [activePreset, setActivePreset] = useState<string>('1gb');

  // Compute sizing breakdown
  const sizing = useMemo(() => {
    return computeGenotypeSizing(samplesN, variantsM, GPU_STREAMING_CHUNK_SNPS);
  }, [samplesN, variantsM]);

  const handleSelectPreset = (presetId: string) => {
    const preset = WORKLOAD_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    setActivePreset(preset.id);
    setSamplesN(preset.samplesN);
    setVariantsM(preset.variantsM);
  };

  // RTX 2000 Ada has 16,380 MiB VRAM
  const totalGpuVramBytes = 16380 * 1024 * 1024;
  const chunkVramPct = (sizing.doubleBufferBytes / totalGpuVramBytes) * 100;

  return (
    <div className={`space-y-6 ${className}`}>
      {/* Preset Selector Card */}
      <Card className="p-4 md:p-5 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-neutral-200 dark:border-neutral-800 pb-3">
          <div>
            <h4 className="font-mono text-sm font-bold text-neutral-950 dark:text-neutral-50">
              Genomic Workload Architecture Presets
            </h4>
            <p className="text-xs text-neutral-500 font-mono mt-0.5">
              Select an authoritative laboratory benchmark tier or enter custom dimensions.
            </p>
          </div>

          <span className="text-[11px] font-mono text-neutral-500">
            GPU Chunk Size: <strong>512 SNPs</strong>
          </span>
        </div>

        {/* Preset Buttons Grid */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
          {WORKLOAD_PRESETS.map((preset) => (
            <button
              key={preset.id}
              onClick={() => handleSelectPreset(preset.id)}
              className={`p-2.5 rounded-lg border text-left font-mono text-xs transition-colors ${
                activePreset === preset.id && samplesN === preset.samplesN && variantsM === preset.variantsM
                  ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900'
                  : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/30 text-neutral-800 dark:text-neutral-200 hover:bg-neutral-100 dark:hover:bg-neutral-800'
              }`}
            >
              <div className="font-bold">{preset.name}</div>
              <div className="text-[10px] opacity-75 mt-0.5">
                N={preset.samplesN.toLocaleString()} • M={(preset.variantsM / 1000).toFixed(0)}k
              </div>
            </button>
          ))}
        </div>

        {/* Dimension Sliders */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2 font-mono text-xs">
          <div className="space-y-1.5">
            <div className="flex justify-between text-neutral-500">
              <span>Sample Cohort Size (N):</span>
              <span className="font-bold text-neutral-900 dark:text-neutral-100">
                {samplesN.toLocaleString()} samples
              </span>
            </div>
            <input
              type="range"
              min="500"
              max="32768"
              step="512"
              value={samplesN}
              onChange={(e) => {
                setSamplesN(parseInt(e.target.value, 10));
                setActivePreset('custom');
              }}
              className="w-full accent-neutral-900 dark:accent-neutral-100 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-neutral-400">
              <span>500 (Pilot)</span>
              <span>16,384 (Sustained)</span>
              <span>32,768 (Biobank scale)</span>
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="flex justify-between text-neutral-500">
              <span>Variant Count (M):</span>
              <span className="font-bold text-neutral-900 dark:text-neutral-100">
                {variantsM.toLocaleString()} SNPs
              </span>
            </div>
            <input
              type="range"
              min="1000"
              max="1000000"
              step="5000"
              value={variantsM}
              onChange={(e) => {
                setVariantsM(parseInt(e.target.value, 10));
                setActivePreset('custom');
              }}
              className="w-full accent-neutral-900 dark:accent-neutral-100 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-neutral-400">
              <span>1,221 (10MB)</span>
              <span>122,070 (1GB)</span>
              <span>1,000,000 (Mega-chip)</span>
            </div>
          </div>
        </div>
      </Card>

      {/* Storage & Memory Format Comparison Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        {/* 2-bit Packed Format */}
        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 space-y-2">
          <div className="flex items-center justify-between text-neutral-500 font-mono text-xs uppercase">
            <span>PLINK BED (2-Bit Packed)</span>
            <HardDrive className="w-4 h-4 text-neutral-400" />
          </div>
          <div className="font-mono text-2xl font-black text-neutral-950 dark:text-neutral-50">
            {formatMemoryBytes(sizing.packed2BitBytes)}
          </div>
          <div className="text-[11px] font-mono text-neutral-500">
            4 genotypes per byte • ⌈N/4⌉ × M bytes
          </div>
        </div>

        {/* 8-bit Byte Format */}
        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 space-y-2">
          <div className="flex items-center justify-between text-neutral-500 font-mono text-xs uppercase">
            <span>Raw Byte Array (8-Bit)</span>
            <Database className="w-4 h-4 text-neutral-400" />
          </div>
          <div className="font-mono text-2xl font-black text-neutral-950 dark:text-neutral-50">
            {formatMemoryBytes(sizing.raw8BitBytes)}
          </div>
          <div className="text-[11px] font-mono text-neutral-500">
            1 byte per genotype • N × M bytes
          </div>
        </div>

        {/* 32-bit Float Format */}
        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 space-y-2">
          <div className="flex items-center justify-between text-neutral-500 font-mono text-xs uppercase">
            <span>CUDA Compute (Float32)</span>
            <Cpu className="w-4 h-4 text-neutral-400" />
          </div>
          <div className="font-mono text-2xl font-black text-neutral-950 dark:text-neutral-50">
            {formatMemoryBytes(sizing.float32Bytes)}
          </div>
          <div className="text-[11px] font-mono text-neutral-500">
            Standardized tensor • N × M × 4 bytes
          </div>
        </div>
      </div>

      {/* Streaming Chunk Architecture Breakdown */}
      <div className="p-5 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 space-y-5">
        <div className="flex items-center justify-between border-b border-neutral-200 dark:border-neutral-800 pb-3">
          <div className="flex items-center gap-2">
            <Cpu className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
            <h4 className="font-mono text-sm font-bold text-neutral-950 dark:text-neutral-50">
              GPU Streaming Chunk Architecture (Chunk Size = 512 SNPs)
            </h4>
          </div>
          <span className="text-[11px] font-mono text-neutral-500">
            Laboratory Architecture Parameter
          </span>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs font-mono">
          <div className="p-3 border border-neutral-200 dark:border-neutral-800 rounded bg-neutral-50 dark:bg-neutral-800/30">
            <div className="text-[10px] text-neutral-500 uppercase">Streaming Chunks</div>
            <div className="font-bold text-lg text-neutral-900 dark:text-neutral-100 mt-1">
              {sizing.totalChunks.toLocaleString()}
            </div>
            <div className="text-[10px] text-neutral-400 mt-0.5">⌈M / 512⌉ kernel passes</div>
          </div>

          <div className="p-3 border border-neutral-200 dark:border-neutral-800 rounded bg-neutral-50 dark:bg-neutral-800/30">
            <div className="text-[10px] text-neutral-500 uppercase">Single Chunk Buffer</div>
            <div className="font-bold text-lg text-neutral-900 dark:text-neutral-100 mt-1">
              {formatMemoryBytes(sizing.chunkFloat32Bytes)}
            </div>
            <div className="text-[10px] text-neutral-400 mt-0.5">N × 512 × 4 bytes</div>
          </div>

          <div className="p-3 border border-neutral-200 dark:border-neutral-800 rounded bg-neutral-50 dark:bg-neutral-800/30">
            <div className="text-[10px] text-neutral-500 uppercase">Streaming Buffer (VRAM)</div>
            <div className="font-bold text-lg text-neutral-900 dark:text-neutral-100 mt-1">
              {formatMemoryBytes(sizing.chunkFloat32Bytes)}
            </div>
            <div className="text-[10px] text-neutral-400 mt-0.5">512-SNP synchronous chunk</div>
          </div>

          <div className="p-3 border border-neutral-200 dark:border-neutral-800 rounded bg-neutral-50 dark:bg-neutral-800/30">
            <div className="text-[10px] text-neutral-500 uppercase">Workload-to-Buffer Ratio</div>
            <div className="font-bold text-lg text-neutral-900 dark:text-neutral-100 mt-1">
              {sizing.workloadToChunkRatio.toFixed(1)}×
            </div>
            <div className="text-[10px] text-neutral-400 mt-0.5">VRAM working set ratio</div>
          </div>
        </div>

        {/* VRAM Capacity Bar */}
        <div className="p-4 border border-neutral-200 dark:border-neutral-800 rounded-lg bg-neutral-50/50 dark:bg-neutral-950/40 space-y-2">
          <div className="flex items-center justify-between text-xs font-mono">
            <span className="font-bold text-neutral-900 dark:text-neutral-100 flex items-center gap-1.5">
              <CheckCircle2 className="w-4 h-4 text-emerald-600 dark:text-emerald-400" />
              NVIDIA RTX 2000 Ada VRAM Headroom (16,380 MiB Dedicated)
            </span>
            <span className="text-neutral-500">
              Chunk footprint: {chunkVramPct.toFixed(3)}% of VRAM
            </span>
          </div>

          <div className="h-2.5 w-full bg-neutral-200 dark:border-neutral-700 bg-neutral-200 dark:bg-neutral-800 rounded-full overflow-hidden flex">
            <div
              className="bg-neutral-900 dark:bg-neutral-100 h-full"
              style={{ width: `${Math.max(1, Math.min(100, chunkVramPct))}%` }}
            />
          </div>

          <div className="text-[11px] font-mono text-neutral-500 flex justify-between">
            <span>Active Buffer: {formatMemoryBytes(sizing.chunkFloat32Bytes)}</span>
            <span className="text-emerald-600 dark:text-emerald-400 font-semibold">
              +{(16380 - sizing.chunkFloat32Bytes / (1024 * 1024)).toFixed(0)} MiB Remaining Capacity
            </span>
          </div>
        </div>

        {/* Technical Architectural Disclosure */}
        <div className="p-3.5 bg-neutral-50 dark:bg-neutral-900/40 border border-neutral-200 dark:border-neutral-800 rounded-lg text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed">
          <strong>Laboratory Streaming Architecture:</strong> Rather than allocating the entire float32 genotype tensor ({formatMemoryBytes(sizing.float32Bytes)}) on the GPU at once, the pipeline streams variants in chunks of <strong>512 SNPs</strong> via synchronous host-to-device transfers (<code>cudaDeviceSynchronize()</code>). This bounded design guarantees that active GPU working buffer memory remains strictly limited to ~{formatMemoryBytes(sizing.chunkFloat32Bytes)}, allowing multi-gigabyte cohorts (such as the 50 GB benchmark workload) to execute safely on workstation accelerators without risking memory allocation faults.
        </div>
      </div>
    </div>
  );
};
