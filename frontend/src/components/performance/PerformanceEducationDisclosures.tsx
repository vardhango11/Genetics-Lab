/**
 * src/components/performance/PerformanceEducationDisclosures.tsx
 *
 * Educational methodology disclosures and GPU parallelism concepts for GWAS.
 * Details thread hierarchy, timing distinctions, streaming architecture, and warmup protocols.
 */

import React, { useState } from 'react';
import { BookOpen, ChevronDown, ChevronRight, Cpu, Clock, Layers, Flame } from 'lucide-react';

export interface PerformanceEducationDisclosuresProps {
  className?: string;
}

export const PerformanceEducationDisclosures: React.FC<PerformanceEducationDisclosuresProps> = ({
  className = '',
}) => {
  const [openSection, setOpenSection] = useState<string | null>('cuda_parallelism');

  const toggleSection = (id: string) => {
    setOpenSection(openSection === id ? null : id);
  };

  const sections = [
    {
      id: 'cuda_parallelism',
      title: 'CUDA Parallelism & Memory Hierarchy in GWAS',
      icon: Cpu,
      content: (
        <div className="space-y-2 text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed">
          <p>
            Modern GPUs execute massive parallel workloads through Streaming Multiprocessors (SMs). In genetic association testing, each variant is evaluated independently across thousands of individuals. Our custom CUDA kernel maps each thread block to a chunk of variants, exploiting high-bandwidth shared memory for covariate matrices and coalesced global memory access for genotype vectors.
          </p>
          <p>
            On the NVIDIA RTX 2000 Ada Generation (Ada Lovelace architecture, compute capability <code>sm_89</code>), 22 SMs and 2,816 CUDA cores operate concurrently at up to 2,535 MHz. Coalesced 32-byte memory transactions ensure that uncompressed additive genotype encodings (0, 1, 2) are streamed at near-peak memory bandwidth (224 GB/s theoretical).
          </p>
        </div>
      ),
    },
    {
      id: 'timing_distinction',
      title: 'CUDA Event Timing vs Total Wall-Clock Duration',
      icon: Clock,
      content: (
        <div className="space-y-2 text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed">
          <p>
            Experimental benchmarking rigorously distinguishes between <strong>CUDA kernel execution time</strong> and <strong>total wall-clock execution time</strong>:
          </p>
          <ul className="list-disc pl-5 space-y-1">
            <li>
              <strong>CUDA Kernel Time (<code>gpu_regression_ms</code>):</strong> Measured using hardware <code>cudaEventRecord</code> and <code>cudaEventElapsedTime</code> directly on the GPU command queue. This captures purely the mathematical computation time of the regression solver.
            </li>
            <li>
              <strong>Total Wall-Clock Time (<code>total_wall_ms</code>):</strong> Measured via host high-resolution timers (<code>std::chrono::high_resolution_clock</code>). In addition to the regression kernel, this includes Host-to-Device (H2D) PCIe data transfers, QR covariate precomputation, Device-to-Host (D2H) summary statistics transfer, and Python runtime orchestration.
            </li>
          </ul>
          <p>
            Because host-side orchestration and asynchronous driver submission introduce fixed overheads (~300–400 ms), the kernel-to-wall time ratio is small on small workloads (e.g. 1.63 ms kernel vs 435 ms wall for 10MB) but approaches high computational efficiency on large workloads (6.03 s kernel vs 170.97 s wall for 50GB streaming).
          </p>
        </div>
      ),
    },
    {
      id: 'streaming_chunking',
      title: 'Constant VRAM Streaming Chunk Architecture',
      icon: Layers,
      content: (
        <div className="space-y-2 text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed">
          <p>
            A common limitation of GPU bioinformatics pipelines is out-of-memory (OOM) failures when analyzing biobank-scale cohorts. Genetic Lab prevents VRAM exhaustion by implementing a chunk-based ring buffer:
          </p>
          <ul className="list-disc pl-5 space-y-1">
            <li>Genotype matrices are segmented into discrete streaming chunks (512 SNPs/chunk in kernel execution).</li>
            <li>Chunks are transferred via synchronous PCIe host-to-device streaming (<code>cudaDeviceSynchronize</code>), bounding active working memory.</li>
            <li>Covariate projections (Q matrix from QR decomposition) are computed once and retained in GPU memory.</li>
          </ul>
          <p>
            As a result, active GPU working buffer memory remains strictly bounded (~4.19 MiB for N=2,048). Process-specific VRAM peaks between ~841.5 and 855 MiB, while total device-wide VRAM (including system window manager) measures ~1,028 to 1,386 MiB.
          </p>
        </div>
      ),
    },
    {
      id: 'warmup_protocol',
      title: 'Warmup Iteration Exclusion & Statistical Standards',
      icon: Flame,
      content: (
        <div className="space-y-2 text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed">
          <p>
            In repeated benchmark trials (Runs 1 to 4 in each tier), the initial iteration (Run 1) is classified as a <strong>Warmup Run</strong> and excluded from all reported sample averages, standard deviations, and scaling figures:
          </p>
          <ul className="list-disc pl-5 space-y-1">
            <li>
              <strong>Driver & CUDA Context Initialization:</strong> The first iteration incurs one-time driver initialization, memory allocation, and GPU context creation.
            </li>
            <li>
              <strong>Driver JIT Compilation:</strong> CUDA driver modules and PTX kernels are compiled and cached during the initial call.
            </li>
            <li>
              <strong>Thermal & Power State Ramp:</strong> GPU clocks transition from idle power states (210 MHz) to active execution clocks (&gt;2,500 MHz).
            </li>
          </ul>
          <p>
            Evaluating 3 post-warmup measured repetitions (Runs 2, 3, 4) provides statistically stable estimates with standard deviations typically below 2% of the mean.
          </p>
        </div>
      ),
    },
  ];

  return (
    <div
      className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}
    >
      <div className="p-4 md:p-5 border-b border-neutral-200 dark:border-neutral-800 flex items-center gap-2">
        <BookOpen className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
        <div>
          <h3 className="font-mono text-base font-bold text-neutral-950 dark:text-neutral-50 tracking-tight">
            Methodological Notes & GPU Parallelism Disclosures
          </h3>
          <p className="mt-0.5 text-xs text-neutral-600 dark:text-neutral-400">
            Technical principles governing CUDA kernel architecture, timing protocols, and memory scalability.
          </p>
        </div>
      </div>

      <div className="divide-y divide-neutral-200 dark:divide-neutral-800">
        {sections.map((section) => {
          const isOpen = openSection === section.id;
          const Icon = section.icon;

          return (
            <div key={section.id} className="transition-colors">
              <button
                onClick={() => toggleSection(section.id)}
                className="w-full p-4 flex items-center justify-between text-left hover:bg-neutral-50 dark:hover:bg-neutral-800/40 transition-colors"
              >
                <div className="flex items-center gap-2.5">
                  <Icon className="w-4 h-4 text-neutral-700 dark:text-neutral-300" />
                  <span className="font-mono text-xs font-bold text-neutral-900 dark:text-neutral-100">
                    {section.title}
                  </span>
                </div>
                {isOpen ? (
                  <ChevronDown className="w-4 h-4 text-neutral-400" />
                ) : (
                  <ChevronRight className="w-4 h-4 text-neutral-400" />
                )}
              </button>

              {isOpen && <div className="p-4 pt-0 bg-neutral-50/50 dark:bg-neutral-950/20">{section.content}</div>}
            </div>
          );
        })}
      </div>
    </div>
  );
};
