/**
 * src/components/architecture/PipelineWalkthrough.tsx
 *
 * Step-by-step interactive walkthrough of the Phase 1 GWAS pipeline.
 * 8 stages with prev/next navigation and links to corresponding app pages.
 */
import React, { useState } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import { Link } from '@/lib/router/Router';
import { cn } from '@/lib/utils';

interface PipelineStage {
  index: number;
  name: string;
  code: string;
  description: string;
  details: string[];
  appLink?: { to: string; label: string };
  hardware: string;
}

const STAGES: PipelineStage[] = [
  {
    index: 0,
    name: 'Dataset Generation',
    code: 'GEN',
    description:
      'Synthetic genomic datasets are generated with planted causal variants, continuous and binary phenotypes, and demographic covariates.',
    details: [
      'N=2,048 samples; M=1,221–122,070 SNPs depending on tier',
      'Float32 genotype dosages in variant-major binary layout',
      '5 planted causal SNPs with configurable heritability h²',
      'Deterministic seeded generation for reproducibility',
    ],
    appLink: { to: '/dataset-statistics', label: 'View Dataset Statistics' },
    hardware: 'Host CPU (Python + NumPy)',
  },
  {
    index: 1,
    name: 'Preprocessing & QC',
    code: 'QC',
    description:
      'Quality control filters are applied to remove low-quality variants and samples before GPU staging.',
    details: [
      'Call-rate filter: variants with > 5% missing values excluded',
      'MAF filter: variants with MAF < 1% removed',
      'Monomorphic variant removal (zero variance)',
      'Mean-dosage imputation for sporadic missing values',
      'Binary staging interchange format written for GPU consumption',
    ],
    hardware: 'Host CPU (Python + NumPy)',
  },
  {
    index: 2,
    name: 'AES-128-GCM Encryption',
    code: 'ENC',
    description:
      'Genomic datasets are authenticated and encrypted at rest using AES-128-GCM before storage or transfer.',
    details: [
      'AES-128-GCM: simultaneous confidentiality and authentication',
      'Chunk-based streaming: 512-SNP chunks, independent nonces',
      'Per-chunk 12-byte nonce (96-bit, CSPRNG) + 16-byte GMAC tag',
      'AAD context binding: dataset_id + file_role per container',
      '.gwasenc container format with 91-byte header',
    ],
    appLink: { to: '/encryption-lab', label: 'Open Encryption Lab' },
    hardware: 'Host CPU (Python cryptography / OpenSSL)',
  },
  {
    index: 3,
    name: 'Auth, Decrypt & Staging',
    code: 'DEC',
    description:
      'Encrypted containers are authenticated and decrypted on the host before GPU memory staging.',
    details: [
      'GMAC tag verification before any plaintext release',
      'Anti-truncation: total chunk count checked vs. header',
      'Anti-reordering: sequential chunk index verification',
      'Binary staging directory written to ephemeral storage (chmod 0600)',
    ],
    hardware: 'Host CPU (Python cryptography / OpenSSL)',
  },
  {
    index: 4,
    name: 'Chunk-Based GPU Processing',
    code: 'GPU',
    description:
      'Variants are processed in GPU-memory-aware streaming chunks. Each chunk dispatches linear or logistic GWAS kernels.',
    details: [
      'Chunk size: 512 SNPs per chunk via synchronous HtoD streaming (cudaDeviceSynchronize)',
      'Linear GWAS: FWL theorem — covariate projection via cuSOLVER QR, then OLS per-SNP in registers',
      'Logistic GWAS: IRLS Newton-Raphson — Cholesky solve, backtracking step-halving, Fisher information SE',
      'Float32 genotype input → float64 (double) accumulation kernels',
      'Warp-level __shfl_down_reduce on sm_89 Ada Lovelace',
      '16 GB GDDR6 VRAM — 100% headroom maintained across all tiers',
    ],
    appLink: { to: '/performance', label: 'View Performance Analytics' },
    hardware: 'NVIDIA RTX 2000 Ada (sm_89, CUDA 13.3)',
  },
  {
    index: 5,
    name: 'Result Collection',
    code: 'OUT',
    description:
      'Per-SNP regression statistics are transferred from GPU to host and serialized to CSV for downstream analysis.',
    details: [
      'D2H transfer: β, SE, t/z-statistic, p-value, status codes per SNP',
      'results_linear.csv and results_logistic.csv',
      'metrics.json: GPU timing telemetry and throughput statistics',
      'SHA-256 manifest generated for cryptographic artifact integrity',
    ],
    appLink: { to: '/genomic-explorer', label: 'Open Genomic Explorer' },
    hardware: 'Host CPU (Python CSV / JSON serialization)',
  },
  {
    index: 6,
    name: 'CPU Numerical Validation',
    code: 'VAL',
    description:
      'GPU results are independently verified against double-precision statsmodels CPU reference implementations.',
    details: [
      'Statsmodels OLS (linear) and Logit GLM (logistic) reference',
      '25 sampled variants across linear and logistic models (50 total)',
      'Linear: max |Δβ| < 4.3×10⁻¹², max |Δp| < 1×10⁻¹¹',
      'Logistic: max |Δβ| < 1.8×10⁻⁹, max |ΔSE| < 4.6×10⁻⁶',
      'Validation gate: downstream benchmarks gated on PASS',
    ],
    appLink: { to: '/validation', label: 'View Validation Results' },
    hardware: 'Host CPU (Python statsmodels / SciPy)',
  },
  {
    index: 7,
    name: 'Visualization & Output',
    code: 'VIZ',
    description:
      'Association results and performance metrics are rendered interactively in Genetic Lab for research analysis.',
    details: [
      'Manhattan plot: genome-wide p-value landscape per chromosome',
      'Q-Q plot: observed vs. expected −log₁₀(p) with genomic inflation λ_GC',
      'Performance scaling curves: wall-clock vs. GPU kernel throughput',
      'GPU telemetry: VRAM utilization, H2D/D2H timing breakdown',
      'Genetic Lab interactive frontend (this application)',
    ],
    appLink: { to: '/genomic-explorer', label: 'Open Genomic Explorer' },
    hardware: 'Browser (React + Plotly.js)',
  },
];

export function PipelineWalkthrough(): React.JSX.Element {
  const [activeStep, setActiveStep] = useState(0);
  const stage = STAGES[activeStep];

  return (
    <div className="space-y-4">
      {/* Step indicators */}
      <div className="flex gap-1.5 flex-wrap">
        {STAGES.map((s, i) => (
          <button
            key={s.code}
            onClick={() => setActiveStep(i)}
            title={s.name}
            className={cn(
              'px-2 py-1 text-[10px] font-mono uppercase tracking-wider border transition-colors focus:outline-none',
              i === activeStep
                ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-neutral-100 dark:text-neutral-900'
                : 'border-neutral-200 dark:border-neutral-800 text-neutral-500 hover:border-neutral-400 dark:hover:border-neutral-600'
            )}
          >
            {i + 1}. <span className="hidden sm:inline">{s.name}</span><span className="sm:hidden">{s.code}</span>
          </button>
        ))}
      </div>

      {/* Active step detail */}
      <div className="border border-neutral-200 dark:border-neutral-800 p-4 space-y-4">
        <div className="flex items-start justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <span className="text-[10px] font-mono text-neutral-500">
                Step {stage.index + 1} of {STAGES.length}
              </span>
              <span className="text-[10px] font-mono uppercase tracking-wider border border-neutral-300 dark:border-neutral-700 px-1.5 py-0.5 text-neutral-600 dark:text-neutral-400">
                {stage.code}
              </span>
            </div>
            <h4 className="text-sm font-light text-neutral-900 dark:text-neutral-100">
              {stage.name}
            </h4>
          </div>
          <div className="flex gap-1 shrink-0">
            <button
              onClick={() => setActiveStep(Math.max(0, activeStep - 1))}
              disabled={activeStep === 0}
              className="p-1.5 border border-neutral-200 dark:border-neutral-800 text-neutral-600 dark:text-neutral-400 disabled:opacity-30 hover:border-neutral-400 transition-colors focus:outline-none"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>
            <button
              onClick={() => setActiveStep(Math.min(STAGES.length - 1, activeStep + 1))}
              disabled={activeStep === STAGES.length - 1}
              className="p-1.5 border border-neutral-200 dark:border-neutral-800 text-neutral-600 dark:text-neutral-400 disabled:opacity-30 hover:border-neutral-400 transition-colors focus:outline-none"
            >
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </div>

        <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans leading-relaxed">
          {stage.description}
        </p>

        <ul className="space-y-1">
          {stage.details.map((d) => (
            <li key={d} className="flex items-start gap-2 text-xs font-sans text-neutral-700 dark:text-neutral-300">
              <span className="text-neutral-400 mt-0.5 shrink-0">—</span>
              <span>{d}</span>
            </li>
          ))}
        </ul>

        <div className="flex items-center justify-between pt-2 border-t border-neutral-100 dark:border-neutral-900">
          <div className="text-[10px] font-mono text-neutral-500">
            Hardware: <span className="text-neutral-700 dark:text-neutral-300">{stage.hardware}</span>
          </div>
          {stage.appLink && (
            <Link
              to={stage.appLink.to}
              className="text-[11px] font-mono text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100 transition-colors underline underline-offset-2"
            >
              {stage.appLink.label} →
            </Link>
          )}
        </div>
      </div>

      {/* Pipeline flow diagram */}
      <div className="overflow-x-auto">
        <div className="flex items-center gap-1 min-w-max pb-2">
          {STAGES.map((s, i) => (
            <React.Fragment key={s.code}>
              <button
                onClick={() => setActiveStep(i)}
                className={cn(
                  'px-2 py-1.5 border text-[10px] font-mono uppercase tracking-wider transition-colors whitespace-nowrap',
                  i === activeStep
                    ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-neutral-100 dark:text-neutral-900'
                    : 'border-neutral-200 dark:border-neutral-700 text-neutral-500'
                )}
              >
                {s.code}
              </button>
              {i < STAGES.length - 1 && (
                <span className="text-neutral-300 dark:text-neutral-700 font-mono text-xs">→</span>
              )}
            </React.Fragment>
          ))}
        </div>
      </div>
    </div>
  );
}
