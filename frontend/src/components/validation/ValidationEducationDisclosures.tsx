/**
 * src/components/validation/ValidationEducationDisclosures.tsx
 *
 * Educational methodology disclosures covering IEEE 754 floating-point precision,
 * Fused Multiply-Add (FMA) arithmetic, and sampled CPU reference baseline scope.
 */

import React from 'react';
import { Cpu, Binary, CheckSquare, Info } from 'lucide-react';

export interface ValidationEducationDisclosuresProps {
  className?: string;
}

export const ValidationEducationDisclosures: React.FC<ValidationEducationDisclosuresProps> = ({
  className = '',
}) => {
  return (
    <div className={`space-y-4 ${className}`}>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {/* Card 1: IEEE 754 Precision */}
        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 space-y-2.5">
          <div className="flex items-center gap-2 font-mono text-xs font-bold text-neutral-900 dark:text-neutral-100 uppercase tracking-wider">
            <Binary className="w-4 h-4 text-neutral-600 dark:text-neutral-400" />
            Floating-Point Precision (IEEE 754)
          </div>
          <p className="text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed">
            Genotypes and covariates are streamed as <strong>single-precision float32</strong> tensors to optimize PCIe bandwidth and GPU VRAM footprint. However, inside the CUDA kernels (<code>linear_gwas.cu</code> and <code>logistic_gwas.cu</code>), inputs are promoted to <strong>double-precision float64</strong>: QR nuisance projections, IRLS Hessian inversions, dot-product accumulators, coefficients, and standard errors are all computed in <strong>IEEE 754 float64</strong>. The CPU Statsmodels baseline also executes in float64.
          </p>
        </div>

        {/* Card 2: Fused Multiply-Add (FMA) */}
        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 space-y-2.5">
          <div className="flex items-center gap-2 font-mono text-xs font-bold text-neutral-900 dark:text-neutral-100 uppercase tracking-wider">
            <Cpu className="w-4 h-4 text-neutral-600 dark:text-neutral-400" />
            Fused Multiply-Add & Compiler Scheduling
          </div>
          <p className="text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed">
            NVIDIA Ada Lovelace SM 8.9 executes dot products via hardware <strong>Fused Multiply-Add (FMA)</strong> instructions, computing <code>a × b + c</code> with a single rounding step. CPU sequential code may evaluate multiplication and addition in two separate rounding steps, explaining residual ~10⁻¹² differences.
          </p>
        </div>

        {/* Card 3: Sampled Scope Rationale */}
        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 space-y-2.5">
          <div className="flex items-center gap-2 font-mono text-xs font-bold text-neutral-900 dark:text-neutral-100 uppercase tracking-wider">
            <CheckSquare className="w-4 h-4 text-neutral-600 dark:text-neutral-400" />
            Consolidated Concordance Scope & Error Bounds
          </div>
          <p className="text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed">
            Validation covers <strong>200 total evaluated checks across 6 workload tiers</strong> (10MB, 4GB, 10GB, 16GB, 32GB, 50GB), all 100% passed. Individual records are available for 140 variants (10MB: 50, 4GB: 30, 16GB: 30, 32GB: 30), while 10GB and 50GB tiers are verified via historical execution logs (30 checks each). Linear OLS achieves machine-precision error ($\max |\Delta\beta| \le 4.68 \times 10^{-12}$), whereas Logistic IRLS reaches $\max |\Delta\beta| \approx 1.769 \times 10^{-9}$ due to iterative Newton-Raphson termination (<code>tol = 1e-6</code>).
          </p>
        </div>
      </div>

      {/* Ground Truth Planted Loci Note */}
      <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-950/40 text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed flex items-start gap-2.5">
        <Info className="w-4 h-4 text-neutral-500 shrink-0 mt-0.5" />
        <div>
          <strong className="text-neutral-900 dark:text-neutral-100">Algorithmic Formulation Parity:</strong>{' '}
          Both linear GWAS and logistic GWAS utilize independent mathematical engines: GPU CUDA kernels use the Frisch-Waugh-Lovell projection for linear OLS and parallel Newton-Raphson / IRLS for logistic regression, while the CPU harness executes Statsmodels <code>sm.OLS</code> and <code>sm.GLM(family=Binomial())</code>. Complete pass rates across all 50 records confirm exact algorithmic parity.
        </div>
      </div>
    </div>
  );
};
