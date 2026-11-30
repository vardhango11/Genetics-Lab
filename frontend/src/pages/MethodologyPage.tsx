/**
 * src/pages/MethodologyPage.tsx
 *
 * Route: /methodology
 * Comprehensive Scientific & Algorithmic Methodology Reference.
 * Covers mathematical derivations, QR/FWL linear regression, Newton-Raphson/IRLS
 * logistic regression, GPU chunk streaming architecture with interactive chunk diagram,
 * multiple testing calibration, benchmark protocol, and security threat models.
 */
import React, { useState } from 'react';
import {
  PageContainer,
  PageHeader,
  ResponsiveGrid,
} from '@/components/layout/Primitives';
import { MetricCard } from '@/components/scientific/MetricCard';
import { LimitationNote } from '@/components/scientific/LimitationNote';
import { Badge } from '@/components/ui/Badge';
import { Link } from '@/lib/router/Router';
import { cn } from '@/lib/utils';
import {
  ChevronDown,
  ChevronRight,
  ChevronLeft,
  BookOpen,
  Cpu,
  Shield,
  Layers,
  Database,
  Calculator,
  ExternalLink,
} from 'lucide-react';

interface SectionProps {
  id: string;
  title: string;
  badge: string;
  icon: React.ReactNode;
  children: React.ReactNode;
  isOpenDefault?: boolean;
}

function MethodologySection({
  id,
  title,
  badge,
  icon,
  children,
  isOpenDefault = false,
}: SectionProps) {
  const [isOpen, setIsOpen] = useState(isOpenDefault);

  return (
    <div className="border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 shadow-sm overflow-hidden">
      <button
        onClick={() => setIsOpen(!isOpen)}
        className="w-full text-left p-4.5 flex items-center justify-between hover:bg-neutral-50 dark:hover:bg-neutral-800/50 transition-colors focus:outline-none"
      >
        <div className="flex items-center gap-3">
          <div className="p-1.5 border border-neutral-300 dark:border-neutral-700 bg-neutral-100 dark:bg-neutral-800 text-neutral-700 dark:text-neutral-300">
            {icon}
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-[10px] font-mono uppercase tracking-widest text-neutral-500">
                {id}
              </span>
              <Badge variant="subtle">{badge}</Badge>
            </div>
            <h3 className="text-sm font-semibold text-neutral-900 dark:text-neutral-100 font-sans mt-0.5">
              {title}
            </h3>
          </div>
        </div>
        <div className="text-neutral-400">
          {isOpen ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
        </div>
      </button>

      <div
        className={cn(
          'p-5 border-t border-neutral-200 dark:border-neutral-800 space-y-4 text-xs font-sans text-neutral-600 dark:text-neutral-400 leading-relaxed bg-neutral-50/20 dark:bg-neutral-950/20',
          !isOpen && 'hidden'
        )}
      >
        {children}
      </div>
    </div>
  );
}

/**
 * Interactive Chunk Streaming Simulator for GPU Execution Section
 */
function InteractiveChunkSimulator() {
  const [currentChunk, setCurrentChunk] = useState<number>(0);
  const totalChunks = 6;
  const chunkSNPs = 512;
  const sampleCount = 2048;
  const bufferSizeBytes = (chunkSNPs * sampleCount * 4) / (1024 * 1024); // 4 MiB per buffer

  return (
    <div className="border border-neutral-300 dark:border-neutral-700 p-4 bg-white dark:bg-neutral-900 space-y-3">
      <div className="flex items-center justify-between">
        <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-700 dark:text-neutral-300 font-semibold">
          Interactive Chunk Streaming Simulation (512 SNPs/Chunk)
        </div>
        <div className="text-[11px] font-mono text-neutral-500">
          Chunk {currentChunk + 1} of {totalChunks}
        </div>
      </div>

      <p className="text-xs text-neutral-500 font-sans">
        Genotype data is partitioned into discrete 512-SNP chunks. The pipeline executes chunks sequentially with synchronous host-to-device transfers (<code>cudaDeviceSynchronize</code>), maintaining a compact ~4.19 MiB active VRAM streaming buffer for N=2,048.
      </p>

      {/* Visual Chunk Bar */}
      <div className="grid grid-cols-6 gap-1.5">
        {Array.from({ length: totalChunks }).map((_, i) => (
          <button
            key={i}
            onClick={() => setCurrentChunk(i)}
            className={cn(
              'p-2.5 text-center border text-[11px] font-mono transition-colors focus:outline-none',
              i === currentChunk
                ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-neutral-100 dark:text-neutral-900 font-bold'
                : i < currentChunk
                ? 'border-neutral-300 dark:border-neutral-700 bg-neutral-100 dark:bg-neutral-800 text-neutral-400 line-through'
                : 'border-neutral-200 dark:border-neutral-800 text-neutral-600 dark:text-neutral-400'
            )}
          >
            <div>Chunk {i}</div>
            <div className="text-[9px] mt-0.5 opacity-70">
              SNPs {i * 512}–{(i + 1) * 512 - 1}
            </div>
          </button>
        ))}
      </div>

      {/* State Inspector */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono p-3 bg-neutral-50 dark:bg-neutral-950 border border-neutral-200 dark:border-neutral-800">
        <div>
          <span className="text-[10px] text-neutral-400 block">Active Status</span>
          <span className="text-neutral-800 dark:text-neutral-200">
            {currentChunk === totalChunks - 1 ? 'Finalizing Run' : 'Active In-Kernel'}
          </span>
        </div>
        <div>
          <span className="text-[10px] text-neutral-400 block">Buffer A (Compute)</span>
          <span className="text-neutral-800 dark:text-neutral-200">
            Chunk {currentChunk} ({bufferSizeBytes.toFixed(1)} MiB)
          </span>
        </div>
        <div>
          <span className="text-[10px] text-neutral-400 block">Buffer B (PCIe DMA)</span>
          <span className="text-neutral-800 dark:text-neutral-200">
            {currentChunk + 1 < totalChunks ? `Chunk ${currentChunk + 1} (${bufferSizeBytes.toFixed(1)} MiB)` : 'Idle (EOF)'}
          </span>
        </div>
        <div>
          <span className="text-[10px] text-neutral-400 block">FP64 Accumulators</span>
          <span className="text-neutral-800 dark:text-neutral-200">32 / warp (sm_89)</span>
        </div>
      </div>

      {/* Navigation Buttons */}
      <div className="flex justify-between items-center pt-1">
        <button
          onClick={() => setCurrentChunk(Math.max(0, currentChunk - 1))}
          disabled={currentChunk === 0}
          className="px-2.5 py-1 text-xs font-mono border border-neutral-200 dark:border-neutral-800 disabled:opacity-30 hover:border-neutral-400 flex items-center gap-1"
        >
          <ChevronLeft className="w-3.5 h-3.5" /> Previous Chunk
        </button>
        <button
          onClick={() => setCurrentChunk(Math.min(totalChunks - 1, currentChunk + 1))}
          disabled={currentChunk === totalChunks - 1}
          className="px-2.5 py-1 text-xs font-mono border border-neutral-200 dark:border-neutral-800 disabled:opacity-30 hover:border-neutral-400 flex items-center gap-1"
        >
          Next Chunk <ChevronRight className="w-3.5 h-3.5" />
        </button>
      </div>
    </div>
  );
}

export function MethodologyPage(): React.JSX.Element {
  return (
    <PageContainer>
      {/* 1. Page Header */}
      <PageHeader
        category="Mathematical & Scientific Specifications"
        title="Scientific & Algorithmic Methodology"
        description="Formal statistical formulations, orthogonal FWL linear regression, iteratively reweighted least squares (IRLS), GPU warp-reduction memory hierarchies, multiple testing corrections, and cryptographic security boundaries."
      />

      {/* 2. Top Metric Ribbon */}
      <ResponsiveGrid cols={4}>
        <MetricCard
          label="Linear GWAS Model"
          value="FWL OLS"
          caption="cuSOLVER QR covariate projection"
          classification="metadata"
        />
        <MetricCard
          label="Logistic GWAS Model"
          value="IRLS Newton"
          caption="Cholesky SE with step-halving"
          classification="metadata"
        />
        <MetricCard
          label="GPU Streaming Unit"
          value="512 SNPs"
          caption="Synchronous 4.19 MiB VRAM buffer"
          classification="metadata"
        />
        <MetricCard
          label="Storage Cipher"
          value="AES-128-GCM"
          caption="NIST SP 800-38D chunk authentication"
          classification="metadata"
        />
      </ResponsiveGrid>

      {/* 3. Expandable Methodology Sections */}
      <div className="space-y-4">
        {/* Section 1: Experimental Data Preparation */}
        <MethodologySection
          id="METHODOLOGY 01"
          title="Experimental Data Preparation & Quality Control"
          badge="Preprocessing"
          icon={<Database className="w-4 h-4" />}
          isOpenDefault={true}
        >
          <p>
            Genomic datasets are structured in variant-major layout, where each variant is represented
            as a contiguous vector of length <em>N</em> containing allele dosages (0.0, 1.0, 2.0) as
            single-precision <code>float32</code> values. Preprocessing enforces four mandatory quality filters:
          </p>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 font-mono text-xs">
            <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
              <span className="text-[10px] text-neutral-500 uppercase block mb-1">Call Rate Threshold</span>
              <span>Call rate &ge; 98.0% (missingness &le; 2.0% in lab pipeline; 95% default exploratory bound)</span>
            </div>
            <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
              <span className="text-[10px] text-neutral-500 uppercase block mb-1">Minor Allele Frequency</span>
              <span>MAF &ge; 1.0% (MAC &ge; 41 in N=2,048 samples)</span>
            </div>
            <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
              <span className="text-[10px] text-neutral-500 uppercase block mb-1">Genotype Variance Filter</span>
              <span>Variance &sigma;&sup2; &gt; 1.0 &times; 10<sup>&minus;8</sup> (removes invariant/monomorphic loci)</span>
            </div>
            <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
              <span className="text-[10px] text-neutral-500 uppercase block mb-1">Imputation Strategy</span>
              <span>Mean-dosage imputation for sporadic missing entries</span>
            </div>
          </div>
          <p>
            Synthetic genotypes are generated with planted causal variants having known ground-truth effect
            sizes &beta; to evaluate statistical power and signal recovery across all workload tiers.
          </p>
          <div className="pt-1">
            <Link to="/dataset-statistics" className="text-neutral-800 dark:text-neutral-200 underline font-mono text-[11px]">
              Inspect empirical cohort distributions in Dataset Statistics &rarr;
            </Link>
          </div>
        </MethodologySection>

        {/* Section 2: Linear Regression & FWL Theorem */}
        <MethodologySection
          id="METHODOLOGY 02"
          title="Linear Association Testing via Frisch-Waugh-Lovell (FWL) Theorem"
          badge="Continuous Traits"
          icon={<Calculator className="w-4 h-4" />}
          isOpenDefault={true}
        >
          <p>
            For continuous traits, the full multiple linear regression model adjusting for demographic
            covariates (e.g., age, sex, principal components) is expressed as:
          </p>
          <div className="p-3 bg-neutral-100 dark:bg-neutral-950 border border-neutral-200 dark:border-neutral-800 font-mono text-center text-xs">
            y = &alpha;&middot;1 + X_cov&middot;&gamma; + g_j&middot;&beta;_j + &epsilon;, &nbsp;&nbsp;&epsilon; ~ N(0, &sigma;&sup2;&middot;I)
          </div>
          <p>
            Solving this directly for millions of variants requires repeated matrix inversions. We exploit
            the <strong>Frisch-Waugh-Lovell (FWL) Orthogonal Projection Theorem</strong>:
          </p>
          <ol className="space-y-1.5 pl-4 list-decimal">
            <li>
              Construct nuisance matrix Z = [1_N, X_cov] of size N &times; (K + 1).
            </li>
            <li>
              Compute QR factorization on the GPU once per cohort: Z = Q&middot;R using cuSOLVER double precision (<code>cusolverDnDgeqrf</code>).
            </li>
            <li>
              Pre-residualize phenotype vector: y_resid = y &minus; Q&middot;(Q<sup>T</sup>&middot;y).
            </li>
            <li>
              For each variant g_j in registers, project out covariates: g_resid = g_j &minus; Q&middot;(Q<sup>T</sup>&middot;g_j).
            </li>
            <li>
              Evaluate simple univariate OLS directly from inner products in double precision:
              <div className="my-1.5 p-2 bg-neutral-100 dark:bg-neutral-950 border border-neutral-200 dark:border-neutral-800 text-center font-mono">
                &beta;_j = (g_resid<sup>T</sup>&middot;y_resid) / (g_resid<sup>T</sup>&middot;g_resid)
              </div>
            </li>
            <li>
              Compute standard error SE(&beta;_j) = sqrt(RSS / ((N &minus; K &minus; 2)&middot;(g_resid<sup>T</sup>&middot;g_resid))), t-statistic t = &beta;_j / SE(&beta;_j), and exact Student&apos;s t p-value.
            </li>
          </ol>
        </MethodologySection>

        {/* Section 3: Logistic Regression via Newton-Raphson IRLS */}
        <MethodologySection
          id="METHODOLOGY 03"
          title="Logistic Association Testing via Iteratively Reweighted Least Squares (IRLS)"
          badge="Binary Endpoints"
          icon={<Calculator className="w-4 h-4" />}
        >
          <p>
            For case-control binary endpoints (y_i &isin; &#123;0, 1&#125;), the relationship is modeled
            via the logit link function:
          </p>
          <div className="p-3 bg-neutral-100 dark:bg-neutral-950 border border-neutral-200 dark:border-neutral-800 font-mono text-center text-xs">
            P(y_i = 1 | x_i, g_ij) = &sigma;(&alpha; + x_i<sup>T</sup>&middot;&gamma; + g_ij&middot;&beta;_j) = 1 / (1 + exp(&minus;(&alpha; + x_i<sup>T</sup>&middot;&gamma; + g_ij&middot;&beta;_j)))
          </div>
          <p>
            Because no closed-form solution exists, our CUDA kernel applies Newton-Raphson Iteratively
            Reweighted Least Squares (IRLS) per variant:
          </p>
          <ul className="space-y-1.5 pl-4 list-disc">
            <li>
              <strong>Gradient Vector:</strong> u(&theta;) = X<sup>T</sup>&middot;(y &minus; p), where p_i = &sigma;(X_i&middot;&theta;).
            </li>
            <li>
              <strong>Fisher Information Matrix (Hessian):</strong> H = X<sup>T</sup>&middot;W&middot;X, where W = diag(p_i&middot;(1 &minus; p_i)).
            </li>
            <li>
              <strong>Cholesky Solve:</strong> H = L&middot;L<sup>T</sup>. Parameter updates solve L&middot;L<sup>T</sup>&middot;&Delta;&theta; = u.
            </li>
            <li>
              <strong>Backtracking Step-Halving:</strong> If the proposed update decreases log-likelihood, step size &eta; is halved (&eta; &larr; &eta; / 2) up to 5 times.
            </li>
            <li>
              <strong>SE Shortcut:</strong> The variant standard error is computed directly from the inverted Cholesky factor: SE(&beta;) = 1 / L<sub>P-1, P-1</sub>.
            </li>
            <li>
              <strong>Hypothesis Testing:</strong> Wald test statistic z = &beta; / SE(&beta;), two-sided asymptotic p-value p = 2&middot;(1 &minus; &Phi;(|z|)), odds ratio OR = exp(&beta;).
            </li>
          </ul>
        </MethodologySection>

        {/* Section 4: GPU Chunk Streaming & Memory Management */}
        <MethodologySection
          id="METHODOLOGY 04"
          title="GPU Memory Streaming & Warp Shuffle Reduction Hierarchy"
          badge="CUDA sm_89"
          icon={<Cpu className="w-4 h-4" />}
          isOpenDefault={true}
        >
          <p>
            To execute GWAS across workloads up to 50 GB without out-of-memory errors on a 16 GB workstation card,
            the engine enforces chunk-based streaming execution.
          </p>

          <InteractiveChunkSimulator />

          <div className="space-y-2 pt-2">
            <h4 className="text-xs font-mono font-semibold uppercase tracking-wider text-neutral-800 dark:text-neutral-200">
              Architectural Design Principles
            </h4>
            <ul className="space-y-1 pl-4 list-disc">
              <li>
                <strong>Fixed 512-SNP Chunks:</strong> Regardless of whether the total dataset contains 1,221 SNPs (10 MB) or 6,103,516 SNPs (50 GB), processing occurs in 512-variant streaming slices.
              </li>
              <li>
                <strong>Synchronous Streaming:</strong> Discrete 512-SNP chunks are transferred and synchronized with <code>cudaDeviceSynchronize()</code>, ensuring strict VRAM bounds without requiring unbounded memory allocation.
              </li>
              <li>
                <strong>Warp Shuffle Reductions:</strong> Inner products across samples use warp-level <code>__shfl_down_sync</code> primitives on Ada Lovelace (sm_89) rather than global atomics, eliminating memory contention.
              </li>
              <li>
                <strong>Precision Policy:</strong> Genotype inputs reside in 32-bit floating point (float32) for bandwidth efficiency; all accumulators, QR projections, and Cholesky linear solves execute in double precision (float64).
              </li>
            </ul>
          </div>
        </MethodologySection>

        {/* Section 5: Multiple Testing & Calibration */}
        <MethodologySection
          id="METHODOLOGY 05"
          title="Statistical Evaluation & Multiple Hypothesis Testing Calibration"
          badge="Inference"
          icon={<Layers className="w-4 h-4" />}
        >
          <p>
            Testing millions of variants simultaneously induces severe false discovery risks. We apply
            three rigorous calibration procedures:
          </p>
          <div className="space-y-3 font-mono text-xs">
            <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
              <span className="text-[10px] text-neutral-500 uppercase block mb-1">Genome-Wide Significance</span>
              <span>&alpha; = 5.0 &times; 10<sup>&minus;8</sup> (standard Bonferroni threshold for ~1,000,000 independent LD blocks)</span>
            </div>
            <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
              <span className="text-[10px] text-neutral-500 uppercase block mb-1">Genomic Inflation Factor (&lambda;_GC)</span>
              <span>&lambda;_GC = median(&chi;&sup2;_obs) / median(&chi;&sup2;_exp) = median(&chi;&sup2;_obs) / 0.454936</span>
            </div>
            <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
              <span className="text-[10px] text-neutral-500 uppercase block mb-1">Benjamini-Hochberg False Discovery Rate</span>
              <span>Step-up FDR control with monotonic q-value enforcement: q_(i) = min(q_(i+1), p_(i)&middot;M / i)</span>
            </div>
          </div>
          <p>
            Quantile-Quantile (Q-Q) plots are rendered with pointwise 95% Beta distribution confidence
            envelopes to verify whether observed deviations reflect true genetic architecture or population stratification.
          </p>
          <div className="pt-1">
            <Link to="/statistics-lab" className="text-neutral-800 dark:text-neutral-200 underline font-mono text-[11px]">
              Explore multiple testing controls interactively in Statistics Lab &rarr;
            </Link>
          </div>
        </MethodologySection>

        {/* Section 6: Four-Tier Benchmark Methodology */}
        <MethodologySection
          id="METHODOLOGY 06"
          title="Four-Tier Benchmark Protocol & Timing Domains"
          badge="Performance"
          icon={<Cpu className="w-4 h-4" />}
        >
          <p>
            Performance benchmarking follows the standardized 4-tier experimental protocol defined in
            <code>FOUR_TIER_EXPERIMENT_PLAN.md</code>:
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-xs font-mono border-collapse my-2">
              <thead>
                <tr className="border-b border-neutral-200 dark:border-neutral-800 text-[10px] text-neutral-500 uppercase">
                  <th className="text-left py-1.5">Tier</th>
                  <th className="text-left py-1.5">Genotype Size</th>
                  <th className="text-left py-1.5">Samples (N)</th>
                  <th className="text-left py-1.5">Variants (M)</th>
                  <th className="text-left py-1.5">Target Workload</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-100 dark:divide-neutral-900">
                <tr>
                  <td className="py-1.5 font-semibold">Tier 1 (10mb)</td>
                  <td className="py-1.5">10,002,432 B</td>
                  <td className="py-1.5">2,048</td>
                  <td className="py-1.5">1,221</td>
                  <td className="py-1.5">Fast integration & smoke testing</td>
                </tr>
                <tr>
                  <td className="py-1.5 font-semibold">Tier 2 (100mb)</td>
                  <td className="py-1.5">99,999,744 B</td>
                  <td className="py-1.5">2,048</td>
                  <td className="py-1.5">12,207</td>
                  <td className="py-1.5">Intermediate throughput scaling</td>
                </tr>
                <tr>
                  <td className="py-1.5 font-semibold">Tier 3 (250mb)</td>
                  <td className="py-1.5">250,003,456 B</td>
                  <td className="py-1.5">2,048</td>
                  <td className="py-1.5">30,518</td>
                  <td className="py-1.5">Medium-high density scan</td>
                </tr>
                <tr>
                  <td className="py-1.5 font-semibold">Tier 4 (1gb)</td>
                  <td className="py-1.5">999,997,440 B</td>
                  <td className="py-1.5">2,048</td>
                  <td className="py-1.5">122,070</td>
                  <td className="py-1.5">Production cohort stress test</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p>
            Timing isolates <strong>Wall-Clock Throughput</strong> (including Python orchestration, disk I/O, and PCIe copies)
            from raw <strong>GPU Kernel Compute Throughput</strong> measured via high-resolution CUDA events.
          </p>
        </MethodologySection>

        {/* Section 7: Numerical Validation & Error Tolerances */}
        <MethodologySection
          id="METHODOLOGY 07"
          title="Numerical Validation against Statsmodels CPU Reference"
          badge="Validation Gate"
          icon={<Layers className="w-4 h-4" />}
        >
          <p>
            Downstream benchmarking is strictly gated behind an independent numerical concordance check:
          </p>
          <ul className="space-y-1.5 pl-4 list-disc">
            <li>
              25 sampled variants across linear and logistic models (50 records total) evaluated against <code>statsmodels.regression.linear_model.OLS</code> and <code>statsmodels.genmod.generalized_linear_model.GLM</code> with Binomial family.
            </li>
            <li>
              <strong>Linear Tolerances:</strong> Max absolute error |&Delta;&beta;| &le; 1.0 &times; 10<sup>&minus;6</sup> (measured: 4.28 &times; 10<sup>&minus;12</sup>), max |&Delta;p| &le; 1.0 &times; 10<sup>&minus;5</sup>.
            </li>
            <li>
              <strong>Logistic Tolerances:</strong> Max absolute error |&Delta;&beta;| &le; 1.0 &times; 10<sup>&minus;4</sup> (measured: 1.77 &times; 10<sup>&minus;9</sup>), max |&Delta;SE| &le; 1.0 &times; 10<sup>&minus;3</sup> (measured: 4.53 &times; 10<sup>&minus;6</sup>).
            </li>
            <li>
              100% of tested variants passed all concordance criteria, verifying that GPU acceleration produces zero loss in statistical validity.
            </li>
          </ul>
        </MethodologySection>

        {/* Section 8: Security & Cryptographic Methodology */}
        <MethodologySection
          id="METHODOLOGY 08"
          title="Cryptographic Security Model: AES-128-GCM Container Format"
          badge="Privacy Layer"
          icon={<Shield className="w-4 h-4" />}
        >
          <p>
            Data-at-rest protection is implemented in the <code>.gwasenc</code> container format:
          </p>
          <ul className="space-y-1.5 pl-4 list-disc">
            <li>
              <strong>NIST SP 800-38D AES-128-GCM:</strong> 128-bit key, 96-bit CSPRNG nonce per chunk, and 128-bit GMAC polynomial authentication tag over GF(2<sup>128</sup>).
            </li>
            <li>
              <strong>Context Binding (AAD):</strong> Additional Authenticated Data binds the <code>dataset_id</code> and <code>file_role</code> (e.g., genotypes vs covariates), preventing splicing or transplantation attacks between files.
            </li>
            <li>
              <strong>Framing Overhead:</strong> 91-byte container header + 36 bytes per 512-SNP chunk frame (4B index + 12B nonce + 4B length + 16B tag). Framing overhead represents &lt; 0.002% on datasets &ge; 10 MB.
            </li>
            <li>
              <strong>Integrity Verification:</strong> Any single-bit alteration, tag truncation, or chunk reordering immediately triggers an authentication error before any unauthenticated plaintext is decrypted.
            </li>
          </ul>
        </MethodologySection>

        {/* Section 9: Academic Literature & References */}
        <MethodologySection
          id="METHODOLOGY 09"
          title="Academic Citations & Literature References"
          badge="Bibliography"
          icon={<BookOpen className="w-4 h-4" />}
        >
          <div className="space-y-3 font-sans text-xs">
            <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
              <div className="font-semibold text-neutral-900 dark:text-neutral-100">
                1. Foundational TEE Literature (Gyosa Reference)
              </div>
              <div className="text-neutral-600 dark:text-neutral-400 mt-0.5">
                Cláudia V. Brito, Pedro G. Ferreira, and João T. Paulo, &ldquo;Exploiting Trusted Execution Environments and Distributed Computation for Genomic Association Tests,&rdquo; <em>IEEE Journal of Biomedical and Health Informatics</em>, vol. 30, no. 2, pp. 789–801, Feb. 2026.
              </div>
              <a
                href="https://doi.org/10.1109/JBHI.2025.3562364"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 text-[11px] font-mono text-neutral-500 hover:text-neutral-800 dark:hover:text-neutral-200 mt-1"
              >
                <span>DOI: 10.1109/JBHI.2025.3562364</span>
                <ExternalLink className="w-3 h-3" />
              </a>
            </div>

            <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
              <div className="font-semibold text-neutral-900 dark:text-neutral-100">
                2. Frisch-Waugh-Lovell Theorem
              </div>
              <div className="text-neutral-600 dark:text-neutral-400 mt-0.5">
                R. Frisch and F. V. Waugh, &ldquo;Partial Time Series Analysis,&rdquo; <em>Econometrica</em>, vol. 1, no. 4, pp. 387–401, 1933; and M. C. Lovell, &ldquo;Seasonal Adjustment of Economic Time Series and Multiple Regression Analysis,&rdquo; <em>JASA</em>, 1963.
              </div>
            </div>

            <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
              <div className="font-semibold text-neutral-900 dark:text-neutral-100">
                3. Galois/Counter Mode (GCM) Specification
              </div>
              <div className="text-neutral-600 dark:text-neutral-400 mt-0.5">
                M. Dworkin, &ldquo;Recommendation for Block Cipher Modes of Operation: Galois/Counter Mode (GCM) and GMAC,&rdquo; <em>NIST Special Publication 800-38D</em>, National Institute of Standards and Technology, Nov. 2007.
              </div>
            </div>
          </div>
        </MethodologySection>
      </div>

      {/* 4. Limitations & Scope Boundary Note */}
      <LimitationNote title="Algorithmic Assumptions & Null Distribution">
        The reported linear and logistic formulations assume an additive genetic model with standard unconstrained regression coefficients. Population stratification is monitored via the genomic inflation factor (&lambda;<sub>GC</sub>). No Firth penalized likelihood correction is implemented for ultra-rare variants with zero cell counts.
      </LimitationNote>
    </PageContainer>
  );
}
