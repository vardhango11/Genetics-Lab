/**
 * src/components/architecture/ComponentInspector.tsx
 *
 * Interactive inspector for system components across Gyosa, Phase 1, Phase 2, and Genetic Lab.
 * Shows operational domain, status (Implemented / Proposed / Reference), file path,
 * inputs, outputs, mathematical methods, and architectural constraints.
 */
import React, { useState } from 'react';
import { Badge } from '@/components/ui/Badge';
import { cn } from '@/lib/utils';
import { FileCode, Cpu, Shield, Database, Terminal, Layers } from 'lucide-react';

export interface ComponentSpec {
  id: string;
  name: string;
  domain: 'Host Orchestration' | 'GPU Compute' | 'Cryptographic Storage' | 'Validation' | 'Proposed Phase 2' | 'Gyosa Reference' | 'Application UI';
  status: 'implemented' | 'proposed' | 'reference';
  filePath?: string;
  runtime: string;
  hardware: string;
  description: string;
  inputs: string[];
  outputs: string[];
  algorithms: string[];
  securityRole: string;
}

const COMPONENTS: ComponentSpec[] = [
  {
    id: 'linear-gwas',
    name: 'Linear GWAS Kernel (linear_gwas.cu)',
    domain: 'GPU Compute',
    status: 'implemented',
    filePath: 'cuda/linear_gwas.cu',
    runtime: 'CUDA C++17 (sm_89, CUDA 13.3)',
    hardware: 'NVIDIA RTX 2000 Ada (16 GB GDDR6 ECC)',
    description:
      'Performs per-variant covariate-adjusted linear regression using the Frisch-Waugh-Lovell (FWL) orthogonal projection theorem. Projects out demographic covariates via cuSOLVER Dn double-precision QR decomposition, then performs per-SNP OLS regressions in GPU registers.',
    inputs: ['genotypes.bin (variant-major float32)', 'analysis_covariates.bin (K covariates)', 'phenotype.bin (continuous trait)'],
    outputs: ['results_linear.csv (β, SE, t-statistic, p-value)', 'metrics.json (kernel timing, throughput)'],
    algorithms: ['cuSOLVER Dn DGEQRF/DORMQR', 'Frisch-Waugh-Lovell projection', 'Warp shuffle FP64 reduction (__shfl_down_sync)', "Student's t exact CDF"],
    securityRole: 'Executes within GPU VRAM on decrypted staging data after host authorization. No TEE isolation.',
  },
  {
    id: 'logistic-gwas',
    name: 'Logistic GWAS Kernel (logistic_gwas.cu)',
    domain: 'GPU Compute',
    status: 'implemented',
    filePath: 'cuda/logistic_gwas.cu',
    runtime: 'CUDA C++17 (sm_89, CUDA 13.3)',
    hardware: 'NVIDIA RTX 2000 Ada (16 GB GDDR6 ECC)',
    description:
      'Performs per-variant covariate-adjusted logistic regression for binary case-control traits via Iteratively Reweighted Least Squares (IRLS / Newton-Raphson). Employs cooperative per-block threads, bounded backtracking step-halving, and Cholesky matrix inversion.',
    inputs: ['genotypes.bin (variant-major float32)', 'analysis_covariates.bin (K covariates)', 'phenotype_bin.bin (0/1 case-control)'],
    outputs: ['results_logistic.csv (β, SE, Wald z, p-value, odds ratio, iterations)', 'metrics.json'],
    algorithms: ['IRLS / Newton-Raphson optimization', 'Cholesky LLᵀ decomposition with SE shortcut (1 / L_pp)', 'Backtracking step-halving (softplus loss)', 'Asymptotic Wald normal CDF'],
    securityRole: 'Executes within GPU VRAM on decrypted staging data after host authorization. No TEE isolation.',
  },
  {
    id: 'crypto-engine',
    name: 'AES-128-GCM Container Engine',
    domain: 'Cryptographic Storage',
    status: 'implemented',
    filePath: 'privacy/crypto_engine.py',
    runtime: 'Python 3.11 / cryptography (OpenSSL 3.x)',
    hardware: 'Host CPU (Intel / AMD x86_64)',
    description:
      'Manages authenticated storage at rest using AES-128 in Galois/Counter Mode (GCM). Implements chunked streaming encryption (.gwasenc container) with authenticated associated data (AAD) binding dataset ID and file role.',
    inputs: ['Raw staged binaries (.bin)', '128-bit symmetric key (GWAS_AES_KEY_HEX)'],
    outputs: ['.gwasenc container (91-byte header + chunk frames with 12B nonces and 16B GMAC tags)'],
    algorithms: ['NIST SP 800-38D AES-128-GCM', 'GMAC polynomial authentication tag over GF(2¹²⁸)', 'CSPRNG 96-bit nonces (secrets.token_bytes)'],
    securityRole: 'Confidentiality & integrity of data at rest. Guarantees zero plaintext exposure upon tampering or truncation.',
  },
  {
    id: 'chunk-planner',
    name: 'VRAM Chunk Planner (chunk_planner.hpp)',
    domain: 'GPU Compute',
    status: 'implemented',
    filePath: 'cuda/common/chunk_planner.hpp',
    runtime: 'C++17 Header Library',
    hardware: 'Host CPU / GPU Runtime query',
    description:
      'Calculates dynamic GPU memory footprints to partition massive genomic workloads into manageable chunks that fit comfortably within GPU VRAM limits. Enforces 512-SNP default streaming units executed synchronously with cudaDeviceSynchronize().',
    inputs: ['Sample count N', 'Variant count M', 'Available device VRAM query (cudaMemGetInfo)'],
    outputs: ['Chunk plan: variantsPerChunk (512), totalChunks, activeStreamingBufferSize (~4.19 MiB)'],
    algorithms: ['Footprint equation: (N × chunk_size × 4) + N×(K+1)×8 + overhead', 'Memory headroom verification (> 90% free VRAM)'],
    securityRole: 'Prevents out-of-memory crashes; bounds maximum unencrypted data resident in VRAM at any single instant.',
  },
  {
    id: 'validation-harness',
    name: 'Numerical Concordance Validator',
    domain: 'Validation',
    status: 'implemented',
    filePath: 'validation/reference_models.py',
    runtime: 'Python 3.11 (statsmodels 0.14, SciPy, NumPy)',
    hardware: 'Host CPU',
    description:
      'Performs independent double-precision CPU regression on 25 sampled variants across linear and logistic models to verify numerical concordance against statsmodels OLS and GLM Binomial.',
    inputs: ['Staged binary data', 'CUDA results_linear.csv / results_logistic.csv'],
    outputs: ['validation_results.csv (50 records)', 'Concordance summary (|Δβ|, |ΔSE|, |Δp| error residuals)'],
    algorithms: ['Double-precision Statsmodels OLS', 'Double-precision Statsmodels GLM Binomial', 'Tolerance threshold verification'],
    securityRole: 'Quality gate ensuring zero statistical degradation from GPU parallelization.',
  },
  {
    id: 'gen-dataset',
    name: 'Synthetic Genomic Dataset Generator',
    domain: 'Host Orchestration',
    status: 'implemented',
    filePath: 'data/gen_dataset.py',
    runtime: 'Python 3.11 / NumPy',
    hardware: 'Host CPU',
    description:
      'Synthesizes realistic genotype dosage matrices with planted causal signals across 4 workload tiers (10 MB to 1 GB), continuous phenotypes under additive genetic architecture, and binary case-control status.',
    inputs: ['Cohort dimensions (N, M, K)', 'Causal SNP indices and effect sizes β', 'Target heritability h²'],
    outputs: ['genotypes.bin (variant-major float32)', 'phenotype.bin', 'covariates.bin', 'dataset_manifest.json'],
    algorithms: ['Binomial dosage generation via Hardy-Weinberg frequencies', 'Linear combination phenotype y = X_causal·β + ε', 'Logistic sigmoid probability thresholding'],
    securityRole: 'Generates reproducible research benchmarks without using real patient data.',
  },
  {
    id: 'gyosa-enclave',
    name: 'Intel SGX Enclave (Gyosa Reference)',
    domain: 'Gyosa Reference',
    status: 'reference',
    runtime: 'Intel SGX SDK / C++',
    hardware: 'Intel Xeon CPU with SGX EPC',
    description:
      'In the Gyosa reference architecture (Brito et al., IEEE JBHI 2026), statistical GWAS is executed inside an Intel SGX hardware-encrypted enclave with remote attestation via EPID/DCAP.',
    inputs: ['Encrypted partition RDDs from Apache Spark'],
    outputs: ['Enclave-attested aggregated regression statistics'],
    algorithms: ['EPC memory page encryption', 'In-enclave CPU OLS & IRLS', 'Remote attestation'],
    securityRole: 'Hardware-backed CPU TEE protecting data in use. Limited by 128–512 MiB EPC paging bottleneck.',
  },
  {
    id: 'phase2-tee',
    name: 'Hopper Confidential Computing (Phase 2)',
    domain: 'Proposed Phase 2',
    status: 'proposed',
    runtime: 'NVIDIA Confidential Computing / Hopper H100/H200',
    hardware: 'Confidential Computing GPU (Hopper H100/H200 with AP-TEE)',
    description:
      'Proposed Phase 2 confidential computing extension where GPU VRAM is encrypted at hardware level by on-chip AES engines and PCIe transfers are protected with hardware-managed session keys.',
    inputs: ['Attested encrypted DMA streams over PCIe'],
    outputs: ['Hardware-attested association summary records'],
    algorithms: ['NVIDIA Hopper TEE hardware memory encryption', 'PCIe IDE (Integrity and Data Encryption)', 'GPU remote attestation (SPDM)'],
    securityRole: 'Proposed future work. Hardware-enforced isolation of GPU memory against hypervisor/host root compromises.',
  },
  {
    id: 'genetic-lab-ui',
    name: 'Genetic Lab Frontend',
    domain: 'Application UI',
    status: 'implemented',
    filePath: 'src/App.tsx & src/pages/*',
    runtime: 'React 18 + TypeScript 5 (Vite)',
    hardware: 'Client Web Browser',
    description:
      'Standalone single-page scientific exploration application for GPU-accelerated genomic association studies. Features 11 routes, Plotly visualizations, live Web Crypto simulation, and pure TypeScript statistical engines.',
    inputs: ['Static JSON/CSV data assets in /data/'],
    outputs: ['Interactive Manhattan plots, Q-Q plots, telemetry curves, tolerance explorers'],
    algorithms: ['Client-side Web Crypto AES-128-GCM', 'Pure TS Abramowitz & Stegun erf', 'Acklam inverse normal CDF', 'Plotly monochrome styling'],
    securityRole: 'Zero external network transmission. Fully isolated client-side exploration.',
  },
];

export function ComponentInspector(): React.JSX.Element {
  const [selectedId, setSelectedId] = useState<string>('linear-gwas');
  const comp = COMPONENTS.find((c) => c.id === selectedId) || COMPONENTS[0];

  const getDomainIcon = (domain: ComponentSpec['domain']) => {
    switch (domain) {
      case 'GPU Compute':
        return <Cpu className="w-4 h-4 text-neutral-600 dark:text-neutral-400" />;
      case 'Cryptographic Storage':
        return <Shield className="w-4 h-4 text-neutral-600 dark:text-neutral-400" />;
      case 'Validation':
        return <Layers className="w-4 h-4 text-neutral-600 dark:text-neutral-400" />;
      case 'Host Orchestration':
        return <Terminal className="w-4 h-4 text-neutral-600 dark:text-neutral-400" />;
      case 'Application UI':
        return <FileCode className="w-4 h-4 text-neutral-600 dark:text-neutral-400" />;
      default:
        return <Database className="w-4 h-4 text-neutral-600 dark:text-neutral-400" />;
    }
  };

  const getStatusBadge = (status: ComponentSpec['status']) => {
    switch (status) {
      case 'implemented':
        return <Badge variant="default">Phase 1 Implemented</Badge>;
      case 'proposed':
        return <Badge variant="subtle">Phase 2 Proposed</Badge>;
      case 'reference':
        return <Badge variant="outline">Gyosa Reference</Badge>;
    }
  };

  return (
    <div className="space-y-4">
      <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
        Component Inspector & Architecture Registry
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Component Selector List */}
        <div className="lg:col-span-4 border border-neutral-200 dark:border-neutral-800 divide-y divide-neutral-200 dark:divide-neutral-800">
          <div className="p-2.5 bg-neutral-100/60 dark:bg-neutral-900/60 text-[11px] font-mono uppercase tracking-wider text-neutral-600 dark:text-neutral-400 font-semibold">
            Registered System Modules ({COMPONENTS.length})
          </div>
          <div className="divide-y divide-neutral-100 dark:divide-neutral-900 max-h-[480px] overflow-y-auto">
            {COMPONENTS.map((item) => (
              <button
                key={item.id}
                onClick={() => setSelectedId(item.id)}
                className={cn(
                  'w-full text-left p-2.5 transition-colors flex items-center justify-between text-xs font-sans',
                  item.id === selectedId
                    ? 'bg-neutral-900 dark:bg-neutral-100 text-neutral-100 dark:text-neutral-900 font-medium'
                    : 'text-neutral-700 dark:text-neutral-300 hover:bg-neutral-50 dark:hover:bg-neutral-900/40'
                )}
              >
                <div className="flex items-center gap-2 truncate">
                  {getDomainIcon(item.domain)}
                  <span className="truncate">{item.name}</span>
                </div>
                <span
                  className={cn(
                    'text-[9px] font-mono uppercase shrink-0 ml-1 px-1 py-0.5 border',
                    item.status === 'implemented'
                      ? item.id === selectedId
                        ? 'border-neutral-700 dark:border-neutral-300 text-neutral-300 dark:text-neutral-700'
                        : 'border-neutral-300 dark:border-neutral-700 text-neutral-500'
                      : 'border-dashed border-neutral-400 dark:border-neutral-600 text-neutral-400'
                  )}
                >
                  {item.status === 'implemented' ? 'P1' : item.status === 'proposed' ? 'P2' : 'REF'}
                </span>
              </button>
            ))}
          </div>
        </div>

        {/* Selected Component Inspection Panel */}
        <div className="lg:col-span-8 border border-neutral-200 dark:border-neutral-800 p-5 space-y-4 bg-neutral-50/40 dark:bg-neutral-950/40">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-neutral-200 dark:border-neutral-800 pb-3">
            <div>
              <div className="flex items-center gap-2 mb-1">
                <span className="text-[10px] font-mono text-neutral-500 uppercase tracking-widest">
                  {comp.domain}
                </span>
                {getStatusBadge(comp.status)}
              </div>
              <h4 className="text-base font-light text-neutral-900 dark:text-neutral-100 font-sans">
                {comp.name}
              </h4>
            </div>
            {comp.filePath && (
              <span className="text-[11px] font-mono text-neutral-500 bg-neutral-100 dark:bg-neutral-900 px-2 py-1 border border-neutral-200 dark:border-neutral-800 self-start sm:self-auto">
                {comp.filePath}
              </span>
            )}
          </div>

          <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans leading-relaxed">
            {comp.description}
          </p>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs font-sans">
            <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 space-y-1">
              <span className="text-[10px] font-mono uppercase tracking-wider text-neutral-500 block">
                Execution Runtime
              </span>
              <span className="font-mono text-neutral-800 dark:text-neutral-200">{comp.runtime}</span>
            </div>
            <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 space-y-1">
              <span className="text-[10px] font-mono uppercase tracking-wider text-neutral-500 block">
                Hardware Target
              </span>
              <span className="font-mono text-neutral-800 dark:text-neutral-200">{comp.hardware}</span>
            </div>
          </div>

          <div className="space-y-3 pt-2">
            <div>
              <span className="text-[11px] font-mono uppercase tracking-wider text-neutral-500 block mb-1">
                Inputs & Data Contracts
              </span>
              <ul className="space-y-1">
                {comp.inputs.map((inp) => (
                  <li key={inp} className="flex items-start gap-2 text-xs font-sans text-neutral-700 dark:text-neutral-300">
                    <span className="text-neutral-400 mt-0.5">•</span>
                    <span>{inp}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div>
              <span className="text-[11px] font-mono uppercase tracking-wider text-neutral-500 block mb-1">
                Outputs & Artifacts
              </span>
              <ul className="space-y-1">
                {comp.outputs.map((out) => (
                  <li key={out} className="flex items-start gap-2 text-xs font-sans text-neutral-700 dark:text-neutral-300">
                    <span className="text-neutral-400 mt-0.5">•</span>
                    <span>{out}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div>
              <span className="text-[11px] font-mono uppercase tracking-wider text-neutral-500 block mb-1">
                Core Algorithmic Primitives
              </span>
              <div className="flex flex-wrap gap-1.5">
                {comp.algorithms.map((algo) => (
                  <span
                    key={algo}
                    className="text-[11px] font-mono px-2 py-0.5 bg-neutral-100 dark:bg-neutral-800 border border-neutral-200 dark:border-neutral-700 text-neutral-700 dark:text-neutral-300"
                  >
                    {algo}
                  </span>
                ))}
              </div>
            </div>

            <div className="p-3 border-l-2 border-neutral-500 dark:border-neutral-400 bg-neutral-100/50 dark:bg-neutral-900/30 text-xs font-sans text-neutral-600 dark:text-neutral-400">
              <span className="font-mono text-[10px] uppercase tracking-wider text-neutral-700 dark:text-neutral-300 block mb-0.5 font-semibold">
                Security & Isolation Role
              </span>
              {comp.securityRole}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
