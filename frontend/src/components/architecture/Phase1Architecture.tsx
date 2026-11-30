/**
 * src/components/architecture/Phase1Architecture.tsx
 *
 * Phase 1 implemented architecture: GPU-accelerated privacy-aware GWAS
 * using conventional CUDA execution + AES-128-GCM storage encryption.
 */
import React from 'react';
import { LimitationNote } from '@/components/scientific/LimitationNote';
import { PipelineWalkthrough } from './PipelineWalkthrough';

function Box({
  label,
  sublabel,
  variant = 'default',
}: {
  label: string;
  sublabel?: string;
  variant?: 'default' | 'gpu' | 'crypto' | 'data' | 'proposed';
}) {
  const styles = {
    default: 'border-neutral-400 dark:border-neutral-600 bg-neutral-50 dark:bg-neutral-900/60',
    gpu: 'border-neutral-800 dark:border-neutral-200 bg-neutral-800 dark:bg-neutral-100 text-neutral-100 dark:text-neutral-900',
    crypto: 'border-neutral-600 dark:border-neutral-400 bg-neutral-100 dark:bg-neutral-800/60',
    data: 'border-neutral-300 dark:border-neutral-700 bg-neutral-100/80 dark:bg-neutral-900/40',
    proposed: 'border-dashed border-neutral-400 dark:border-neutral-600 bg-transparent opacity-60',
  };
  return (
    <div className={`border px-3 py-2 ${styles[variant]}`}>
      <div
        className={`text-[11px] font-mono font-semibold uppercase tracking-wider ${variant === 'gpu' ? '' : 'text-neutral-800 dark:text-neutral-200'}`}
      >
        {label}
      </div>
      {sublabel && (
        <div
          className={`text-[10px] font-sans mt-0.5 ${variant === 'gpu' ? 'text-neutral-400 dark:text-neutral-600' : 'text-neutral-500'}`}
        >
          {sublabel}
        </div>
      )}
    </div>
  );
}

export function Phase1Architecture(): React.JSX.Element {
  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="space-y-1">
        <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
          Implemented Architecture
        </div>
        <h3 className="text-base font-light text-neutral-900 dark:text-neutral-100">
          Phase 1: GPU-Accelerated Privacy-Aware GWAS
        </h3>
        <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans leading-relaxed max-w-2xl">
          Phase 1 bridges the GPU throughput advantage with cryptographic data-at-rest protection.
          Genomic datasets are AES-128-GCM encrypted before storage, decrypted exclusively by an
          authorized host-side process, and then processed by CUDA kernels running on the NVIDIA RTX 2000 Ada GPU.
          The GPU processes plaintext in VRAM after authorized decryption — no hardware enclave TEE is claimed.
        </p>
      </div>

      {/* Architecture Diagram */}
      <div className="border border-neutral-200 dark:border-neutral-800 p-4 space-y-3 bg-neutral-50/50 dark:bg-neutral-950/50">
        <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500 mb-3">
          System Architecture — Phase 1
        </div>

        {/* Input */}
        <div className="grid grid-cols-2 gap-2">
          <Box label="Synthetic Genotype Generator" sublabel="N×M float32 variant-major layout" variant="data" />
          <Box label="Phenotypes & Covariates" sublabel="Continuous / binary phenotypes, K=3 covariates" variant="data" />
        </div>

        <div className="flex justify-center">
          <div className="flex flex-col items-center">
            <div className="w-px h-3 bg-neutral-400 dark:bg-neutral-600" />
            <span className="text-[9px] font-mono text-neutral-400">QC Filter</span>
            <div className="w-px h-3 bg-neutral-400 dark:bg-neutral-600" />
            <div className="text-neutral-400 dark:text-neutral-600 text-[10px]">▼</div>
          </div>
        </div>

        {/* Host orchestration layer */}
        <div className="border border-neutral-300 dark:border-neutral-700 p-3 space-y-2">
          <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500">
            Host Orchestration Plane (Python 3.11+)
          </div>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
            <Box label="Preprocessing & QC" sublabel="call-rate, MAF, imputation" variant="crypto" />
            <Box label="AES-128-GCM Encrypt" sublabel=".gwasenc container format" variant="crypto" />
            <Box label="AES-128-GCM Decrypt" sublabel="auth verify before plaintext" variant="crypto" />
            <Box label="Binary Staging" sublabel="GPU interchange format" variant="crypto" />
          </div>
        </div>

        <div className="flex justify-center">
          <div className="flex flex-col items-center">
            <div className="w-px h-3 bg-neutral-400 dark:bg-neutral-600" />
            <span className="text-[9px] font-mono text-neutral-400">PCIe Gen4 ×8</span>
            <div className="w-px h-3 bg-neutral-400 dark:bg-neutral-600" />
            <div className="text-neutral-400 dark:text-neutral-600 text-[10px]">▼</div>
          </div>
        </div>

        {/* GPU Compute Layer */}
        <div className="border-2 border-neutral-800 dark:border-neutral-200 p-3 space-y-2">
          <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-800 dark:text-neutral-200 font-semibold">
            ■ GPU Statistical Acceleration Engine (C++17 / CUDA 13.3 / sm_89)
          </div>
          <div className="grid grid-cols-2 gap-2">
            <Box label="Linear GWAS Kernel" sublabel="FWL theorem, QR projection, OLS per-SNP" variant="gpu" />
            <Box label="Logistic GWAS Kernel" sublabel="IRLS Newton-Raphson, Cholesky SE" variant="gpu" />
          </div>
          <div className="grid grid-cols-3 gap-2">
            <Box label="cuSOLVER QR" sublabel="Double-precision covariate proj." variant="gpu" />
            <Box label="Warp Shuffle Reduction" sublabel="sm_89 __shfl_down primitives" variant="gpu" />
            <Box label="VRAM Chunk Manager" sublabel="512-SNP chunks, 16 GB GDDR6" variant="gpu" />
          </div>
          <div className="text-[10px] font-sans text-neutral-500 italic">
            Hardware: NVIDIA RTX 2000 Ada Generation — 16,380 MiB GDDR6 ECC, sm_89, CUDA 13.3
          </div>
        </div>

        <div className="flex justify-center">
          <div className="flex flex-col items-center">
            <div className="w-px h-3 bg-neutral-400 dark:bg-neutral-600" />
            <span className="text-[9px] font-mono text-neutral-400">Results CSV</span>
            <div className="w-px h-3 bg-neutral-400 dark:bg-neutral-600" />
            <div className="text-neutral-400 dark:text-neutral-600 text-[10px]">▼</div>
          </div>
        </div>

        {/* Validation & output */}
        <div className="grid grid-cols-2 gap-2">
          <Box label="Numerical Validation" sublabel="Statsmodels CPU reference, 50 SNPs" variant="data" />
          <Box label="Benchmarks & Plots" sublabel="4-tier wall-clock & GPU kernel timing" variant="data" />
        </div>
      </div>

      {/* Pipeline Walkthrough */}
      <div className="space-y-3">
        <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
          Interactive Pipeline Walkthrough
        </div>
        <PipelineWalkthrough />
      </div>

      <LimitationNote title="Privacy Model Boundary">
        Phase 1 provides cryptographic data-at-rest protection via AES-128-GCM. The GPU processes
        plaintext genotypes in VRAM after authorized host-side decryption. This is not equivalent to
        hardware-backed confidential computing (TEE). No Intel SGX, AMD SEV, or NVIDIA Hopper
        Confidential Computing is implemented in Phase 1.
      </LimitationNote>
    </div>
  );
}
