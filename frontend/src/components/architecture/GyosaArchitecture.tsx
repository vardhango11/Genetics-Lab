/**
 * src/components/architecture/GyosaArchitecture.tsx
 *
 * Gyosa reference architecture diagram (Brito, Ferreira, Paulo — IEEE JBHI Vol.30 No.2 Feb 2026).
 * Intel SGX CPU enclaves + Apache Spark + Glow distributed genomic GWAS.
 */
import React from 'react';
import { ExternalLink } from 'lucide-react';
import { LimitationNote } from '@/components/scientific/LimitationNote';

function ArchNode({
  label,
  sublabel,
  variant = 'default',
}: {
  label: string;
  sublabel?: string;
  variant?: 'default' | 'enclave' | 'proposed' | 'data';
}) {
  const styles = {
    default: 'border-neutral-400 dark:border-neutral-600 bg-neutral-50 dark:bg-neutral-900',
    enclave:
      'border-neutral-800 dark:border-neutral-200 bg-neutral-800 dark:bg-neutral-100 text-neutral-100 dark:text-neutral-900',
    proposed: 'border-dashed border-neutral-400 dark:border-neutral-600 bg-transparent',
    data: 'border-neutral-300 dark:border-neutral-700 bg-neutral-100/80 dark:bg-neutral-900/60',
  };
  return (
    <div
      className={`border px-3 py-2 text-center rounded-none ${styles[variant]}`}
    >
      <div
        className={`text-[11px] font-mono font-semibold uppercase tracking-wider ${variant === 'enclave' ? '' : 'text-neutral-800 dark:text-neutral-200'}`}
      >
        {label}
      </div>
      {sublabel && (
        <div
          className={`text-[10px] font-sans mt-0.5 ${variant === 'enclave' ? 'text-neutral-400 dark:text-neutral-500' : 'text-neutral-500'}`}
        >
          {sublabel}
        </div>
      )}
    </div>
  );
}

function Arrow({ label }: { label?: string }) {
  return (
    <div className="flex flex-col items-center">
      <div className="w-px h-4 bg-neutral-400 dark:bg-neutral-600" />
      {label && (
        <div className="text-[10px] font-mono text-neutral-500 px-1">{label}</div>
      )}
      <div className="w-px h-2 bg-neutral-400 dark:bg-neutral-600" />
      <div className="text-neutral-400 dark:text-neutral-600 text-xs">▼</div>
    </div>
  );
}

export function GyosaArchitecture(): React.JSX.Element {
  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="space-y-1">
        <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
          Reference Architecture
        </div>
        <h3 className="text-base font-light text-neutral-900 dark:text-neutral-100">
          Gyosa: SGX-Enclave Distributed GWAS Reference
        </h3>
        <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans leading-relaxed max-w-2xl">
          The Gyosa prototype evaluated by Cláudia V. Brito, Pedro G. Ferreira, and João T. Paulo
          (&ldquo;Exploiting Trusted Execution Environments and Distributed Computation for Genomic Association Tests,&rdquo;
          <em>IEEE JBHI</em> Vol.&nbsp;30 No.&nbsp;2, Feb&nbsp;2026) implements privacy-preserving GWAS using
          Intel SGX CPU Trusted Execution Environments, Apache Spark distributed orchestration, and the Glow genomics library.
          It provides hardware-backed memory encryption with remote attestation across distributed worker nodes.
        </p>
        <a
          href="https://doi.org/10.1109/JBHI.2025.3562364"
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1 text-[11px] font-mono text-neutral-500 hover:text-neutral-800 dark:hover:text-neutral-200 transition-colors"
        >
          <ExternalLink className="w-3 h-3" />
          DOI: 10.1109/JBHI.2025.3562364
        </a>
      </div>

      {/* Architecture Diagram */}
      <div className="border border-neutral-200 dark:border-neutral-800 p-4 space-y-3 bg-neutral-50/50 dark:bg-neutral-950/50">
        <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500 mb-3">
          System Data Flow
        </div>

        {/* Distributed Genomic Data Sources */}
        <div className="grid grid-cols-3 gap-2">
          <ArchNode label="Genomic Site A" sublabel="Encrypted genotypes" variant="data" />
          <ArchNode label="Genomic Site B" sublabel="Encrypted phenotypes" variant="data" />
          <ArchNode label="Genomic Site C" sublabel="Distributed cohort" variant="data" />
        </div>

        <Arrow label="TLS / mTLS" />

        {/* Apache Spark Layer */}
        <div className="border border-neutral-300 dark:border-neutral-700 p-3 space-y-2">
          <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500">
            Apache Spark Cluster (Distributed Orchestration)
          </div>
          <div className="grid grid-cols-3 gap-2">
            <ArchNode label="Spark Master" sublabel="Job scheduling" />
            <ArchNode label="Glow Library" sublabel="Genomics UDFs" />
            <ArchNode label="Spark Workers" sublabel="Data partitioning" />
          </div>
        </div>

        <Arrow label="Encrypted RDD partitions" />

        {/* SGX Enclave Layer */}
        <div className="border-2 border-neutral-800 dark:border-neutral-200 p-3 space-y-2">
          <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-800 dark:text-neutral-200 font-semibold">
            ■ Intel SGX Trusted Execution Environment (Hardware Enclave)
          </div>
          <div className="grid grid-cols-2 gap-2">
            <ArchNode label="Memory Encryption" sublabel="EPC hardware isolation" variant="enclave" />
            <ArchNode label="Remote Attestation" sublabel="EPID / DCAP verify" variant="enclave" />
            <ArchNode label="Linear GWAS (CPU)" sublabel="OLS within enclave" variant="enclave" />
            <ArchNode label="Logistic GWAS (CPU)" sublabel="IRLS within enclave" variant="enclave" />
          </div>
          <div className="text-[10px] font-sans text-neutral-500 italic mt-1">
            Limitation: SGX EPC page cache (~128–512 MiB) constrains working set; paging bottleneck for large cohorts.
          </div>
        </div>

        <Arrow label="Aggregated statistics" />

        {/* Output */}
        <ArchNode
          label="GWAS Results"
          sublabel="Per-SNP β, SE, p-value — Privacy-preserving aggregated output"
          variant="data"
        />
      </div>

      {/* Key Properties Table */}
      <div className="space-y-2">
        <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
          Key Properties
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs font-sans border-collapse">
            <thead>
              <tr className="border-b border-neutral-200 dark:border-neutral-800">
                <th className="text-left py-2 pr-4 font-mono text-[11px] uppercase tracking-wider text-neutral-500 w-1/3">
                  Dimension
                </th>
                <th className="text-left py-2 font-mono text-[11px] uppercase tracking-wider text-neutral-500">
                  Gyosa Specification
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-100 dark:divide-neutral-900">
              {[
                ['Compute Hardware', 'CPU-only (Intel SGX enclaves)'],
                ['Privacy Mechanism', 'Hardware TEE — cryptographic memory isolation'],
                ['Attestation', 'Intel EPID / DCAP remote attestation'],
                ['Distributed Framework', 'Apache Spark + Glow genomics library'],
                ['Memory Constraint', 'SGX EPC (~128–512 MiB) — paging bottleneck at scale'],
                ['Scalability', 'Horizontal across distributed nodes; EPC-limited per node'],
                ['Throughput', 'CPU-bound; no GPU parallelism in Phase 1 SGX'],
                ['Publication', 'IEEE JBHI Vol.30 No.2 Feb 2026 (DOI 10.1109/JBHI.2025.3562364)'],
              ].map(([dim, spec]) => (
                <tr key={dim}>
                  <td className="py-2 pr-4 text-neutral-600 dark:text-neutral-400 font-mono text-[11px]">
                    {dim}
                  </td>
                  <td className="py-2 text-neutral-800 dark:text-neutral-200 text-xs">{spec}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <LimitationNote title="Reference vs. Implementation">
        This diagram represents the Gyosa architecture as described in the referenced publication. This project&apos;s Phase 1
        prototype deliberately does not implement SGX enclaves; instead, it evaluates GPU-based computation with
        cryptographic storage protection as an alternative high-throughput approach.
      </LimitationNote>
    </div>
  );
}
