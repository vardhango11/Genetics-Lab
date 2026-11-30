/**
 * src/components/architecture/Phase2Architecture.tsx
 *
 * Proposed Phase 2 architecture (not implemented).
 * Distributed multi-node GPU GWAS with hardware TEE integration.
 * All proposed components are clearly marked with dashed borders.
 */
import React from 'react';
import { LimitationNote } from '@/components/scientific/LimitationNote';

function ProposedBox({ label, sublabel }: { label: string; sublabel?: string }) {
  return (
    <div className="border border-dashed border-neutral-400 dark:border-neutral-600 px-3 py-2 opacity-70">
      <div className="text-[11px] font-mono font-semibold uppercase tracking-wider text-neutral-600 dark:text-neutral-400">
        {label}
      </div>
      {sublabel && (
        <div className="text-[10px] font-sans mt-0.5 text-neutral-500">
          {sublabel}
        </div>
      )}
    </div>
  );
}

function ImplementedBox({ label, sublabel }: { label: string; sublabel?: string }) {
  return (
    <div className="border border-solid border-neutral-400 dark:border-neutral-600 px-3 py-2 bg-neutral-50 dark:bg-neutral-900/60">
      <div className="text-[11px] font-mono font-semibold uppercase tracking-wider text-neutral-800 dark:text-neutral-200">
        {label}
      </div>
      {sublabel && (
        <div className="text-[10px] font-sans mt-0.5 text-neutral-500">
          {sublabel}
        </div>
      )}
    </div>
  );
}

export function Phase2Architecture(): React.JSX.Element {
  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="space-y-1">
        <div className="flex items-center gap-2">
          <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
            Proposed Architecture
          </div>
          <span className="text-[10px] font-mono border border-dashed border-neutral-400 dark:border-neutral-600 px-2 py-0.5 text-neutral-500">
            NOT IMPLEMENTED
          </span>
        </div>
        <h3 className="text-base font-light text-neutral-900 dark:text-neutral-100">
          Phase 2: Distributed GPU GWAS with Hardware TEE
        </h3>
        <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans leading-relaxed max-w-2xl">
          Phase 2 is a proposed research direction extending Phase 1 toward distributed multi-site
          GWAS with hardware-backed confidential computing. No Phase 2 components are implemented.
          Dashed borders indicate proposed, unimplemented elements. Solid borders indicate components
          carried forward from Phase 1.
        </p>
      </div>

      {/* Legend */}
      <div className="flex gap-4">
        <div className="flex items-center gap-2">
          <div className="w-6 h-3 border-2 border-solid border-neutral-600 dark:border-neutral-400" />
          <span className="text-[11px] font-mono text-neutral-600 dark:text-neutral-400">Phase 1 (Implemented)</span>
        </div>
        <div className="flex items-center gap-2">
          <div className="w-6 h-3 border-2 border-dashed border-neutral-400 dark:border-neutral-600 opacity-70" />
          <span className="text-[11px] font-mono text-neutral-500">Phase 2 (Proposed)</span>
        </div>
      </div>

      {/* Architecture Diagram */}
      <div className="border border-dashed border-neutral-300 dark:border-neutral-700 p-4 space-y-4 opacity-90">
        <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500">
          Proposed Phase 2 System Architecture
        </div>

        {/* Distributed Sites */}
        <div className="space-y-1">
          <div className="text-[10px] font-mono text-neutral-400 uppercase tracking-wider">
            Distributed Research Sites (Proposed)
          </div>
          <div className="grid grid-cols-3 gap-2">
            <ProposedBox label="Genomic Site A" sublabel="Encrypted cohort, mTLS" />
            <ProposedBox label="Genomic Site B" sublabel="Encrypted cohort, mTLS" />
            <ProposedBox label="Genomic Site N" sublabel="Federated participant" />
          </div>
        </div>

        <div className="flex justify-center text-neutral-300 dark:text-neutral-700 text-xs">▼ Secure Network ▼</div>

        {/* Coordinator node */}
        <div className="border border-dashed border-neutral-400 dark:border-neutral-600 p-3 space-y-2">
          <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500">
            Distributed Coordinator (Proposed)
          </div>
          <div className="grid grid-cols-2 gap-2">
            <ProposedBox label="Federated Aggregation" sublabel="Gradient / statistic merging" />
            <ProposedBox label="Remote Attestation" sublabel="Hardware enclave verification" />
          </div>
        </div>

        <div className="flex justify-center text-neutral-300 dark:text-neutral-700 text-xs">▼ Attested Channel ▼</div>

        {/* GPU Nodes with TEE */}
        <div className="border border-dashed border-neutral-400 dark:border-neutral-600 p-3 space-y-3">
          <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500">
            GPU Compute Nodes with Confidential Computing (Proposed)
          </div>
          <div className="grid grid-cols-2 gap-3">
            {/* Node 1 */}
            <div className="border border-dashed border-neutral-400 dark:border-neutral-600 p-2 space-y-1.5">
              <div className="text-[10px] font-mono text-neutral-500 uppercase tracking-wider">GPU Node 1 (Proposed)</div>
              <ProposedBox label="Hopper H100/H200 GPU" sublabel="NVIDIA Confidential Computing" />
              <ProposedBox label="Hardware TEE" sublabel="VRAM memory encryption" />
            </div>
            {/* Node 2 */}
            <div className="border border-dashed border-neutral-400 dark:border-neutral-600 p-2 space-y-1.5">
              <div className="text-[10px] font-mono text-neutral-500 uppercase tracking-wider">GPU Node 2 (Proposed)</div>
              <ProposedBox label="Hopper H100/H200 GPU" sublabel="NVIDIA Confidential Computing" />
              <ProposedBox label="Hardware TEE" sublabel="VRAM memory encryption" />
            </div>
          </div>
        </div>

        <div className="flex justify-center text-neutral-300 dark:text-neutral-700 text-xs">▼ Phase 1 carryover ▼</div>

        {/* Phase 1 carryover */}
        <div className="border border-solid border-neutral-300 dark:border-neutral-700 p-3 space-y-2">
          <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-600 dark:text-neutral-400">
            Phase 1 Components (Carried Forward)
          </div>
          <div className="grid grid-cols-3 gap-2">
            <ImplementedBox label="AES-128-GCM" sublabel="Data at rest encryption" />
            <ImplementedBox label="Linear GWAS" sublabel="FWL + OLS CUDA kernel" />
            <ImplementedBox label="Logistic GWAS" sublabel="IRLS Newton-Raphson kernel" />
          </div>
        </div>
      </div>

      {/* Comparison table */}
      <div className="space-y-2">
        <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
          Phase 1 vs Phase 2 Comparison
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs font-sans border-collapse">
            <thead>
              <tr className="border-b border-neutral-200 dark:border-neutral-800">
                <th className="text-left py-2 pr-4 font-mono text-[11px] uppercase tracking-wider text-neutral-500 w-1/4">
                  Dimension
                </th>
                <th className="text-left py-2 pr-4 font-mono text-[11px] uppercase tracking-wider text-neutral-500 w-1/3">
                  Phase 1 (Implemented)
                </th>
                <th className="text-left py-2 font-mono text-[11px] uppercase tracking-wider text-neutral-400 w-1/3">
                  Phase 2 (Proposed)
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-100 dark:divide-neutral-900">
              {[
                ['Deployment', 'Single-node workstation', 'Multi-node distributed cluster'],
                ['GPU Hardware', 'RTX 2000 Ada (sm_89)', 'Hopper H100/H200 (Confidential Computing)'],
                ['Privacy Mechanism', 'AES-128-GCM at rest', 'Hardware TEE + at-rest encryption'],
                ['Network', 'No distributed networking', 'Federated mTLS across sites'],
                ['Attestation', 'None', 'Remote attestation (DCAP/EPID)'],
                ['Cohort Scale', 'N=2,048 synthetic samples', 'Multi-site federated (N=10k–100k+)'],
                ['Status', '✓ Implemented and benchmarked', '◌ Proposed — not implemented'],
              ].map(([dim, p1, p2]) => (
                <tr key={dim}>
                  <td className="py-2 pr-4 text-neutral-600 dark:text-neutral-400 font-mono text-[11px]">{dim}</td>
                  <td className="py-2 pr-4 text-neutral-800 dark:text-neutral-200 text-xs">{p1}</td>
                  <td className="py-2 text-neutral-500 text-xs italic">{p2}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <LimitationNote title="Proposed Architecture — Not Implemented">
        Phase 2 represents a proposed research direction and has not been implemented. No distributed
        networking, federated GWAS aggregation, or NVIDIA Confidential Computing GPU features are
        present in this prototype. All Phase 2 elements above are marked with dashed borders to
        distinguish them from the implemented Phase 1 system.
      </LimitationNote>
    </div>
  );
}
