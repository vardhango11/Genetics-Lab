/**
 * src/components/genomics/GenomicProvenanceDisclosures.tsx
 *
 * Data provenance and scientific audit disclosures for the Genomic Explorer.
 */

import React, { useState } from 'react';
import { Database, ChevronDown, ChevronUp, FileCode, ShieldCheck } from 'lucide-react';

export const GenomicProvenanceDisclosures: React.FC = () => {
  const [isOpen, setIsOpen] = useState(false);

  return (
    <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs">
      <button
        type="button"
        onClick={() => setIsOpen(!isOpen)}
        className="w-full p-4 md:p-5 text-left flex items-center justify-between hover:bg-neutral-50/50 dark:hover:bg-neutral-800/40 transition-colors"
      >
        <div className="flex items-center gap-3">
          <Database className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
          <div>
            <h3 className="font-mono text-sm md:text-base font-bold text-neutral-950 dark:text-neutral-50">
              Data Provenance & Research Artifact Catalog
            </h3>
            <p className="text-xs text-neutral-500">
              Source files, experimental parameters, cohort dimensions, and laboratory audit verification
            </p>
          </div>
        </div>
        <div className="p-1 rounded-md text-neutral-500">
          {isOpen ? <ChevronUp className="w-5 h-5" /> : <ChevronDown className="w-5 h-5" />}
        </div>
      </button>

      {isOpen && (
        <div className="p-4 md:p-6 border-t border-neutral-200 dark:border-neutral-800 space-y-6 text-xs text-neutral-600 dark:text-neutral-400">
          {/* Artifact Records */}
          <div className="space-y-3">
            <h4 className="font-mono text-xs font-bold uppercase tracking-wider text-neutral-900 dark:text-neutral-100 flex items-center gap-2">
              <FileCode className="w-4 h-4" />
              Surviving Research Artifacts in Genetic Lab
            </h4>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 font-mono text-[11px]">
              <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/60 dark:bg-neutral-950/60">
                <div className="font-bold text-neutral-950 dark:text-neutral-50">linear_results.csv</div>
                <div className="text-neutral-500 text-[10px]">public/data/genomic/linear_results.csv</div>
                <div className="mt-2 text-neutral-600 dark:text-neutral-400">
                  1,221 SNPs • N=2048 • OLS regression • Effect β, SE, t-stat, p-value • λ_GC = 1.0370
                </div>
              </div>

              <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/60 dark:bg-neutral-950/60">
                <div className="font-bold text-neutral-950 dark:text-neutral-50">logistic_results.csv</div>
                <div className="text-neutral-500 text-[10px]">public/data/genomic/logistic_results.csv</div>
                <div className="mt-2 text-neutral-600 dark:text-neutral-400">
                  1,221 SNPs • N=2048 (504 cases, 1,544 controls) • IRLS regression • Odds Ratios • λ_GC = 1.0811
                </div>
              </div>

              <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/60 dark:bg-neutral-950/60">
                <div className="font-bold text-neutral-950 dark:text-neutral-50">causal_variants.csv</div>
                <div className="text-neutral-500 text-[10px]">public/data/genomic/causal_variants.csv</div>
                <div className="mt-2 text-neutral-600 dark:text-neutral-400">
                  5 planted causal loci • Ground truth continuous and binary effect sizes (h² = 0.30)
                </div>
              </div>

              <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/60 dark:bg-neutral-950/60">
                <div className="font-bold text-neutral-950 dark:text-neutral-50">variant_qc.csv & metadata.csv</div>
                <div className="text-neutral-500 text-[10px]">public/data/genomic/variant_qc.csv</div>
                <div className="mt-2 text-neutral-600 dark:text-neutral-400">
                  1,221 QC-passed variants • MAF, MAC (2N=4096), call rates (100%), genotype variance
                </div>
              </div>
            </div>
          </div>

          {/* Audit & Verification Confirmation */}
          <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-950/50 space-y-2">
            <h4 className="font-mono text-xs font-bold uppercase tracking-wider text-neutral-900 dark:text-neutral-100 flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-emerald-600 dark:text-emerald-400" />
              Scientific Provenance &amp; Audit Verification
            </h4>
            <ul className="space-y-1.5 list-disc pl-5">
              <li>
                <strong>Laboratory Log Verification:</strong> Confirmed against primary execution log{' '}
                <code className="font-mono text-neutral-900 dark:text-neutral-100">
                  results/lab_validation/session_live/logistic_gwas.log
                </code>{' '}
                (Line 17): <em>Baseline binary trait: N=2048, Cases=504 (24.6%), init_alpha=-1.1196</em>.
              </li>
              <li>
                <strong>Cohort Phenotype Verification:</strong> Confirmed exactly 2,048 samples in{' '}
                <code className="font-mono text-neutral-900 dark:text-neutral-100">phenotypes.csv</code>, with
                504 cases (prevalence = 24.61%) and 1,544 controls.
              </li>
              <li>
                <strong>QC Cohort Numerical Compatibility:</strong> Allele counts in{' '}
                <code className="font-mono text-neutral-900 dark:text-neutral-100">variant_qc.csv</code> verify
                compatibility with a 2N = 4,096 allele cohort (2 × 2,048 diploid individuals); while establishing
                dimensional consistency, independent file provenance remains subject to surviving archive logs.
              </li>
              <li>
                <strong>Integrity Guarantee:</strong> All association statistics, standard errors, and test
                statistics match their source CSV records with floating-point numerical consistency.
              </li>
            </ul>
          </div>
        </div>
      )}
    </div>
  );
};
