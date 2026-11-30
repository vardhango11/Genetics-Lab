/**
 * src/pages/AboutPage.tsx
 *
 * Route: /about
 * Academic background, motivation, and research foundation
 * for the Genetic Lab research platform.
 */
import React from 'react';
import {
  PageContainer,
  PageHeader,
  ResponsiveGrid,
} from '@/components/layout/Primitives';
import { MetricCard } from '@/components/scientific/MetricCard';
import { LimitationNote } from '@/components/scientific/LimitationNote';
import { Badge } from '@/components/ui/Badge';
import { Link } from '@/lib/router/Router';
import { ExternalLink, Shield, Cpu, Activity, ArrowRight } from 'lucide-react';

export function AboutPage(): React.JSX.Element {
  return (
    <PageContainer>
      {/* 1. Page Header */}
      <PageHeader
        category="Research Narrative & Context"
        title="About the Project & Research Team"
        description="Exploring the intersection of high-throughput genomics, GPU acceleration, and confidential computing for privacy-preserving Genome-Wide Association Studies."
      />

      {/* 2. Executive Metrics Ribbon */}
      <ResponsiveGrid cols={4}>
        <MetricCard
          label="Research Focus"
          value="Genomics / ML"
          caption="Statistical Genetics & Accelerated Compute"
          classification="metadata"
        />
        <MetricCard
          label="Target Architecture"
          value="Ada Lovelace"
          caption="NVIDIA RTX 2000 Ada • sm_89 • CUDA 13.0"
          classification="metadata"
        />
        <MetricCard
          label="Numerical Concordance"
          value="100% (200/200)"
          caption="Statsmodels CPU reference verified"
          classification="measured"
        />
        <MetricCard
          label="Cryptographic Suite"
          value="AES-128-GCM"
          caption="Authenticated data-at-rest protection"
          classification="metadata"
        />
      </ResponsiveGrid>

      {/* 3. Editorial Hero: The Three Core Genomic Challenges */}
      <div className="border border-neutral-200 dark:border-neutral-800 p-6 bg-white dark:bg-neutral-900 shadow-sm space-y-5">
        <div className="space-y-1">
          <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
            Research Motivation
          </div>
          <h2 className="text-xl font-light text-neutral-900 dark:text-neutral-100 font-sans">
            The Trilemma of Modern Computational Genomics
          </h2>
          <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans leading-relaxed max-w-3xl">
            Genome-Wide Association Studies (GWAS) interrogate millions of single-nucleotide polymorphisms
            (SNPs) across diverse populations to uncover genetic loci associated with human disease.
            Scaling these analyses creates three competing scientific challenges:
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="p-4 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-950/40 space-y-2">
            <div className="flex items-center gap-2">
              <Cpu className="w-4 h-4 text-neutral-700 dark:text-neutral-300" />
              <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-neutral-900 dark:text-neutral-100">
                1. Computational Scale
              </h3>
            </div>
            <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans leading-relaxed">
              Evaluating millions of variants across tens of thousands of individuals requires solving
              millions of linear regressions or iterative nonlinear logistic models (IRLS / Newton-Raphson),
              demanding massive parallel floating-point throughput.
            </p>
          </div>

          <div className="p-4 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-950/40 space-y-2">
            <div className="flex items-center gap-2">
              <Shield className="w-4 h-4 text-neutral-700 dark:text-neutral-300" />
              <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-neutral-900 dark:text-neutral-100">
                2. Privacy & Governance
              </h3>
            </div>
            <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans leading-relaxed">
              Genomic sequences and medical phenotypes constitute uniquely identifying, permanent,
              and familial personal data governed by strict compliance mandates (GDPR, HIPAA). Data cannot
              be shared in plaintext across untrusted research clouds.
            </p>
          </div>

          <div className="p-4 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-950/40 space-y-2">
            <div className="flex items-center gap-2">
              <Activity className="w-4 h-4 text-neutral-700 dark:text-neutral-300" />
              <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-neutral-900 dark:text-neutral-100">
                3. Trust vs. Performance
              </h3>
            </div>
            <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans leading-relaxed">
              Prior confidential computing prototypes rely on CPU secure enclaves (e.g., Intel SGX),
              which suffer from acute memory paging bottlenecks (EPC page fault overheads) and lack
              the thousands of SIMD cores required for massive regression scanning.
            </p>
          </div>
        </div>
      </div>

      {/* 4. What is GWAS? Visual Model */}
      <div className="border border-neutral-200 dark:border-neutral-800 p-6 bg-white dark:bg-neutral-900 shadow-sm space-y-4">
        <div className="space-y-1">
          <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
            Domain Foundations
          </div>
          <h3 className="text-base font-light text-neutral-900 dark:text-neutral-100 font-sans">
            What is a Genome-Wide Association Study (GWAS)?
          </h3>
          <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans leading-relaxed max-w-3xl">
            A GWAS scans the entire genome to find statistical correlations between genetic variants (alleles)
            and a specific phenotypic trait (such as lipid levels, height, or disease status).
          </p>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-5 gap-2 text-center text-xs font-sans">
          <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950/60">
            <div className="text-[10px] font-mono uppercase tracking-wider text-neutral-500 mb-1">Step 1</div>
            <div className="font-mono font-semibold text-neutral-900 dark:text-neutral-100">Cohort Sampling</div>
            <div className="text-[11px] text-neutral-500 mt-1">N individuals with clinical traits & covariates</div>
          </div>
          <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950/60">
            <div className="text-[10px] font-mono uppercase tracking-wider text-neutral-500 mb-1">Step 2</div>
            <div className="font-mono font-semibold text-neutral-900 dark:text-neutral-100">Genotyping & QC</div>
            <div className="text-[11px] text-neutral-500 mt-1">M variants (0, 1, 2 dosages), MAF & call-rate filters</div>
          </div>
          <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950/60">
            <div className="text-[10px] font-mono uppercase tracking-wider text-neutral-500 mb-1">Step 3</div>
            <div className="font-mono font-semibold text-neutral-900 dark:text-neutral-100">Statistical Models</div>
            <div className="text-[11px] text-neutral-500 mt-1">FWL Linear OLS or Newton-Raphson Logistic IRLS</div>
          </div>
          <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950/60">
            <div className="text-[10px] font-mono uppercase tracking-wider text-neutral-500 mb-1">Step 4</div>
            <div className="font-mono font-semibold text-neutral-900 dark:text-neutral-100">Significance Tests</div>
            <div className="text-[11px] text-neutral-500 mt-1">Per-SNP β, SE, p-values against α = 5×10⁻⁸</div>
          </div>
          <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950/60">
            <div className="text-[10px] font-mono uppercase tracking-wider text-neutral-500 mb-1">Step 5</div>
            <div className="font-mono font-semibold text-neutral-900 dark:text-neutral-100">Discovery Plots</div>
            <div className="text-[11px] text-neutral-500 mt-1">Manhattan landscapes & Q-Q calibration (λ_GC)</div>
          </div>
        </div>
      </div>

      {/* 5. Research Objectives: Implemented vs Proposed */}
      <div className="border border-neutral-200 dark:border-neutral-800 p-6 bg-white dark:bg-neutral-900 shadow-sm space-y-4">
        <div className="space-y-1">
          <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
            Project Scope
          </div>
          <h3 className="text-base font-light text-neutral-900 dark:text-neutral-100 font-sans">
            Research Objectives & Milestone Classification
          </h3>
          <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans leading-relaxed">
            The project distinguishes between Phase 1 deliverables (fully implemented and validated on workstation GPU)
            and Phase 2 research extensions (proposed architectural blueprints).
          </p>
        </div>

        <div className="space-y-2">
          {[
            {
              title: 'Objective 1: High-Throughput Native CUDA GWAS Engine',
              desc: 'Develop high-performance sm_89 CUDA kernels for both linear (continuous) and logistic (case-control) regression with full covariate adjustment.',
              status: 'implemented',
            },
            {
              title: 'Objective 2: Double-Precision Mathematical Equivalence',
              desc: 'Ensure GPU floating-point outputs achieve near-machine-precision concordance with Statsmodels CPU reference models.',
              status: 'implemented',
            },
            {
              title: 'Objective 3: Authenticated Cryptographic Storage at Rest',
              desc: 'Design and benchmark a chunk-streaming AES-128-GCM container format (.gwasenc) binding dataset ID and file roles via AAD.',
              status: 'implemented',
            },
            {
              title: 'Objective 4: GPU Memory-Aware Streaming Planner',
              desc: 'Implement chunk-based streaming execution (512 SNPs/chunk) enabling arbitrary workload scaling up to 50 GB cohorts within 16 GB VRAM.',
              status: 'implemented',
            },
            {
              title: 'Objective 5: Multi-Site Hardware TEE Remote Attestation',
              desc: 'Federated distributed orchestration across multi-party research institutions with NVIDIA Hopper Confidential Computing hardware enclaves.',
              status: 'proposed',
            },
          ].map((item, idx) => (
            <div
              key={idx}
              className="p-3 border border-neutral-200 dark:border-neutral-800 flex flex-col sm:flex-row sm:items-center justify-between gap-2"
            >
              <div className="space-y-0.5">
                <div className="text-xs font-mono font-semibold text-neutral-900 dark:text-neutral-100">
                  {item.title}
                </div>
                <div className="text-xs text-neutral-600 dark:text-neutral-400 font-sans">
                  {item.desc}
                </div>
              </div>
              <div className="shrink-0">
                {item.status === 'implemented' ? (
                  <Badge variant="default">Phase 1 Implemented</Badge>
                ) : (
                  <Badge variant="subtle">Phase 2 Proposed</Badge>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* 6. Research Foundation: Reference Paper */}
      <div className="border border-neutral-200 dark:border-neutral-800 p-6 bg-white dark:bg-neutral-900 shadow-sm space-y-3">
        <div className="flex items-center justify-between">
          <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
            Academic Foundation
          </div>
          <Badge variant="outline">Reference Literature</Badge>
        </div>
        <h3 className="text-base font-light text-neutral-900 dark:text-neutral-100 font-sans">
          Exploiting Trusted Execution Environments and Distributed Computation for Genomic Association Tests
        </h3>
        <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans leading-relaxed">
          Our research builds upon the theoretical problem formulation established by Cláudia V. Brito,
          Pedro G. Ferreira, and João T. Paulo in the <em>IEEE Journal of Biomedical and Health Informatics</em> (JBHI),
          Vol.&nbsp;30, No.&nbsp;2, February 2026. The upstream Gyosa prototype evaluated in their work combined
          Apache Spark, Glow, and Intel SGX CPU secure enclaves for distributed confidential GWAS.
        </p>
        <div className="flex items-center gap-4 pt-1">
          <a
            href="https://doi.org/10.1109/JBHI.2025.3562364"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 text-xs font-mono text-neutral-800 dark:text-neutral-200 hover:underline"
          >
            <span>DOI: 10.1109/JBHI.2025.3562364</span>
            <ExternalLink className="w-3.5 h-3.5 text-neutral-500" />
          </a>
          <span className="text-xs text-neutral-500 font-mono">IEEE JBHI 2026</span>
        </div>
      </div>

      {/* 7. Comparison Table: Gyosa vs Phase 1 vs Phase 2 */}
      <div className="border border-neutral-200 dark:border-neutral-800 p-6 bg-white dark:bg-neutral-900 shadow-sm space-y-4">
        <div className="space-y-1">
          <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
            Architecture Taxonomy
          </div>
          <h3 className="text-base font-light text-neutral-900 dark:text-neutral-100 font-sans">
            Gyosa vs. Phase 1 vs. Phase 2 Comparison Matrix
          </h3>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs font-sans border-collapse">
            <thead>
              <tr className="border-b border-neutral-200 dark:border-neutral-800">
                <th className="text-left py-2 pr-4 font-mono text-[11px] uppercase tracking-wider text-neutral-500 w-1/4">
                  Feature / Capability
                </th>
                <th className="text-left py-2 pr-4 font-mono text-[11px] uppercase tracking-wider text-neutral-500 w-1/4">
                  Gyosa (Reference)
                </th>
                <th className="text-left py-2 pr-4 font-mono text-[11px] uppercase tracking-wider text-neutral-900 dark:text-neutral-100 font-bold w-1/4">
                  Phase 1 (Implemented)
                </th>
                <th className="text-left py-2 font-mono text-[11px] uppercase tracking-wider text-neutral-400 w-1/4">
                  Phase 2 (Proposed)
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-100 dark:divide-neutral-900">
              {[
                ['Compute Architecture', 'Intel CPU Enclaves (SGX)', 'NVIDIA RTX 2000 Ada (sm_89)', 'NVIDIA Hopper H100/H200 GPU'],
                ['Throughput Parallelism', 'Multi-core CPU threads', 'Warp-level GPU SIMD (32/warp)', 'Distributed Multi-GPU Clusters'],
                ['Confidential Computing', 'Hardware TEE (Intel SGX)', 'Storage at Rest (AES-128-GCM)', 'Hardware GPU TEE (Hopper CC)'],
                ['Enclave Memory Bottleneck', 'EPC paging overheads (128–512 MB)', 'None (16 GB GDDR6 direct VRAM)', 'Protected VRAM encryption'],
                ['Network Orchestration', 'Apache Spark + Glow library', 'Single-Node Host Orchestrator', 'Federated Multi-Site Orchestration'],
                ['Numerical Precision', 'Double precision CPU', 'Float32 input → Float64 accum.', 'FP64 Tensor / Double precision'],
                ['Current Project Status', 'Academic Reference Paper', '✓ Fully Implemented & Benchmarked', '◌ Proposed Future Roadmap'],
              ].map(([feature, gyosa, p1, p2]) => (
                <tr key={feature}>
                  <td className="py-2.5 pr-4 font-mono text-[11px] text-neutral-600 dark:text-neutral-400">{feature}</td>
                  <td className="py-2.5 pr-4 text-neutral-700 dark:text-neutral-300">{gyosa}</td>
                  <td className="py-2.5 pr-4 text-neutral-900 dark:text-neutral-100 font-medium">{p1}</td>
                  <td className="py-2.5 text-neutral-500 italic">{p2}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 8. Laboratory Hardware & Execution Context */}
      <div className="border border-neutral-200 dark:border-neutral-800 p-6 bg-white dark:bg-neutral-900 shadow-sm space-y-4">
        <div className="space-y-1">
          <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
            Workstation Verification
          </div>
          <h3 className="text-base font-light text-neutral-900 dark:text-neutral-100 font-sans">
            Workstation Laboratory Execution Platform
          </h3>
          <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans leading-relaxed">
            All GPU experimental benchmarks and numerical validations were executed on an actual
            workstation in the university research laboratory running Ubuntu 24.04 LTS:
          </p>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs font-mono">
          <div className="p-3 border border-neutral-200 dark:border-neutral-800">
            <span className="text-[10px] text-neutral-500 uppercase block mb-1">GPU Accelerator</span>
            <span className="text-neutral-900 dark:text-neutral-100">NVIDIA RTX 2000 Ada</span>
          </div>
          <div className="p-3 border border-neutral-200 dark:border-neutral-800">
            <span className="text-[10px] text-neutral-500 uppercase block mb-1">Compute Capability</span>
            <span className="text-neutral-900 dark:text-neutral-100">sm_89 (Ada Lovelace)</span>
          </div>
          <div className="p-3 border border-neutral-200 dark:border-neutral-800">
            <span className="text-[10px] text-neutral-500 uppercase block mb-1">GPU Memory</span>
            <span className="text-neutral-900 dark:text-neutral-100">16,380 MiB GDDR6 ECC</span>
          </div>
          <div className="p-3 border border-neutral-200 dark:border-neutral-800">
            <span className="text-[10px] text-neutral-500 uppercase block mb-1">Host Memory</span>
            <span className="text-neutral-900 dark:text-neutral-100">62 GiB DDR5 RAM</span>
          </div>
        </div>
      </div>

      {/* 9. Cross-Page Research Exploration Links */}
      <div className="border border-neutral-200 dark:border-neutral-800 p-6 bg-white dark:bg-neutral-900 shadow-sm space-y-4">
        <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
          Explore Research Findings
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          <Link
            to="/genomic-explorer"
            className="p-3 border border-neutral-200 dark:border-neutral-800 hover:border-neutral-500 dark:hover:border-neutral-500 transition-colors flex items-center justify-between group"
          >
            <div>
              <div className="text-xs font-mono font-semibold text-neutral-900 dark:text-neutral-100">Genomic Explorer</div>
              <div className="text-[11px] text-neutral-500">Manhattan & Q-Q plots</div>
            </div>
            <ArrowRight className="w-4 h-4 text-neutral-400 group-hover:text-neutral-900 dark:group-hover:text-neutral-100 transition-colors" />
          </Link>
          <Link
            to="/performance"
            className="p-3 border border-neutral-200 dark:border-neutral-800 hover:border-neutral-500 dark:hover:border-neutral-500 transition-colors flex items-center justify-between group"
          >
            <div>
              <div className="text-xs font-mono font-semibold text-neutral-900 dark:text-neutral-100">Performance Analytics</div>
              <div className="text-[11px] text-neutral-500">4-tier throughput & speedup</div>
            </div>
            <ArrowRight className="w-4 h-4 text-neutral-400 group-hover:text-neutral-900 dark:group-hover:text-neutral-100 transition-colors" />
          </Link>
          <Link
            to="/validation"
            className="p-3 border border-neutral-200 dark:border-neutral-800 hover:border-neutral-500 dark:hover:border-neutral-500 transition-colors flex items-center justify-between group"
          >
            <div>
              <div className="text-xs font-mono font-semibold text-neutral-900 dark:text-neutral-100">Numerical Validation</div>
              <div className="text-[11px] text-neutral-500">Statsmodels concordance</div>
            </div>
            <ArrowRight className="w-4 h-4 text-neutral-400 group-hover:text-neutral-900 dark:group-hover:text-neutral-100 transition-colors" />
          </Link>
        </div>
      </div>

      {/* 10. Non-Clinical Use Limitation Note */}
      <LimitationNote title="Academic Integrity & Non-Clinical Use">
        This software and the associated research models are developed exclusively for academic research
        exploration and educational evaluation. Genetic Lab is not a diagnostic medical device and is
        not intended for clinical use, patient diagnosis, or individual genetic risk prediction.
      </LimitationNote>
    </PageContainer>
  );
}
