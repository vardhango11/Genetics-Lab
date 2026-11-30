/**
 * src/components/genomics/GenomicEducationDisclosures.tsx
 *
 * Collapsible educational guide explaining statistical genetics concepts,
 * regression architectures, multiple testing corrections, and interpretation caveats.
 */

import React, { useState } from 'react';
import { BookOpen, ChevronDown, ChevronUp, Dna, Activity, Sliders, ShieldAlert } from 'lucide-react';

export const GenomicEducationDisclosures: React.FC = () => {
  const [isOpen, setIsOpen] = useState(false);

  return (
    <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs">
      <button
        type="button"
        onClick={() => setIsOpen(!isOpen)}
        className="w-full p-4 md:p-5 text-left flex items-center justify-between hover:bg-neutral-50/50 dark:hover:bg-neutral-800/40 transition-colors"
      >
        <div className="flex items-center gap-3">
          <BookOpen className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
          <div>
            <h3 className="font-mono text-sm md:text-base font-bold text-neutral-950 dark:text-neutral-50">
              Statistical Genetics & Methodology Guide
            </h3>
            <p className="text-xs text-neutral-500">
              Theoretical foundations of GWAS, regression modeling, significance thresholds, and simulation caveats
            </p>
          </div>
        </div>
        <div className="p-1 rounded-md text-neutral-500">
          {isOpen ? <ChevronUp className="w-5 h-5" /> : <ChevronDown className="w-5 h-5" />}
        </div>
      </button>

      {isOpen && (
        <div className="p-4 md:p-6 border-t border-neutral-200 dark:border-neutral-800 space-y-6 text-xs text-neutral-600 dark:text-neutral-400 leading-relaxed">
          {/* Section 1: GWAS Framework */}
          <div className="space-y-2">
            <h4 className="font-mono text-xs font-bold uppercase tracking-wider text-neutral-900 dark:text-neutral-100 flex items-center gap-2">
              <Dna className="w-4 h-4" />
              1. The Genome-Wide Association Study (GWAS) Paradigm
            </h4>
            <p>
              A Genome-Wide Association Study evaluates millions of single nucleotide polymorphisms (SNPs) across
              the genome to identify statistical associations with a phenotype of interest. Each genetic variant
              is tested independently against the phenotype while adjusting for confounding covariates (e.g., genetic
              ancestry principal components, age, biological sex).
            </p>
          </div>

          {/* Section 2: Linear vs Logistic */}
          <div className="space-y-2">
            <h4 className="font-mono text-xs font-bold uppercase tracking-wider text-neutral-900 dark:text-neutral-100 flex items-center gap-2">
              <Activity className="w-4 h-4" />
              2. Continuous Linear Regression (OLS) vs Binary Logistic Regression (IRLS)
            </h4>
            <p>
              <strong>Linear Regression (OLS):</strong> Models a continuous quantitative trait (e.g., blood pressure,
              biomarker level) using standard closed-form Ordinary Least Squares:
              <br />
              <code className="block my-1.5 p-2 rounded bg-neutral-100 dark:bg-neutral-800 font-mono text-neutral-900 dark:text-neutral-100">
                y_i = α + β · g_i + γᵀ · c_i + ε_i, &emsp; ε_i ~ N(0, σ²)
              </code>
              The estimated effect size β represents the mean change in the phenotype (in standard deviation units)
              per copy of the alternate effect allele.
            </p>
            <p>
              <strong>Logistic Regression (IRLS):</strong> Models a binary dichotomized trait (e.g., disease case vs
              control) using the logit link function optimized via Iteratively Reweighted Least Squares (IRLS):
              <br />
              <code className="block my-1.5 p-2 rounded bg-neutral-100 dark:bg-neutral-800 font-mono text-neutral-900 dark:text-neutral-100">
                logit(P(y_i = 1 | g_i, c_i)) = ln( p_i / (1 - p_i) ) = α + β · g_i + γᵀ · c_i
              </code>
              Here β represents the log-odds ratio, and exponentiating yields the Odds Ratio
              (OR = exp(β)). An OR &gt; 1 indicates increased risk per alternate allele, while OR &lt; 1
              indicates a protective effect.
            </p>
          </div>

          {/* Section 3: Visualizations */}
          <div className="space-y-2">
            <h4 className="font-mono text-xs font-bold uppercase tracking-wider text-neutral-900 dark:text-neutral-100 flex items-center gap-2">
              <Sliders className="w-4 h-4" />
              3. Visual Diagnostics: Manhattan and Quantile-Quantile (Q-Q) Plots
            </h4>
            <p>
              <strong>Manhattan Plot:</strong> Displays association strength (-log₁₀ p) across genomic coordinates
              (ordered chromosomes 1 through 22). Tall peaks identify genomic regions exhibiting strong statistical association.
            </p>
            <p>
              <strong>Q-Q Plot & Inflation Factor (λ_GC):</strong> Evaluates whether the observed
              distribution of test statistics matches the theoretical uniform null distribution. The genomic inflation
              factor is defined as:
              <br />
              <code className="block my-1.5 p-2 rounded bg-neutral-100 dark:bg-neutral-800 font-mono text-neutral-900 dark:text-neutral-100">
                λ_GC = median( χ²_observed ) / median( χ²_theoretical ) = median( χ²_observed ) / 0.4549364
              </code>
              Values close to 1.0 (λ_GC ∈ [1.00, 1.08]) indicate that the bulk of test statistics follow
              the theoretical null distribution, consistent with proper covariate adjustment in this benchmark run;
              however, a well-calibrated λ_GC does not independently prove the total absence of subtle population
              stratification or residual confounding across every sub-structure.
            </p>
          </div>

          {/* Section 4: Multiple Testing & FDR */}
          <div className="space-y-2">
            <h4 className="font-mono text-xs font-bold uppercase tracking-wider text-neutral-900 dark:text-neutral-100 flex items-center gap-2">
              <ShieldAlert className="w-4 h-4" />
              4. Multiple Testing Corrections & Simulation Notice
            </h4>
            <p>
              Evaluating thousands of independent hypotheses simultaneously introduces substantial false positive risk.
              Genetic Lab provides multiple correction methods:
            </p>
            <ul className="list-disc pl-5 space-y-1">
              <li>
                <strong>Bonferroni:</strong> Controls Family-Wise Error Rate (FWER) at α = 0.05 / M ≈ 4.095 × 10⁻⁵
                for M = 1,221 tested variants.
              </li>
              <li>
                <strong>Benjamini-Hochberg FDR:</strong> Controls the False Discovery Rate at q ≤ 0.05 by ranking
                p(k) ≤ (k / M) · α.
              </li>
              <li>
                <strong>Genome-wide Standard:</strong> Empirical benchmark threshold of p &lt; 5 × 10⁻⁸ commonly
                used in whole-genome human studies.
              </li>
            </ul>
            <div className="mt-3 p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 text-neutral-500 font-mono text-[11px]">
              * Research Disclaimer: All variants labeled with identifiers matching <code>rs0000...</code> are synthetic
              simulation loci generated with known effect sizes (h² = 0.30) for algorithm and GPU kernel benchmark
              validation. They do not represent real human dbSNP records or biological associations.
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
