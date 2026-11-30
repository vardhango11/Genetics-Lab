/**
 * src/pages/StatisticsLabPage.tsx
 *
 * Operational Statistics Lab Workspace for Genetic Lab.
 * Features 5 dedicated scientific and statistical tools:
 * 1. Descriptive Statistics Explorer
 * 2. Multiple Hypothesis Testing (Bonferroni vs Benjamini-Hochberg)
 * 3. Effect Size & Confidence Intervals (Wald intervals & forest plots)
 * 4. Statistical Distributions & P-Values (Normal, Chi-Square, Student's t)
 * 5. Genomic Research & GPU Streaming Memory Calculator
 */

import React, { useState } from 'react';
import { PageContainer, PageHeader } from '@/components/layout/Primitives';
import { useLinearGWAS, useLogisticGWAS, useValidationResults } from '@/hooks/useData';
import { BarChart3, Binary, Scale, Activity, Calculator } from 'lucide-react';

import { DescriptiveStatsTool } from '@/components/statistics-lab/DescriptiveStatsTool';
import { MultipleTestingTool } from '@/components/statistics-lab/MultipleTestingTool';
import { ConfidenceIntervalTool } from '@/components/statistics-lab/ConfidenceIntervalTool';
import { DistributionsTool } from '@/components/statistics-lab/DistributionsTool';
import { GenomicCalculatorTool } from '@/components/statistics-lab/GenomicCalculatorTool';

type ActiveTool = 'descriptive' | 'multiple_testing' | 'confidence_interval' | 'distributions' | 'calculator';

export function StatisticsLabPage(): React.JSX.Element {
  const { data: linearResults } = useLinearGWAS();
  const { data: logisticResults } = useLogisticGWAS();
  const { data: validationRecords } = useValidationResults();

  const [activeTool, setActiveTool] = useState<ActiveTool>('descriptive');

  const safeLinear = linearResults || [];
  const safeLogistic = logisticResults || [];
  const safeValidation = validationRecords || [];

  return (
    <PageContainer>
      {/* 1. Page Header */}
      <PageHeader
        category="Interactive Laboratory"
        title="Interactive Statistics Lab"
        description="Comprehensive client-side statistical workbench exploring regression mathematics, multiple testing correction mechanisms, Wald confidence intervals, theoretical probability distributions, and genomic memory scaling."
      />

      {/* 2. Tool Segmented Navigation */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-neutral-200 dark:border-neutral-800 pb-3">
        <div className="flex items-center gap-1.5 overflow-x-auto pb-1 sm:pb-0 p-1 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 text-xs font-mono max-w-full">
          <button
            onClick={() => setActiveTool('descriptive')}
            className={`flex items-center gap-2 px-3 py-1.5 rounded-lg transition-colors whitespace-nowrap ${
              activeTool === 'descriptive'
                ? 'bg-white dark:bg-neutral-900 text-neutral-950 dark:text-neutral-50 font-bold shadow-xs'
                : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100'
            }`}
          >
            <BarChart3 className="w-3.5 h-3.5" />
            Descriptive Stats
          </button>

          <button
            onClick={() => setActiveTool('multiple_testing')}
            className={`flex items-center gap-2 px-3 py-1.5 rounded-lg transition-colors whitespace-nowrap ${
              activeTool === 'multiple_testing'
                ? 'bg-white dark:bg-neutral-900 text-neutral-950 dark:text-neutral-50 font-bold shadow-xs'
                : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100'
            }`}
          >
            <Binary className="w-3.5 h-3.5" />
            Multiple Testing (FDR/Bonf)
          </button>

          <button
            onClick={() => setActiveTool('confidence_interval')}
            className={`flex items-center gap-2 px-3 py-1.5 rounded-lg transition-colors whitespace-nowrap ${
              activeTool === 'confidence_interval'
                ? 'bg-white dark:bg-neutral-900 text-neutral-950 dark:text-neutral-50 font-bold shadow-xs'
                : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100'
            }`}
          >
            <Scale className="w-3.5 h-3.5" />
            Confidence Intervals
          </button>

          <button
            onClick={() => setActiveTool('distributions')}
            className={`flex items-center gap-2 px-3 py-1.5 rounded-lg transition-colors whitespace-nowrap ${
              activeTool === 'distributions'
                ? 'bg-white dark:bg-neutral-900 text-neutral-950 dark:text-neutral-50 font-bold shadow-xs'
                : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100'
            }`}
          >
            <Activity className="w-3.5 h-3.5" />
            Distributions & Tails
          </button>

          <button
            onClick={() => setActiveTool('calculator')}
            className={`flex items-center gap-2 px-3 py-1.5 rounded-lg transition-colors whitespace-nowrap ${
              activeTool === 'calculator'
                ? 'bg-white dark:bg-neutral-900 text-neutral-950 dark:text-neutral-50 font-bold shadow-xs'
                : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100'
            }`}
          >
            <Calculator className="w-3.5 h-3.5" />
            Genomic Calculator
          </button>
        </div>

        <span className="text-[11px] font-mono text-neutral-500 hidden xl:inline shrink-0">
          Pure Client-Side TypeScript
        </span>
      </div>

      {/* 3. Active Tool Workspace */}
      <div className="mt-2">
        {activeTool === 'descriptive' && (
          <DescriptiveStatsTool
            linearResults={safeLinear}
            logisticResults={safeLogistic}
            validationRecords={safeValidation}
          />
        )}

        {activeTool === 'multiple_testing' && (
          <MultipleTestingTool
            linearResults={safeLinear}
            logisticResults={safeLogistic}
          />
        )}

        {activeTool === 'confidence_interval' && (
          <ConfidenceIntervalTool
            linearResults={safeLinear}
            logisticResults={safeLogistic}
          />
        )}

        {activeTool === 'distributions' && (
          <DistributionsTool />
        )}

        {activeTool === 'calculator' && (
          <GenomicCalculatorTool />
        )}
      </div>

      {/* Educational Sandbox Disclosure */}
      <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/40 text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed">
        <strong>Educational Simulation Boundary:</strong> The Statistics Lab operates strictly within the client-side JavaScript runtime using pure TypeScript implementations. It reproduces exact mathematical formulations (sample vs population dispersion, Hyndman & Fan Type 7 quantiles, Acklam normal quantiles, Lanczos log-gamma, and Benjamini-Hochberg FDR procedures) for interactive pedagogical demonstration without contacting external compute services or executing CUDA code.
      </div>
    </PageContainer>
  );
}
