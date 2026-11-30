/**
 * src/pages/PerformancePage.tsx
 *
 * Operational Performance Analytics and Computational Scaling Page for Genetic Lab.
 * Enables interactive exploration of 32 repeated runs, 4-tier scaling, Experiment A cohort scaling,
 * Experiment B variant scaling, 10GB/50GB large-scale streaming, and runtime estimation.
 */

import React, { useState } from 'react';
import { PageContainer, PageHeader } from '@/components/layout/Primitives';
import { useRepeatedBenchmarks, useSinglePassBenchmarks, useBenchmarkSummary } from '@/hooks/useData';
import { PerformanceMetricRibbon } from '@/components/performance/PerformanceMetricRibbon';
import { ExperimentGroupSelector } from '@/components/performance/ExperimentGroupSelector';
import type { ExperimentGroup } from '@/components/performance/ExperimentGroupSelector';
import { RepeatedBenchmarkSection } from '@/components/performance/RepeatedBenchmarkSection';
import { RuntimeScalingPlot } from '@/components/performance/RuntimeScalingPlot';
import { TimingBreakdownSection } from '@/components/performance/TimingBreakdownSection';
import { ThroughputAnalysisSection } from '@/components/performance/ThroughputAnalysisSection';
import { CohortScalingSection } from '@/components/performance/CohortScalingSection';
import { VariantScalingSection } from '@/components/performance/VariantScalingSection';
import { LargeScaleSection } from '@/components/performance/LargeScaleSection';
import { BenchmarkComparisonTool } from '@/components/performance/BenchmarkComparisonTool';
import { RuntimeEstimator } from '@/components/performance/RuntimeEstimator';
import { BenchmarkTable } from '@/components/performance/BenchmarkTable';
import { PerformanceEducationDisclosures } from '@/components/performance/PerformanceEducationDisclosures';

export function PerformancePage(): React.JSX.Element {
  const { data: repeatedRuns = [] } = useRepeatedBenchmarks();
  const { data: singlePassRuns = [] } = useSinglePassBenchmarks();
  const { data: summary } = useBenchmarkSummary();

  const [activeGroup, setActiveGroup] = useState<ExperimentGroup>('all');

  // Combined runs for comprehensive table & comparison
  const allRuns = React.useMemo(() => {
    const list = [...(repeatedRuns || [])];
    if (singlePassRuns && singlePassRuns.length > 0) {
      for (const sp of singlePassRuns) {
        if (!list.some((r) => r.run_id === sp.run_id)) {
          list.push(sp);
        }
      }
    }
    return list;
  }, [repeatedRuns, singlePassRuns]);

  return (
    <PageContainer>
      <PageHeader
        category="Computational Benchmarks & Architecture"
        title="GPU Benchmark & Scaling Analytics"
        description="Comprehensive execution runtime profiling, CUDA kernel scaling, throughput saturation, and memory efficiency across 4 benchmark tiers, Experiment A cohort scaling, Experiment B variant scaling, and large-scale 50GB uncompressed workloads."
      />

      {/* Top Metric Ribbon */}
      <PerformanceMetricRibbon summary={summary} />

      {/* Experiment Group Selector Navigation */}
      <ExperimentGroupSelector
        selectedGroup={activeGroup}
        onSelectGroup={setActiveGroup}
      />

      {/* Group Views */}
      {activeGroup === 'all' && (
        <div className="space-y-6">
          <RuntimeScalingPlot summary={summary} />
          <TimingBreakdownSection runs={allRuns} />
          <ThroughputAnalysisSection summary={summary} />
          <RepeatedBenchmarkSection
            repeatedRuns={repeatedRuns || []}
            summary={summary}
          />
          <CohortScalingSection data={summary?.experiment_a_cohort_scaling} />
          <VariantScalingSection data={summary?.experiment_b_variant_scaling} />
          <LargeScaleSection data={summary?.large_scale_scaling} />
          <BenchmarkComparisonTool runs={allRuns} />
          <RuntimeEstimator />
          <BenchmarkTable runs={allRuns} />
          <PerformanceEducationDisclosures />
        </div>
      )}

      {activeGroup === 'four_tier' && (
        <div className="space-y-6">
          <RepeatedBenchmarkSection
            repeatedRuns={repeatedRuns || []}
            summary={summary}
          />
          <RuntimeScalingPlot summary={summary} />
          <TimingBreakdownSection runs={allRuns} />
          <ThroughputAnalysisSection summary={summary} />
          <BenchmarkComparisonTool runs={allRuns} />
          <BenchmarkTable runs={repeatedRuns || []} />
          <PerformanceEducationDisclosures />
        </div>
      )}

      {activeGroup === 'experiment_a' && (
        <div className="space-y-6">
          <CohortScalingSection data={summary?.experiment_a_cohort_scaling} />
          <RuntimeEstimator />
          <PerformanceEducationDisclosures />
        </div>
      )}

      {activeGroup === 'experiment_b' && (
        <div className="space-y-6">
          <VariantScalingSection data={summary?.experiment_b_variant_scaling} />
          <ThroughputAnalysisSection summary={summary} />
          <RuntimeEstimator />
          <PerformanceEducationDisclosures />
        </div>
      )}

      {activeGroup === 'large_scale' && (
        <div className="space-y-6">
          <LargeScaleSection data={summary?.large_scale_scaling} />
          <ThroughputAnalysisSection summary={summary} />
          <PerformanceEducationDisclosures />
        </div>
      )}
    </PageContainer>
  );
}
