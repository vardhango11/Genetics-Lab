/**
 * src/pages/GpuAnalyticsPage.tsx
 *
 * Operational GPU Telemetry and Hardware Analytics Page for Genetic Lab.
 * Features technical hardware profile (RTX 2000 Ada), 30-minute sustained telemetry analysis,
 * duration reconciliation (1,817.15s vs 990.74s), flat VRAM efficiency, 15-workload progression,
 * and academic provenance disclosures.
 */

import React from 'react';
import { PageContainer, PageHeader } from '@/components/layout/Primitives';
import { useTelemetrySummary, useBenchmarkSummary } from '@/hooks/useData';
import { GpuHardwareProfile } from '@/components/gpu/GpuHardwareProfile';
import { SustainedTelemetrySection } from '@/components/gpu/SustainedTelemetrySection';
import { MemoryEfficiencySection } from '@/components/gpu/MemoryEfficiencySection';
import { WorkloadSequenceChart } from '@/components/gpu/WorkloadSequenceChart';
import { TelemetryDisclosures } from '@/components/gpu/TelemetryDisclosures';
import { GpuEducationDisclosures } from '@/components/gpu/GpuEducationDisclosures';

export function GpuAnalyticsPage(): React.JSX.Element {
  const { data: telemetry } = useTelemetrySummary();
  const { data: benchmarkSummary } = useBenchmarkSummary();

  const device = benchmarkSummary?.device;
  const workloads = telemetry?.workload_execution_sequence || [];

  return (
    <PageContainer>
      <PageHeader
        category="Hardware Instrumentation & Telemetry"
        title="GPU Telemetry & Thermal Analytics"
        description="Hardware telemetry recorded across a 30-minute continuous execution session (1,817.15s, 360 sensor frames) on the NVIDIA RTX 2000 Ada Generation GPU, evaluating thermal dissipation, power draw, dynamic clocks, and out-of-core VRAM efficiency."
      />

      <div className="space-y-6">
        {/* Hardware Platform Profile */}
        <GpuHardwareProfile device={device} />

        {/* Sustained 30-Minute Telemetry & Duration Reconciliation */}
        <SustainedTelemetrySection telemetry={telemetry} />

        {/* Memory Footprint & Streaming Efficiency */}
        <MemoryEfficiencySection />

        {/* 15-Workload Execution Sequence */}
        <WorkloadSequenceChart workloads={workloads} />

        {/* Data Provenance & Omitted CSV Disclosures */}
        <TelemetryDisclosures />

        {/* Educational Architecture Guide */}
        <GpuEducationDisclosures />
      </div>
    </PageContainer>
  );
}
