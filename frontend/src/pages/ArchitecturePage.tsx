/**
 * src/pages/ArchitecturePage.tsx
 *
 * Route: /architecture
 * System Architecture & Confidential Computing Blueprints.
 * Features 4 interactive architecture views: Gyosa (reference), Phase 1 (implemented),
 * Phase 2 (proposed), and Genetic Lab (application dataflow), alongside an interactive
 * component inspector and end-to-end pipeline walkthrough.
 */
import React, { useState } from 'react';
import {
  PageContainer,
  PageHeader,
  ResponsiveGrid,
} from '@/components/layout/Primitives';
import { MetricCard } from '@/components/scientific/MetricCard';
import { LimitationNote } from '@/components/scientific/LimitationNote';
import {
  ArchitectureViewSelector,
  type ArchitectureView,
  GyosaArchitecture,
  Phase1Architecture,
  Phase2Architecture,
  GeneticLabArchitecture,
  ComponentInspector,
} from '@/components/architecture';

export function ArchitecturePage(): React.JSX.Element {
  const [activeView, setActiveView] = useState<ArchitectureView>('phase1');

  return (
    <PageContainer>
      {/* 1. Page Header */}
      <PageHeader
        category="Systems Engineering & Confidential Computing"
        title="System Architecture & CUDA Pipeline"
        description="Comprehensive technical architectural diagrams, hardware trust boundary models, CUDA kernel memory hierarchies, and interactive component specifications across Gyosa reference, Phase 1 implementation, and proposed Phase 2 designs."
      />

      {/* 2. Architectural Metrics Ribbon */}
      <ResponsiveGrid cols={4}>
        <MetricCard
          label="Execution Target"
          value="RTX 2000 Ada"
          caption="sm_89 • 16 GB GDDR6 ECC • CUDA 13.3"
          classification="metadata"
        />
        <MetricCard
          label="VRAM Headroom"
          value="> 98.7%"
          caption="512-SNP chunks • flat memory curve"
          classification="measured"
        />
        <MetricCard
          label="Cryptographic Boundary"
          value="AES-128-GCM"
          caption="Storage-at-rest • .gwasenc containers"
          classification="metadata"
        />
        <MetricCard
          label="Confidential Computing"
          value="Phase 1 Conventional"
          caption="Plaintext in VRAM • TEE is Phase 2 proposed"
          classification="metadata"
        />
      </ResponsiveGrid>

      {/* 3. Interactive Architecture View Selector */}
      <ArchitectureViewSelector
        activeView={activeView}
        onViewChange={setActiveView}
      />

      {/* 4. Active Architecture View Display */}
      <div className="border border-neutral-200 dark:border-neutral-800 p-6 bg-white dark:bg-neutral-900 shadow-sm">
        {activeView === 'gyosa' && <GyosaArchitecture />}
        {activeView === 'phase1' && <Phase1Architecture />}
        {activeView === 'phase2' && <Phase2Architecture />}
        {activeView === 'geneticlab' && <GeneticLabArchitecture />}
      </div>

      {/* 5. Component Inspector */}
      <div className="border border-neutral-200 dark:border-neutral-800 p-6 bg-white dark:bg-neutral-900 shadow-sm">
        <ComponentInspector />
      </div>

      {/* 6. Scientific Scope Disclosures */}
      <LimitationNote title="Architectural Boundaries & Truth in Advertising">
        Phase 1 implements privacy-aware GPU-based GWAS using conventional CUDA execution on an
        NVIDIA RTX 2000 Ada workstation card. Datasets are cryptographically protected at rest
        via AES-128-GCM containers; however, the GPU computes on plaintext in VRAM after host
        decryption. Hardware-enforced Confidential Computing (TEE) with remote attestation is
        proposed for Phase 2 (such as NVIDIA Hopper H100/H200) and is not implemented in this prototype.
      </LimitationNote>
    </PageContainer>
  );
}
