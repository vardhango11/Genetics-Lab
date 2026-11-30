/**
 * src/pages/EncryptionLabPage.tsx
 *
 * Route: /encryption-lab
 * Interactive Encryption Lab coordinating browser Web Crypto operations,
 * binary container anatomy inspection, container framing overhead calculations,
 * experimental performance benchmarks, and pedagogical security disclosures.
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
  EncryptionPlayground,
  ContainerAnatomy,
  EncryptionBenchmarks,
  EncryptedWorkflowVerification,
  EncryptionEducationDisclosures,
} from '@/components/encryption';

type EncryptionTab = 'playground' | 'container' | 'benchmarks' | 'workflow';

export function EncryptionLabPage(): React.JSX.Element {
  const [activeTab, setActiveTab] = useState<EncryptionTab>('playground');

  return (
    <PageContainer>
      {/* 1. Page Header */}
      <PageHeader
        category="Cryptographic Confidential Computing"
        title="Interactive Encryption Lab"
        description="Pedagogical exploration of authenticated genomic data containers using AES-128 in Galois/Counter Mode (GCM), container framing overhead analysis, real-time in-browser Web Crypto operations, and cryptographic tamper detection."
      />

      {/* 2. Top Metric Ribbon */}
      <ResponsiveGrid cols={4}>
        <MetricCard
          label="Cipher Algorithm"
          value="AES-128-GCM"
          caption="Authenticated symmetric stream encryption"
          classification="metadata"
        />
        <MetricCard
          label="Nonce & MAC Tag"
          value="96b IV • 128b Tag"
          caption="Fresh CSPRNG nonce per encryption"
          classification="metadata"
        />
        <MetricCard
          label="Framing Overhead"
          value="< 0.002"
          unit="%"
          caption="36 bytes per 4 MiB streaming chunk"
          classification="measured"
        />
        <MetricCard
          label="Integrity Pass Rate"
          value="100.0"
          unit="%"
          caption="19/19 SHA-256 roundtrip runs verified"
          classification="measured"
        />
      </ResponsiveGrid>

      {/* 3. Primary Tab Navigation */}
      <div className="border-b border-neutral-200 dark:border-neutral-800">
        <div className="flex items-center gap-2 font-mono text-xs overflow-x-auto">
          <button
            onClick={() => setActiveTab('playground')}
            className={`px-4 py-2.5 border-b-2 font-semibold transition-colors whitespace-nowrap ${
              activeTab === 'playground'
                ? 'border-neutral-900 dark:border-neutral-100 text-neutral-950 dark:text-neutral-50'
                : 'border-transparent text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-200'
            }`}
          >
            1. Encryption Playground
          </button>

          <button
            onClick={() => setActiveTab('container')}
            className={`px-4 py-2.5 border-b-2 font-semibold transition-colors whitespace-nowrap ${
              activeTab === 'container'
                ? 'border-neutral-900 dark:border-neutral-100 text-neutral-950 dark:text-neutral-50'
                : 'border-transparent text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-200'
            }`}
          >
            2. Container Anatomy & Calculator
          </button>

          <button
            onClick={() => setActiveTab('benchmarks')}
            className={`px-4 py-2.5 border-b-2 font-semibold transition-colors whitespace-nowrap ${
              activeTab === 'benchmarks'
                ? 'border-neutral-900 dark:border-neutral-100 text-neutral-950 dark:text-neutral-50'
                : 'border-transparent text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-200'
            }`}
          >
            3. Encryption Benchmarks
          </button>

          <button
            onClick={() => setActiveTab('workflow')}
            className={`px-4 py-2.5 border-b-2 font-semibold transition-colors whitespace-nowrap ${
              activeTab === 'workflow'
                ? 'border-neutral-900 dark:border-neutral-100 text-neutral-950 dark:text-neutral-50'
                : 'border-transparent text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-200'
            }`}
          >
            4. Verified Pipeline Workflow
          </button>
        </div>
      </div>

      {/* 4. Tab Content Area */}
      {activeTab === 'playground' && <EncryptionPlayground />}
      {activeTab === 'container' && <ContainerAnatomy />}
      {activeTab === 'benchmarks' && <EncryptionBenchmarks />}
      {activeTab === 'workflow' && <EncryptedWorkflowVerification />}

      {/* 5. Pedagogical Disclosures & Principles */}
      <EncryptionEducationDisclosures />

      {/* 6. Threat Model Boundary Limitation Note */}
      <LimitationNote title="Cryptographic Threat Model Scope & Hardware Boundary">
        AES-128-GCM containerization provides authenticated privacy at rest and tamper-evident network transit. It must not be confused with hardware-enforced Trusted Execution Environments (TEEs) such as NVIDIA Confidential Computing or AMD SEV-SNP. Once decrypted in workstation memory for CUDA compute, data resides temporarily in unencrypted device RAM.
      </LimitationNote>
    </PageContainer>
  );
}
