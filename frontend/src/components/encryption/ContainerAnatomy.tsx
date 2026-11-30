/**
 * src/components/encryption/ContainerAnatomy.tsx
 *
 * Interactive Visual Binary Architecture & Overhead Calculator for .gwasenc v1 Files.
 * Details the on-disk binary container layout, chunk framing specifications,
 * mathematically exact storage overhead, and Phase 1 vs Phase 2 research boundaries.
 */

import React, { useState, useMemo } from 'react';
import {
  Layers,
  FileCode,
  Calculator,
  ShieldAlert,
  Info,
  HardDrive,
  Cpu,
} from 'lucide-react';
import { Card } from '@/components/ui/Card';
import { Badge } from '@/components/ui/Badge';
import {
  CONTAINER_HEADER_FIELDS,
  CONTAINER_CHUNK_FIELDS,
  calculateContainerOverhead,
  DEFAULT_CHUNK_SIZE_BYTES,
  type ContainerFieldDescriptor,
} from '@/lib/crypto/container';
import { formatMemoryBytes } from '@/lib/calculations/genomicSizing';

export interface ContainerAnatomyProps {
  className?: string;
}

const CONTAINER_PRESETS = [
  { id: '10mb', label: '10 MB Baseline', bytes: 10002432, desc: '3 chunks (91B header + 108B framing = 199B)' },
  { id: '100mb', label: '100 MB Tier', bytes: 99999744, desc: '24 chunks (91B header + 864B framing = 955B)' },
  { id: '250mb', label: '250 MB Tier', bytes: 250003456, desc: '60 chunks (91B header + 2160B framing = 2251B)' },
  { id: '1gb', label: '1 GB Workload', bytes: 999997440, desc: '239 chunks (91B header + 8604B framing = 8695B)' },
  { id: '10gb', label: '10 GB Scale', bytes: 10000000000, desc: '2,385 chunks (91B header + 85,860B framing)' },
  { id: '50gb', label: '50 GB Large-Scale', bytes: 50000003072, desc: '11,921 chunks (91B header + 429,156B framing)' },
];

export const ContainerAnatomy: React.FC<ContainerAnatomyProps> = ({ className = '' }) => {
  // Field selection for inspection panel
  const [selectedField, setSelectedField] = useState<ContainerFieldDescriptor>(
    CONTAINER_HEADER_FIELDS[0]
  );

  // Calculator state
  const [plaintextInputBytes, setPlaintextInputBytes] = useState<number>(10002432); // Default 10MB
  const [selectedChunkSize, setSelectedChunkSize] = useState<number>(DEFAULT_CHUNK_SIZE_BYTES);
  const [activePresetId, setActivePresetId] = useState<string>('10mb');

  // Compute container overhead
  const overhead = useMemo(() => {
    return calculateContainerOverhead(
      plaintextInputBytes,
      selectedChunkSize,
      'synthetic_benchmark_dataset',
      'genotypes'
    );
  }, [plaintextInputBytes, selectedChunkSize]);

  const handleSelectPreset = (preset: typeof CONTAINER_PRESETS[0]) => {
    setActivePresetId(preset.id);
    setPlaintextInputBytes(preset.bytes);
  };

  return (
    <div className={`space-y-6 ${className}`}>
      {/* 1. Header Overview & Specification Summary */}
      <Card className="p-4 md:p-5 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-neutral-200 dark:border-neutral-800 pb-3">
          <div className="flex items-center gap-2">
            <Layers className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
            <div>
              <h3 className="font-mono text-sm font-bold text-neutral-950 dark:text-neutral-50 uppercase tracking-wider">
                .gwasenc v1 Binary Container Layout
              </h3>
              <p className="text-xs text-neutral-500 font-mono mt-0.5">
                On-disk authenticated binary envelope for chunked streaming genomic storage at rest.
              </p>
            </div>
          </div>
          <Badge variant="subtle" className="font-mono text-[10px]">
            Format Version 1 • Suite 1 (AES-128-GCM)
          </Badge>
        </div>

        {/* Visual Binary Strip */}
        <div className="space-y-2">
          <div className="text-xs font-mono text-neutral-600 dark:text-neutral-400 font-semibold flex items-center justify-between">
            <span>Container Block Map (Click any field to inspect structural properties):</span>
            <span className="text-[11px] text-neutral-400">Fixed Header + K Streaming Chunks</span>
          </div>

          {/* Header Strip */}
          <div className="space-y-1 font-mono text-xs">
            <div className="text-[11px] text-neutral-500 uppercase tracking-wider">
              Section 1: Container Header Block (~91 Bytes Total)
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-6 lg:grid-cols-11 gap-1.5">
              {CONTAINER_HEADER_FIELDS.map((field) => (
                <button
                  key={field.id}
                  onClick={() => setSelectedField(field)}
                  className={`p-2 rounded border text-left transition-all ${
                    selectedField.id === field.id
                      ? 'border-neutral-950 dark:border-neutral-50 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900 font-bold shadow-sm'
                      : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 text-neutral-800 dark:text-neutral-200 hover:bg-neutral-100 dark:hover:bg-neutral-800'
                  }`}
                >
                  <div className="text-[9px] opacity-75 uppercase truncate">{field.byteOffset}</div>
                  <div className="text-[11px] font-semibold truncate mt-0.5">{field.name}</div>
                  <div className="text-[9px] opacity-70 mt-0.5">{field.type}</div>
                </button>
              ))}
            </div>
          </div>

          {/* Chunk Strip */}
          <div className="space-y-1 font-mono text-xs pt-2">
            <div className="text-[11px] text-neutral-500 uppercase tracking-wider">
              Section 2: Streaming Chunk Framing (Repeated for Chunks 0 through K-1 • 36B Framing/Chunk)
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-1.5">
              {CONTAINER_CHUNK_FIELDS.map((field) => (
                <button
                  key={field.id}
                  onClick={() => setSelectedField(field)}
                  className={`p-2.5 rounded border text-left transition-all ${
                    selectedField.id === field.id
                      ? 'border-neutral-950 dark:border-neutral-50 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900 font-bold shadow-sm'
                      : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 text-neutral-800 dark:text-neutral-200 hover:bg-neutral-100 dark:hover:bg-neutral-800'
                  }`}
                >
                  <div className="text-[9px] opacity-75 uppercase truncate">{field.byteOffset}</div>
                  <div className="text-xs font-semibold truncate mt-0.5">{field.name}</div>
                  <div className="text-[10px] opacity-70 mt-0.5">{field.type}</div>
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Selected Field Inspector Details Panel */}
        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-neutral-50/60 dark:bg-neutral-950/40 space-y-2 font-mono text-xs">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-neutral-200 dark:border-neutral-800 pb-2">
            <div className="flex items-center gap-2">
              <FileCode className="w-4 h-4 text-neutral-900 dark:text-neutral-100" />
              <span className="font-bold text-sm text-neutral-950 dark:text-neutral-50">
                {selectedField.name}
              </span>
              <Badge variant="subtle" className="text-[10px]">
                {selectedField.section === 'header' ? 'Header Section' : 'Chunk Framing Section'}
              </Badge>
            </div>
            <div className="flex items-center gap-2 text-[11px] text-neutral-500">
              <span>Offset: <strong>{selectedField.byteOffset}</strong></span>
              <span>•</span>
              <span>Size: <strong>{typeof selectedField.byteSize === 'number' ? `${selectedField.byteSize} Bytes` : selectedField.byteSize}</strong></span>
            </div>
          </div>

          <p className="text-xs text-neutral-700 dark:text-neutral-300 leading-relaxed">
            {selectedField.description}
          </p>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 pt-1 text-[11px]">
            <div className="p-2 rounded border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
              <span className="text-neutral-400">On-Disk Visibility:</span>{' '}
              <strong className={selectedField.isPlaintext ? 'text-neutral-900 dark:text-neutral-100' : 'text-emerald-600'}>
                {selectedField.isPlaintext ? 'Plaintext Header Metadata' : 'AES-128-GCM Encrypted'}
              </strong>
            </div>

            <div className="p-2 rounded border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
              <span className="text-neutral-400">Authenticity Binding:</span>{' '}
              <strong className={selectedField.isAuthenticated ? 'text-emerald-600' : 'text-neutral-500'}>
                {selectedField.isAuthenticated ? 'Bound via AAD / GMAC Tag' : 'Envelope Transport / Nonce'}
              </strong>
            </div>

            <div className="p-2 rounded border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
              <span className="text-neutral-400">Binary Encoding:</span>{' '}
              <strong className="text-neutral-900 dark:text-neutral-100">
                {selectedField.type}
              </strong>
            </div>
          </div>
        </div>
      </Card>

      {/* 2. Interactive Container Overhead Calculator */}
      <Card className="p-4 md:p-5 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-neutral-200 dark:border-neutral-800 pb-3">
          <div className="flex items-center gap-2">
            <Calculator className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
            <div>
              <h3 className="font-mono text-sm font-bold text-neutral-950 dark:text-neutral-50 uppercase tracking-wider">
                Container Framing Overhead Calculator
              </h3>
              <p className="text-xs text-neutral-500 font-mono mt-0.5">
                Exact storage overhead formula: Overhead = Header Size + (36 × ⌈Plaintext / ChunkSize⌉).
              </p>
            </div>
          </div>
          <span className="text-xs font-mono text-neutral-500">
            Overhead Rate: <strong>&lt; 0.002%</strong>
          </span>
        </div>

        {/* Workload Presets Buttons */}
        <div className="space-y-2 font-mono text-xs">
          <label className="text-neutral-500 font-semibold block">Laboratory Workload Presets:</label>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
            {CONTAINER_PRESETS.map((p) => (
              <button
                key={p.id}
                onClick={() => handleSelectPreset(p)}
                className={`p-2.5 rounded-lg border text-left transition-colors ${
                  activePresetId === p.id && plaintextInputBytes === p.bytes
                    ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900'
                    : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 text-neutral-800 dark:text-neutral-200 hover:bg-neutral-100'
                }`}
              >
                <div className="font-bold">{p.label}</div>
                <div className="text-[10px] opacity-75 mt-0.5">{formatMemoryBytes(p.bytes)}</div>
              </button>
            ))}
          </div>
        </div>

        {/* Input Parameters Form */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 font-mono text-xs">
          <div className="space-y-1.5">
            <label className="text-neutral-500 flex justify-between">
              <span>Plaintext Payload Size:</span>
              <strong className="text-neutral-900 dark:text-neutral-100">
                {formatMemoryBytes(plaintextInputBytes)} ({plaintextInputBytes.toLocaleString()} bytes)
              </strong>
            </label>
            <input
              type="number"
              min="0"
              max="100000000000"
              step="1048576"
              value={plaintextInputBytes}
              onChange={(e) => {
                setActivePresetId('custom');
                setPlaintextInputBytes(Math.max(0, parseInt(e.target.value, 10) || 0));
              }}
              className="w-full font-mono text-xs p-2.5 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-1 focus:ring-neutral-900"
            />
          </div>

          <div className="space-y-1.5">
            <label className="text-neutral-500 flex justify-between">
              <span>Streaming Chunk Size:</span>
              <strong className="text-neutral-900 dark:text-neutral-100">
                {formatMemoryBytes(selectedChunkSize)} ({selectedChunkSize.toLocaleString()} bytes)
              </strong>
            </label>
            <select
              value={selectedChunkSize}
              onChange={(e) => setSelectedChunkSize(parseInt(e.target.value, 10))}
              className="w-full font-mono text-xs p-2.5 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-1 focus:ring-neutral-900"
            >
              <option value={1048576}>1 MiB (1,048,576 Bytes)</option>
              <option value={2097152}>2 MiB (2,097,152 Bytes)</option>
              <option value={4194304}>4 MiB (4,194,304 Bytes — Authoritative Default)</option>
              <option value={8388608}>8 MiB (8,388,608 Bytes)</option>
              <option value={16777216}>16 MiB (16,777,216 Bytes)</option>
            </select>
          </div>
        </div>

        {/* Calculated Breakdown Grid */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 font-mono text-xs">
          <div className="p-3 border border-neutral-200 dark:border-neutral-800 rounded-lg bg-neutral-50 dark:bg-neutral-950/50">
            <div className="text-[10px] text-neutral-500 uppercase">Total Chunks (K)</div>
            <div className="font-bold text-lg text-neutral-900 dark:text-neutral-100 mt-1">
              {overhead.chunkCount.toLocaleString()}
            </div>
            <div className="text-[10px] text-neutral-400 mt-0.5">⌈Plaintext / ChunkSize⌉</div>
          </div>

          <div className="p-3 border border-neutral-200 dark:border-neutral-800 rounded-lg bg-neutral-50 dark:bg-neutral-950/50">
            <div className="text-[10px] text-neutral-500 uppercase">Header Overhead</div>
            <div className="font-bold text-lg text-neutral-900 dark:text-neutral-100 mt-1">
              {overhead.headerSizeBytes} Bytes
            </div>
            <div className="text-[10px] text-neutral-400 mt-0.5">Magic + Body + Nonce + Tag</div>
          </div>

          <div className="p-3 border border-neutral-200 dark:border-neutral-800 rounded-lg bg-neutral-50 dark:bg-neutral-950/50">
            <div className="text-[10px] text-neutral-500 uppercase">Chunk Framing</div>
            <div className="font-bold text-lg text-neutral-900 dark:text-neutral-100 mt-1">
              {overhead.chunkFramingBytes.toLocaleString()} Bytes
            </div>
            <div className="text-[10px] text-neutral-400 mt-0.5">36 Bytes × {overhead.chunkCount} chunks</div>
          </div>

          <div className="p-3 border border-neutral-200 dark:border-neutral-800 rounded-lg bg-neutral-50 dark:bg-neutral-950/50">
            <div className="text-[10px] text-neutral-500 uppercase">Total Container Overhead</div>
            <div className="font-bold text-lg text-neutral-900 dark:text-neutral-100 mt-1">
              {overhead.totalOverheadBytes.toLocaleString()} Bytes
            </div>
            <div className="text-[10px] text-neutral-400 mt-0.5">
              Expansion: <strong>{overhead.overheadPct.toFixed(6)}%</strong>
            </div>
          </div>
        </div>

        {/* Total File Size Summary Banner */}
        <div className="p-4 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-950/40 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs font-mono">
          <div className="flex items-center gap-2">
            <HardDrive className="w-4 h-4 text-neutral-600 dark:text-neutral-400" />
            <span>
              Total On-Disk Container Size: <strong>{formatMemoryBytes(overhead.totalContainerBytes)}</strong> ({overhead.totalContainerBytes.toLocaleString()} bytes)
            </span>
          </div>

          <div className="text-neutral-500 text-[11px]">
            Plaintext: {formatMemoryBytes(overhead.plaintextBytes)} + Overhead: {overhead.totalOverheadBytes} B
          </div>
        </div>
      </Card>

      {/* 3. Research Pipeline & Security Boundary Disclosure */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6 font-mono text-xs">
        {/* Pipeline Stages Card */}
        <Card className="p-5 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800 space-y-3">
          <div className="flex items-center gap-2 border-b border-neutral-200 dark:border-neutral-800 pb-2.5">
            <Cpu className="w-4 h-4 text-neutral-900 dark:text-neutral-100" />
            <h4 className="font-bold text-neutral-950 dark:text-neutral-50 uppercase tracking-wider">
              Phase 1 Research Pipeline Workflow
            </h4>
          </div>

          <ol className="space-y-2 text-neutral-600 dark:text-neutral-400 leading-relaxed">
            <li className="flex items-start gap-2">
              <span className="font-bold text-neutral-900 dark:text-neutral-100 shrink-0">1.</span>
              <span><strong>Genomic Dataset Preparation:</strong> Variant tensors and phenotype tables are serialized into standardized binary blocks.</span>
            </li>
            <li className="flex items-start gap-2">
              <span className="font-bold text-neutral-900 dark:text-neutral-100 shrink-0">2.</span>
              <span><strong>Authenticated AES-GCM Stream:</strong> Data is written into <code>.gwasenc</code> chunks with fresh nonces and GMAC tags.</span>
            </li>
            <li className="flex items-start gap-2">
              <span className="font-bold text-neutral-900 dark:text-neutral-100 shrink-0">3.</span>
              <span><strong>Rest & Transit Storage:</strong> Container protects confidentiality and guards against tampering during staging.</span>
            </li>
            <li className="flex items-start gap-2">
              <span className="font-bold text-neutral-900 dark:text-neutral-100 shrink-0">4.</span>
              <span><strong>Ingest & Authenticate:</strong> Application verifies GMAC tag over header and chunks prior to in-memory staging.</span>
            </li>
            <li className="flex items-start gap-2">
              <span className="font-bold text-neutral-900 dark:text-neutral-100 shrink-0">5.</span>
              <span><strong>GPU Compute & Erase:</strong> Unencrypted tensors are transferred to CUDA memory, evaluated, and purged upon completion.</span>
            </li>
          </ol>
        </Card>

        {/* Security Boundary Card */}
        <Card className="p-5 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800 space-y-3">
          <div className="flex items-center gap-2 border-b border-neutral-200 dark:border-neutral-800 pb-2.5">
            <ShieldAlert className="w-4 h-4 text-neutral-900 dark:text-neutral-100" />
            <h4 className="font-bold text-neutral-950 dark:text-neutral-50 uppercase tracking-wider">
              Security Threat Model & Hardware Boundaries
            </h4>
          </div>

          <div className="space-y-2 text-neutral-600 dark:text-neutral-400 leading-relaxed">
            <p>
              <strong>Data at Rest & in Transit:</strong> Phase 1 authenticated encryption guarantees that stored datasets and network transfers cannot be read without the key, nor modified without detection.
            </p>

            <div className="p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950/50 space-y-1">
              <div className="font-bold text-neutral-900 dark:text-neutral-100 flex items-center gap-1.5">
                <Info className="w-3.5 h-3.5 text-neutral-500" />
                <span>Phase 1 Hardware Boundary Limitation</span>
              </div>
              <p className="text-[11px] leading-relaxed">
                Phase 1 does <strong>not</strong> implement a hardware Trusted Execution Environment (TEE). Once decrypted into host or GPU memory for execution, data is temporarily in plaintext and could be accessed by a compromised host operating system, hypervisor, or DMA device.
              </p>
            </div>

            <p className="text-[11px]">
              <strong>Phase 2 Direction:</strong> Future confidential computing research investigates hardware enclaves (such as NVIDIA Hopper/Blackwell Confidential Computing and AMD SEV-SNP) to protect <em>data in use</em> during accelerated computation.
            </p>
          </div>
        </Card>
      </div>
    </div>
  );
};
