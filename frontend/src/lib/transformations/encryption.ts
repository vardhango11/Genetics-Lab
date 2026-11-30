/**
 * src/lib/transformations/encryption.ts
 *
 * Data transformations for confidential computing and AES-128-GCM benchmarking charts.
 */

import type { EncryptionBenchmarkRun } from '../data/types';
import { groupEncryptionBenchmarks } from '../statistics/encryption';

export interface EncryptionPlotData {
  tierLabels: string[];
  payloadBytes: number[];
  encryptionThroughputMBs: number[];
  decryptionThroughputMBs: number[];
  overheadBytes: number[];
  overheadPct: number[];
  chunkCounts: number[];
  integrityPassRates: number[];
}

/**
 * Transform encryption benchmark runs into chart-ready throughput and overhead data.
 */
export function prepareEncryptionPlotData(
  runs: EncryptionBenchmarkRun[]
): EncryptionPlotData {
  const grouped = groupEncryptionBenchmarks(runs);

  return {
    tierLabels: grouped.map(g => g.tierLabel),
    payloadBytes: grouped.map(g => g.plaintextBytes),
    encryptionThroughputMBs: grouped.map(g => g.encryptionThroughputMBs.mean ?? 0),
    decryptionThroughputMBs: grouped.map(g => g.decryptionThroughputMBs.mean ?? 0),
    overheadBytes: grouped.map(g => g.overheadBytes),
    overheadPct: grouped.map(g => g.overheadPct),
    chunkCounts: grouped.map(g => g.chunkCount),
    integrityPassRates: grouped.map(g => (g.integrityVerifiedCount / (g.totalMeasuredRuns || 1)) * 100.0)
  };
}
