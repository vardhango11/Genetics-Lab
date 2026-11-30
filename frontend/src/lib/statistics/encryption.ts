/**
 * src/lib/statistics/encryption.ts
 *
 * Confidential computing and AES-128-GCM container statistics.
 * Accurately models chunked authenticated framing, expansion percentages, and throughput.
 */

import { computeMean, computeMedian, computeSampleStdDev } from './descriptive';
import type { EncryptionBenchmarkRun } from '../data/types';

export interface EncryptionTierSummary {
  tierLabel: string;
  plaintextBytes: number;
  ciphertextBytes: number;
  overheadBytes: number;
  overheadPct: number;
  chunkSize: number;
  chunkCount: number;
  encryptionThroughputMBs: {
    mean: number | null;
    median: number | null;
    stdDev: number | null;
    max: number;
  };
  decryptionThroughputMBs: {
    mean: number | null;
    median: number | null;
    stdDev: number | null;
    max: number;
  };
  integrityVerifiedCount: number;
  totalMeasuredRuns: number;
}

/**
 * Expected .gwasenc v1 container framing overhead formula:
 * - Fixed Header + Cryptographic Nonce/Tag: 91 bytes
 * - Per-Chunk Framing: 36 bytes (4B chunk index + 12B nonce + 4B len + 16B GCM tag)
 */
export function calculateExpectedContainerOverhead(
  plaintextBytes: number,
  chunkSize = 4194304,
  headerBytes = 91
): { chunkCount: number; expectedOverheadBytes: number; expectedOverheadPct: number } {
  if (plaintextBytes <= 0) {
    return { chunkCount: 0, expectedOverheadBytes: 0, expectedOverheadPct: 0 };
  }
  const chunkCount = Math.ceil(plaintextBytes / chunkSize);
  const perChunkFraming = 36;
  const expectedOverheadBytes = headerBytes + chunkCount * perChunkFraming;
  const expectedOverheadPct = (expectedOverheadBytes / plaintextBytes) * 100.0;

  return { chunkCount, expectedOverheadBytes, expectedOverheadPct };
}

/**
 * Group encryption benchmark runs by payload size and compute throughput distributions.
 */
export function groupEncryptionBenchmarks(
  runs: EncryptionBenchmarkRun[]
): EncryptionTierSummary[] {
  const groups = new Map<number, EncryptionBenchmarkRun[]>();

  for (const r of runs) {
    if (!groups.has(r.plaintext_bytes)) {
      groups.set(r.plaintext_bytes, []);
    }
    groups.get(r.plaintext_bytes)!.push(r);
  }

  const summaries: EncryptionTierSummary[] = [];

  for (const [bytes, groupRuns] of groups.entries()) {
    const measured = groupRuns.filter(r => !r.is_warmup);
    const encThroughputs = measured.map(r => r.encryption_mb_s);
    const decThroughputs = measured.map(r => r.decryption_mb_s);
    const rep0 = groupRuns[0];

    let tierLabel = `${(bytes / 1_000_000).toFixed(0)}MB`;
    if (bytes >= 900_000_000) tierLabel = '1GB';

    summaries.push({
      tierLabel,
      plaintextBytes: bytes,
      ciphertextBytes: rep0.ciphertext_bytes,
      overheadBytes: rep0.overhead_bytes,
      overheadPct: rep0.overhead_pct,
      chunkSize: rep0.chunk_size,
      chunkCount: Math.ceil(bytes / rep0.chunk_size),
      encryptionThroughputMBs: {
        mean: computeMean(encThroughputs),
        median: computeMedian(encThroughputs),
        stdDev: computeSampleStdDev(encThroughputs),
        max: encThroughputs.length > 0 ? Math.max(...encThroughputs) : 0
      },
      decryptionThroughputMBs: {
        mean: computeMean(decThroughputs),
        median: computeMedian(decThroughputs),
        stdDev: computeSampleStdDev(decThroughputs),
        max: decThroughputs.length > 0 ? Math.max(...decThroughputs) : 0
      },
      integrityVerifiedCount: groupRuns.filter(r => r.sha256_verified).length,
      totalMeasuredRuns: measured.length
    });
  }

  return summaries.sort((a, b) => a.plaintextBytes - b.plaintextBytes);
}
