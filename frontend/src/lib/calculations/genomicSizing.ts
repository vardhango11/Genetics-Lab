/**
 * src/lib/calculations/genomicSizing.ts
 *
 * Genomic dataset sizing and GPU streaming chunk memory calculations.
 * Encapsulates the laboratory streaming execution architecture where variants
 * are processed in fixed batches of 512 SNPs to keep memory footprint bounded.
 */

export const GPU_STREAMING_CHUNK_SNPS = 512;

export interface GenotypeSizeBreakdown {
  samplesN: number;
  variantsM: number;
  totalObservations: number; // N * M
  raw8BitBytes: number; // N * M
  packed2BitBytes: number; // ceil(N / 4) * M
  float32Bytes: number; // N * M * 4
  // Chunk streaming metrics (based on 512 SNPs per chunk)
  chunkSizeSnps: number;
  totalChunks: number; // ceil(M / 512)
  chunkFloat32Bytes: number; // N * 512 * 4
  doubleBufferBytes: number; // 2 * N * 512 * 4
  workloadToChunkRatio: number; // float32Bytes / chunkFloat32Bytes
}

export interface WorkloadPreset {
  id: string;
  name: string;
  samplesN: number;
  variantsM: number;
  description: string;
  isLabBenchmarked: boolean;
}

export const WORKLOAD_PRESETS: WorkloadPreset[] = [
  {
    id: '10mb',
    name: '10 MB Baseline',
    samplesN: 2048,
    variantsM: 1221,
    description: 'Decimal baseline cohort (N=2,048, M=1,221 variants, 10.0 MB float32)',
    isLabBenchmarked: true,
  },
  {
    id: '100mb',
    name: '100 MB Tier',
    samplesN: 2048,
    variantsM: 12207,
    description: 'Small cohort benchmark (N=2,048, M=12,207 variants, 100.0 MB float32)',
    isLabBenchmarked: true,
  },
  {
    id: '250mb',
    name: '250 MB Tier',
    samplesN: 2048,
    variantsM: 30518,
    description: 'Medium cohort benchmark (N=2,048, M=30,518 variants, 250.0 MB float32)',
    isLabBenchmarked: true,
  },
  {
    id: '1gb',
    name: '1 GB Reference',
    samplesN: 2048,
    variantsM: 122070,
    description: 'Standard research workload (N=2,048, M=122,070 variants, 1.0 GB float32)',
    isLabBenchmarked: true,
  },
  {
    id: '4gb',
    name: '4 GB Benchmark (New)',
    samplesN: 2048,
    variantsM: 488281,
    description: 'Base-paper scaling tier (N=2,048, M=488,281 variants, 4.0 GB float32)',
    isLabBenchmarked: true,
  },
  {
    id: '10gb',
    name: '10 GB High-Throughput',
    samplesN: 2048,
    variantsM: 1220703,
    description: 'Historical streaming benchmark (N=2,048, M=1,220,703 variants, 10.0 GB float32)',
    isLabBenchmarked: true,
  },
  {
    id: '16gb',
    name: '16 GB Workload (New)',
    samplesN: 2048,
    variantsM: 1953125,
    description: 'Base-paper comparison tier (N=2,048, M=1,953,125 variants, 16.0 GB float32)',
    isLabBenchmarked: true,
  },
  {
    id: '32gb',
    name: '32 GB Stress (New)',
    samplesN: 2048,
    variantsM: 3906250,
    description: 'Out-of-core stress workload (N=2,048, M=3,906,250 variants, 32.0 GB float32)',
    isLabBenchmarked: true,
  },
  {
    id: '50gb',
    name: '50 GB Large-Scale (Authoritative)',
    samplesN: 2048,
    variantsM: 6103516,
    description: 'Authoritative laboratory large-scale benchmark (N=2,048, M=6,103,516 variants, 50.0 GB float32)',
    isLabBenchmarked: true,
  },
  {
    id: '50gb_cohort',
    name: '50 GB High-Cohort (Hypothetical)',
    samplesN: 16384,
    variantsM: 762939,
    description: 'Hypothetical high-sample stress configuration (N=16,384, M=762,939 variants, 50.0 GB float32)',
    isLabBenchmarked: false,
  },
];

/**
 * Compute genotype matrix memory requirements and chunk streaming specifications.
 */
export function computeGenotypeSizing(
  samplesN: number,
  variantsM: number,
  chunkSizeSnps: number = GPU_STREAMING_CHUNK_SNPS
): GenotypeSizeBreakdown {
  const safeN = Math.max(1, Math.round(samplesN));
  const safeM = Math.max(1, Math.round(variantsM));
  const safeChunk = Math.max(1, Math.round(chunkSizeSnps));

  const totalObservations = safeN * safeM;
  const raw8BitBytes = totalObservations; // 1 byte per genotype
  const packed2BitBytes = Math.ceil(safeN / 4.0) * safeM; // 4 genotypes per byte
  const float32Bytes = totalObservations * 4; // 4 bytes per float32

  const totalChunks = Math.ceil(safeM / safeChunk);
  const chunkFloat32Bytes = safeN * safeChunk * 4;
  const doubleBufferBytes = chunkFloat32Bytes * 2;
  const workloadToChunkRatio = float32Bytes / chunkFloat32Bytes;

  return {
    samplesN: safeN,
    variantsM: safeM,
    totalObservations,
    raw8BitBytes,
    packed2BitBytes,
    float32Bytes,
    chunkSizeSnps: safeChunk,
    totalChunks,
    chunkFloat32Bytes,
    doubleBufferBytes,
    workloadToChunkRatio,
  };
}

/**
 * Format bytes into human-readable binary or decimal units.
 */
export function formatMemoryBytes(bytes: number, precision = 2): string {
  if (bytes < 1024) return `${bytes} B`;
  const kibi = 1024;
  const mebi = 1024 * 1024;
  const gibi = 1024 * 1024 * 1024;

  if (bytes < mebi) {
    return `${(bytes / kibi).toFixed(precision)} KiB`;
  } else if (bytes < gibi) {
    return `${(bytes / mebi).toFixed(precision)} MiB`;
  } else {
    return `${(bytes / gibi).toFixed(precision)} GiB`;
  }
}
