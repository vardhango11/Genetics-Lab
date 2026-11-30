/**
 * src/lib/crypto/container.ts
 *
 * Authoritative Binary Container Specification for .gwasenc v1 Files.
 * Derived directly from privacy/container_format.py and privacy/crypto_engine.py.
 *
 * Layout:
 * [00..07] Magic Bytes: b"GWASENC1" (8 bytes)
 * [08..09] Header Body Length: uint16 big-endian (2 bytes)
 * Header Body:
 *   [00..01] Version: uint16 (1)
 *   [02..03] Cipher Suite ID: uint16 (1 = AES-128-GCM)
 *   [04..07] Chunk Size (bytes): uint32
 *   [08..11] Chunk Count: uint32
 *   [12..19] Plaintext Length: uint64
 *   [20..21] Dataset ID Length: uint16
 *   [..]     Dataset ID: UTF-8 bytes (max 256 bytes)
 *   [..]     Role Length: uint16
 *   [..]     Role: UTF-8 bytes (max 256 bytes)
 * Header Crypto:
 *   [..]     Header Nonce: 12 bytes (96 bits)
 *   [..]     Header Tag: 16 bytes (128 bits)
 * Data Chunks (Repeated `Chunk Count` times):
 *   [00..03] Chunk Index: uint32 (4 bytes)
 *   [04..15] Chunk Nonce: 12 bytes (96 bits)
 *   [16..19] Ciphertext Length: uint32 (4 bytes)
 *   [20..]   Ciphertext Payload (chunk_len bytes)
 *   [..]     Chunk GMAC Tag: 16 bytes (128 bits)
 */

export const CONTAINER_MAGIC = 'GWASENC1';
export const CONTAINER_FORMAT_VERSION = 1;
export const CIPHER_SUITE_AES_128_GCM = 1;

export const NONCE_SIZE_BYTES = 12; // 96-bit nonce
export const TAG_SIZE_BYTES = 16;   // 128-bit authentication tag
export const KEY_SIZE_BYTES = 16;   // 128-bit symmetric key

export const DEFAULT_CHUNK_SIZE_BYTES = 4 * 1024 * 1024; // 4 MiB (4,194,304 bytes)
export const CHUNK_FRAMING_OVERHEAD_BYTES = 36; // 4B index + 12B nonce + 4B len + 16B tag

export interface ContainerOverheadBreakdown {
  plaintextBytes: number;
  chunkSizeBytes: number;
  chunkCount: number;
  headerSizeBytes: number;
  headerBodySizeBytes: number;
  chunkFramingBytes: number;
  totalOverheadBytes: number;
  totalContainerBytes: number;
  overheadPct: number;
  datasetId: string;
  fileRole: string;
}

/**
 * Calculate mathematically exact container framing overhead matching container_format.py.
 */
export function calculateContainerOverhead(
  plaintextBytes: number,
  chunkSizeBytes: number = DEFAULT_CHUNK_SIZE_BYTES,
  datasetId: string = 'crypto_bench',
  fileRole: string = 'benchmark_payload'
): ContainerOverheadBreakdown {
  const safePlaintext = Math.max(0, Math.round(plaintextBytes));
  const safeChunk = Math.max(1024, Math.round(chunkSizeBytes));

  // Chunk count is ceil(plaintext / chunkSize), or 0 for empty file
  const chunkCount = safePlaintext === 0 ? 0 : Math.ceil(safePlaintext / safeChunk);

  // Header body = version(2) + suite(2) + chunkSize(4) + chunkCount(4) + plaintextLen(8) + dsLen(2) + dsBytes + roleLen(2) + roleBytes
  const dsByteLen = new TextEncoder().encode(datasetId).length;
  const roleByteLen = new TextEncoder().encode(fileRole).length;
  const headerBodySizeBytes = 20 + 2 + dsByteLen + 2 + roleByteLen;

  // Header total = magic(8) + bodyLen(2) + body + nonce(12) + tag(16) = 38 + body
  const headerSizeBytes = 8 + 2 + headerBodySizeBytes + NONCE_SIZE_BYTES + TAG_SIZE_BYTES;

  // Per-chunk framing = 4 (index) + 12 (nonce) + 4 (ciphertext_len) + 16 (tag) = 36 bytes
  const chunkFramingBytes = chunkCount * CHUNK_FRAMING_OVERHEAD_BYTES;

  const totalOverheadBytes = headerSizeBytes + chunkFramingBytes;
  const totalContainerBytes = safePlaintext + totalOverheadBytes;
  const overheadPct = safePlaintext > 0 ? (totalOverheadBytes / safePlaintext) * 100.0 : 0;

  return {
    plaintextBytes: safePlaintext,
    chunkSizeBytes: safeChunk,
    chunkCount,
    headerSizeBytes,
    headerBodySizeBytes,
    chunkFramingBytes,
    totalOverheadBytes,
    totalContainerBytes,
    overheadPct,
    datasetId,
    fileRole,
  };
}

export interface ContainerFieldDescriptor {
  id: string;
  section: 'header' | 'chunk';
  name: string;
  byteOffset: string;
  byteSize: number | string;
  type: string;
  description: string;
  isPlaintext: boolean;
  isAuthenticated: boolean;
}

export const CONTAINER_HEADER_FIELDS: ContainerFieldDescriptor[] = [
  {
    id: 'magic',
    section: 'header',
    name: 'Magic Bytes',
    byteOffset: '00..07',
    byteSize: 8,
    type: 'ASCII (8B)',
    description: 'Format identifier: b"GWASENC1" for format validation and sanity checks.',
    isPlaintext: true,
    isAuthenticated: false,
  },
  {
    id: 'body_len',
    section: 'header',
    name: 'Header Body Length',
    byteOffset: '08..09',
    byteSize: 2,
    type: 'uint16 BE',
    description: 'Length of canonical serialized header body (max 32 KiB).',
    isPlaintext: true,
    isAuthenticated: false,
  },
  {
    id: 'version',
    section: 'header',
    name: 'Format Version',
    byteOffset: '10..11',
    byteSize: 2,
    type: 'uint16 BE',
    description: 'Container specification version (1 for current specification).',
    isPlaintext: true,
    isAuthenticated: true,
  },
  {
    id: 'cipher_suite',
    section: 'header',
    name: 'Cipher Suite ID',
    byteOffset: '12..13',
    byteSize: 2,
    type: 'uint16 BE',
    description: 'Cryptographic suite selector: 1 = AES-128-GCM (NIST SP 800-38D).',
    isPlaintext: true,
    isAuthenticated: true,
  },
  {
    id: 'chunk_size',
    section: 'header',
    name: 'Chunk Size',
    byteOffset: '14..17',
    byteSize: 4,
    type: 'uint32 BE',
    description: 'Maximum plaintext chunk payload size (default 4 MiB = 4,194,304 bytes).',
    isPlaintext: true,
    isAuthenticated: true,
  },
  {
    id: 'chunk_count',
    section: 'header',
    name: 'Total Chunk Count',
    byteOffset: '18..21',
    byteSize: 4,
    type: 'uint32 BE',
    description: 'Total data chunks in container. Used for streaming truncation detection.',
    isPlaintext: true,
    isAuthenticated: true,
  },
  {
    id: 'plaintext_len',
    section: 'header',
    name: 'Total Plaintext Length',
    byteOffset: '22..29',
    byteSize: 8,
    type: 'uint64 BE',
    description: 'Exact unpadded plaintext length in bytes.',
    isPlaintext: true,
    isAuthenticated: true,
  },
  {
    id: 'dataset_id',
    section: 'header',
    name: 'Dataset ID',
    byteOffset: '30..var',
    byteSize: '2 + len',
    type: 'uint16 + UTF-8',
    description: 'Dataset provenance identifier (e.g. synthetic_10mb or cohort study ID).',
    isPlaintext: true,
    isAuthenticated: true,
  },
  {
    id: 'file_role',
    section: 'header',
    name: 'File Role',
    byteOffset: 'var..var',
    byteSize: '2 + len',
    type: 'uint16 + UTF-8',
    description: 'Genomic file role: genotypes, phenotypes, or covariates.',
    isPlaintext: true,
    isAuthenticated: true,
  },
  {
    id: 'header_nonce',
    section: 'header',
    name: 'Header Nonce (IV)',
    byteOffset: 'var..+12B',
    byteSize: 12,
    type: 'Bytes (96 bits)',
    description: 'Fresh cryptographically random nonce used for GMAC header authentication.',
    isPlaintext: true,
    isAuthenticated: false,
  },
  {
    id: 'header_tag',
    section: 'header',
    name: 'Header GMAC Tag',
    byteOffset: '+12B..+16B',
    byteSize: 16,
    type: 'Bytes (128 bits)',
    description: 'Galois MAC tag over AAD b"GWASENC_HEADER_V1:" + serialized body.',
    isPlaintext: true,
    isAuthenticated: true,
  },
];

export const CONTAINER_CHUNK_FIELDS: ContainerFieldDescriptor[] = [
  {
    id: 'chunk_index',
    section: 'chunk',
    name: 'Chunk Index',
    byteOffset: '00..03',
    byteSize: 4,
    type: 'uint32 BE',
    description: 'Zero-based sequential chunk sequence index (0 .. K-1) for reorder detection.',
    isPlaintext: true,
    isAuthenticated: true,
  },
  {
    id: 'chunk_nonce',
    section: 'chunk',
    name: 'Chunk Nonce (IV)',
    byteOffset: '04..15',
    byteSize: 12,
    type: 'Bytes (96 bits)',
    description: 'Cryptographically unique 96-bit random nonce for this individual chunk.',
    isPlaintext: true,
    isAuthenticated: false,
  },
  {
    id: 'ciphertext_len',
    section: 'chunk',
    name: 'Ciphertext Length',
    byteOffset: '16..19',
    byteSize: 4,
    type: 'uint32 BE',
    description: 'Length of chunk payload in bytes (chunk_plaintext_len + 16B tag).',
    isPlaintext: true,
    isAuthenticated: true,
  },
  {
    id: 'ciphertext_payload',
    section: 'chunk',
    name: 'Ciphertext Payload',
    byteOffset: '20..var',
    byteSize: 'Variable (≤ 4 MiB)',
    type: 'Bytes',
    description: 'AES-128-GCM encrypted byte stream representing serialized genomic matrix.',
    isPlaintext: false,
    isAuthenticated: true,
  },
  {
    id: 'chunk_tag',
    section: 'chunk',
    name: 'Chunk GMAC Tag',
    byteOffset: 'var..+16B',
    byteSize: 16,
    type: 'Bytes (128 bits)',
    description: '128-bit authentication tag over chunk ciphertext and binding AAD.',
    isPlaintext: true,
    isAuthenticated: true,
  },
];
