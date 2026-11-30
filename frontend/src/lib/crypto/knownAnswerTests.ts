/**
 * src/lib/crypto/knownAnswerTests.ts
 *
 * NIST SP 800-38D AES-128-GCM Known-Answer Test Vectors.
 * Reference: National Institute of Standards and Technology (NIST)
 * Cryptographic Algorithm Validation Program (CAVP).
 */

import { hexToBytes, bytesToHex, importKeyFromRaw } from './webCrypto';

export interface KnownAnswerTestVector {
  id: string;
  description: string;
  keyHex: string;
  ivHex: string;
  plaintextHex: string;
  aadHex?: string;
  ciphertextHex: string;
  tagHex: string;
}

/**
 * Standard NIST SP 800-38D AES-128-GCM test vectors.
 */
export const NIST_AES_128_GCM_TEST_VECTORS: KnownAnswerTestVector[] = [
  {
    id: 'nist-case-1',
    description: 'NIST SP 800-38D Test Case 1: Empty plaintext and empty AAD',
    keyHex: '00000000000000000000000000000000',
    ivHex: '000000000000000000000000',
    plaintextHex: '',
    aadHex: '',
    ciphertextHex: '',
    tagHex: '58e2fccefa7e3061367f1d57a4e7455a',
  },
  {
    id: 'nist-case-2',
    description: 'NIST SP 800-38D Test Case 2: 16-byte zero block plaintext',
    keyHex: '00000000000000000000000000000000',
    ivHex: '000000000000000000000000',
    plaintextHex: '00000000000000000000000000000000',
    aadHex: '',
    ciphertextHex: '0388dace60b6a392f328c2b971b2fe78',
    tagHex: 'ab6e47d42cec13bdf53a67b21257bddf',
  },
  {
    id: 'nist-case-4',
    description: 'NIST SP 800-38D Test Case 4: 64-byte payload with non-zero key/iv',
    keyHex: 'feffe9928665731c6d6a8f9467308308',
    ivHex: 'cafebabefacedbaddecaf888',
    plaintextHex:
      'd9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b391aafd255',
    aadHex: '',
    ciphertextHex:
      '42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091473f5985',
    tagHex: '4d5c2af327cd64a62cf35abd2ba6fab4',
  },
];

/**
 * Run verification of NIST known answer test vectors using browser Web Crypto.
 */
export async function verifyNistTestVector(
  vector: KnownAnswerTestVector
): Promise<{ passed: boolean; error?: string }> {
  try {
    const keyBytes = hexToBytes(vector.keyHex);
    const ivBytes = hexToBytes(vector.ivHex);
    const ptBytes = hexToBytes(vector.plaintextHex);
    const aadBytes = vector.aadHex ? hexToBytes(vector.aadHex) : undefined;

    const cryptoKey = await importKeyFromRaw(keyBytes);

    const encryptParams: AesGcmParams = {
      name: 'AES-GCM',
      iv: ivBytes as unknown as BufferSource,
      tagLength: 128,
    };
    if (aadBytes && aadBytes.length > 0) {
      encryptParams.additionalData = aadBytes as unknown as BufferSource;
    }

    const encrypted = await (typeof window !== 'undefined' ? window.crypto : globalThis.crypto).subtle.encrypt(
      encryptParams,
      cryptoKey,
      ptBytes as unknown as BufferSource
    );

    const fullBytes = new Uint8Array(encrypted);
    const ct = fullBytes.slice(0, fullBytes.length - 16);
    const tag = fullBytes.slice(fullBytes.length - 16);

    const actualCtHex = bytesToHex(ct);
    const actualTagHex = bytesToHex(tag);

    if (actualCtHex !== vector.ciphertextHex) {
      return {
        passed: false,
        error: `Ciphertext mismatch: expected ${vector.ciphertextHex}, got ${actualCtHex}`,
      };
    }
    if (actualTagHex !== vector.tagHex) {
      return {
        passed: false,
        error: `Authentication tag mismatch: expected ${vector.tagHex}, got ${actualTagHex}`,
      };
    }

    return { passed: true };
  } catch (err: unknown) {
    return { passed: false, error: (err as Error).message };
  }
}
