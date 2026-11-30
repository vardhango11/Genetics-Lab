/**
 * src/lib/crypto/webCrypto.ts
 *
 * Browser-native Web Cryptography API wrapper for AES-128-GCM operations.
 * Implements genuine authenticated encryption, fresh nonce generation,
 * tag separation, and error handling for tampering detection.
 *
 * Strict Security Principles:
 * - Genuine Web Crypto API (crypto.subtle & crypto.getRandomValues).
 * - Fresh 96-bit nonce for every single encryption operation (prevents nonce-reuse catastrophes).
 * - Demonstration keys remain strictly in transient application memory (never persisted to localStorage/sessionStorage/logs).
 * - Zero network transmission of plaintext, keys, or ciphertext.
 */

export interface EncryptionResult {
  ciphertext: Uint8Array;
  tag: Uint8Array;
  nonce: Uint8Array;
  plaintextByteCount: number;
  durationMs: number;
}

export interface DecryptionResult {
  plaintext: string;
  durationMs: number;
  verified: boolean;
}

/**
 * Check whether Web Cryptography API (subtle) is available in current execution context.
 */
export function isWebCryptoSupported(): boolean {
  if (typeof window !== 'undefined' && window.crypto && window.crypto.subtle) {
    return true;
  }
  if (typeof globalThis !== 'undefined' && globalThis.crypto && globalThis.crypto.subtle) {
    return true;
  }
  return false;
}

/**
 * Get the active crypto instance across browser or Node environments.
 */
function getCrypto(): Crypto {
  if (typeof window !== 'undefined' && window.crypto) {
    return window.crypto;
  }
  if (typeof globalThis !== 'undefined' && globalThis.crypto) {
    return globalThis.crypto;
  }
  throw new Error('Web Cryptography API is not available in this environment');
}

/**
 * Generate a fresh 128-bit AES-GCM demonstration key.
 */
export async function generateAesKey(): Promise<CryptoKey> {
  const crypto = getCrypto();
  return crypto.subtle.generateKey(
    {
      name: 'AES-GCM',
      length: 128, // 128-bit AES
    },
    true, // extractable for educational inspection
    ['encrypt', 'decrypt']
  );
}

/**
 * Generate a cryptographically secure 96-bit (12-byte) random nonce (IV).
 */
export function generateNonce(): Uint8Array {
  const crypto = getCrypto();
  const nonce = new Uint8Array(12);
  crypto.getRandomValues(nonce);
  return nonce;
}

/**
 * Convert Uint8Array bytes to hexadecimal string.
 */
export function bytesToHex(bytes: Uint8Array): string {
  return Array.from(bytes)
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

/**
 * Convert hexadecimal string to Uint8Array bytes.
 */
export function hexToBytes(hex: string): Uint8Array {
  const cleaned = hex.trim().replace(/\s+/g, '');
  if (cleaned.length % 2 !== 0) {
    throw new Error('Invalid hexadecimal string: length must be even');
  }
  const bytes = new Uint8Array(cleaned.length / 2);
  for (let i = 0; i < cleaned.length; i += 2) {
    const val = parseInt(cleaned.substring(i, i + 2), 16);
    if (Number.isNaN(val)) {
      throw new Error(`Invalid hexadecimal character at index ${i}`);
    }
    bytes[i / 2] = val;
  }
  return bytes;
}

/**
 * Convert Uint8Array bytes to Base64 string.
 */
export function bytesToBase64(bytes: Uint8Array): string {
  let binary = '';
  const len = bytes.byteLength;
  for (let i = 0; i < len; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  if (typeof btoa !== 'undefined') {
    return btoa(binary);
  }
  // Node fallback
  return Buffer.from(binary, 'binary').toString('base64');
}

/**
 * Convert Base64 string to Uint8Array bytes.
 */
export function base64ToBytes(b64: string): Uint8Array {
  let binary: string;
  if (typeof atob !== 'undefined') {
    binary = atob(b64.trim());
  } else {
    // Node fallback
    binary = Buffer.from(b64.trim(), 'base64').toString('binary');
  }
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

/**
 * Encode string into UTF-8 bytes.
 */
export function stringToUtf8Bytes(str: string): Uint8Array {
  return new TextEncoder().encode(str);
}

/**
 * Decode UTF-8 bytes into string.
 */
export function utf8BytesToString(bytes: Uint8Array): string {
  return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
}

/**
 * Export a CryptoKey to raw hexadecimal representation for demonstration inspection.
 */
export async function exportKeyToHex(key: CryptoKey): Promise<string> {
  const crypto = getCrypto();
  const raw = await crypto.subtle.exportKey('raw', key);
  return bytesToHex(new Uint8Array(raw));
}

/**
 * Export a CryptoKey to Base64 representation.
 */
export async function exportKeyToBase64(key: CryptoKey): Promise<string> {
  const crypto = getCrypto();
  const raw = await crypto.subtle.exportKey('raw', key);
  return bytesToBase64(new Uint8Array(raw));
}

/**
 * Import a 128-bit key from raw bytes (used for testing and known-answer vectors).
 */
export async function importKeyFromRaw(rawBytes: Uint8Array): Promise<CryptoKey> {
  const crypto = getCrypto();
  if (rawBytes.length !== 16) {
    throw new Error(`Invalid key length: expected 16 bytes (128 bits), got ${rawBytes.length}`);
  }
  return crypto.subtle.importKey(
    'raw',
    rawBytes as unknown as BufferSource,
    { name: 'AES-GCM' },
    true,
    ['encrypt', 'decrypt']
  );
}

/**
 * Import a key from hexadecimal string.
 */
export async function importKeyFromHex(hex: string): Promise<CryptoKey> {
  const bytes = hexToBytes(hex);
  return importKeyFromRaw(bytes);
}

/**
 * Encrypt plaintext using genuine browser Web Cryptography API AES-128-GCM.
 * Automatically separates the 16-byte authentication tag from ciphertext.
 */
export async function encryptAesGcm(
  key: CryptoKey,
  plaintext: string,
  nonce: Uint8Array,
  additionalData?: Uint8Array
): Promise<EncryptionResult> {
  const crypto = getCrypto();
  if (nonce.length !== 12) {
    throw new Error(`Invalid nonce size: expected 12 bytes (96 bits), got ${nonce.length}`);
  }

  const plaintextBytes = stringToUtf8Bytes(plaintext);
  const start = performance.now();

  const encryptParams: AesGcmParams = {
    name: 'AES-GCM',
    iv: nonce as unknown as BufferSource,
    tagLength: 128, // 128-bit authentication tag
  };
  if (additionalData && additionalData.length > 0) {
    encryptParams.additionalData = additionalData as unknown as BufferSource;
  }

  const encryptedBuffer = await crypto.subtle.encrypt(
    encryptParams,
    key,
    plaintextBytes as unknown as BufferSource
  );

  const durationMs = Math.max(0.01, performance.now() - start);
  const fullBytes = new Uint8Array(encryptedBuffer);

  // Web Crypto returns [ciphertext || 16-byte tag]
  const tagLengthBytes = 16;
  const ciphertext = fullBytes.slice(0, fullBytes.length - tagLengthBytes);
  const tag = fullBytes.slice(fullBytes.length - tagLengthBytes);

  return {
    ciphertext,
    tag,
    nonce,
    plaintextByteCount: plaintextBytes.length,
    durationMs,
  };
}

/**
 * Decrypt and authenticate ciphertext using genuine Web Cryptography API AES-128-GCM.
 * Throws an informative error if integrity check fails (GMAC tag mismatch).
 */
export async function decryptAesGcm(
  key: CryptoKey,
  ciphertext: Uint8Array,
  tag: Uint8Array,
  nonce: Uint8Array,
  additionalData?: Uint8Array
): Promise<DecryptionResult> {
  const crypto = getCrypto();
  if (nonce.length !== 12) {
    throw new Error(`Invalid nonce size: expected 12 bytes, got ${nonce.length}`);
  }
  if (tag.length !== 16) {
    throw new Error(`Invalid tag size: expected 16 bytes (128 bits), got ${tag.length}`);
  }

  // Re-combine ciphertext and tag for Web Crypto subtle.decrypt
  const combined = new Uint8Array(ciphertext.length + tag.length);
  combined.set(ciphertext, 0);
  combined.set(tag, ciphertext.length);

  const start = performance.now();

  try {
    const decryptParams: AesGcmParams = {
      name: 'AES-GCM',
      iv: nonce as unknown as BufferSource,
      tagLength: 128,
    };
    if (additionalData && additionalData.length > 0) {
      decryptParams.additionalData = additionalData as unknown as BufferSource;
    }

    const decryptedBuffer = await crypto.subtle.decrypt(
      decryptParams,
      key,
      combined as unknown as BufferSource
    );

    const durationMs = Math.max(0.01, performance.now() - start);
    const plaintext = utf8BytesToString(new Uint8Array(decryptedBuffer));

    return {
      plaintext,
      durationMs,
      verified: true,
    };
  } catch (err: unknown) {
    const error = err as Error;
    throw new Error(
      `Decryption and authentication failed: ${error.name || 'OperationError'}. ` +
      `The GMAC tag does not match the ciphertext, nonce, key, or associated data. ` +
      `No unauthenticated plaintext was released.`
    );
  }
}
