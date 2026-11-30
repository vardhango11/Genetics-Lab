/**
 * src/components/encryption/EncryptionPlayground.tsx
 *
 * Interactive AES-128-GCM Browser Cryptography Laboratory.
 * Executes genuine in-browser Web Cryptography API operations (crypto.subtle).
 * Demonstrates authenticated symmetric encryption, fresh nonce generation,
 * tag separation, and real-time GMAC tamper detection.
 */

import React, { useState, useEffect, useCallback, useMemo } from 'react';
import {
  KeyRound,
  ShieldCheck,
  ShieldAlert,
  Lock,
  Unlock,
  RefreshCw,
  Copy,
  Check,
  Eye,
  EyeOff,
  AlertTriangle,
  RotateCcw,
} from 'lucide-react';
import { Card } from '@/components/ui/Card';
import { Button } from '@/components/ui/Button';
import { Badge } from '@/components/ui/Badge';
import {
  isWebCryptoSupported,
  generateAesKey,
  generateNonce,
  exportKeyToHex,
  exportKeyToBase64,
  bytesToHex,
  bytesToBase64,
  stringToUtf8Bytes,
  encryptAesGcm,
  decryptAesGcm,
  type EncryptionResult,
} from '@/lib/crypto/webCrypto';

const DEFAULT_SAMPLE_PLAINTEXT = 'Genetic Lab — Research demonstration';

type EncodingFormat = 'hex' | 'base64';
type TamperTarget = 'ciphertext' | 'tag' | 'nonce' | 'key';

export interface EncryptionPlaygroundProps {
  className?: string;
}

export const EncryptionPlayground: React.FC<EncryptionPlaygroundProps> = ({ className = '' }) => {
  // Environment support check initialized directly
  const [supported] = useState<boolean>(() => isWebCryptoSupported());

  // Playground state
  const [plaintext, setPlaintext] = useState<string>(DEFAULT_SAMPLE_PLAINTEXT);
  const [key, setKey] = useState<CryptoKey | null>(null);
  const [keyHex, setKeyHex] = useState<string>('');
  const [keyBase64, setKeyBase64] = useState<string>('');
  const [showKey, setShowKey] = useState<boolean>(false);
  const [encodingFormat, setEncodingFormat] = useState<EncodingFormat>('hex');

  // Encryption results
  const [encResult, setEncResult] = useState<EncryptionResult | null>(null);
  const [isEncrypting, setIsEncrypting] = useState<boolean>(false);

  // Decryption state
  const [recoveredText, setRecoveredText] = useState<string | null>(null);
  const [decryptDurationMs, setDecryptDurationMs] = useState<number | null>(null);
  const [isDecrypting, setIsDecrypting] = useState<boolean>(false);
  const [authError, setAuthError] = useState<string | null>(null);

  // Tamper lab state
  const [tamperTarget, setTamperTarget] = useState<TamperTarget>('ciphertext');
  const [isTampering, setIsTampering] = useState<boolean>(false);

  // Copy feedback
  const [copiedField, setCopiedField] = useState<string | null>(null);

  // Initialize a fresh demonstration key on first render
  useEffect(() => {
    let ignore = false;
    async function init() {
      if (supported) {
        try {
          const newKey = await generateAesKey();
          if (!ignore) {
            const hex = await exportKeyToHex(newKey);
            const b64 = await exportKeyToBase64(newKey);
            setKey(newKey);
            setKeyHex(hex);
            setKeyBase64(b64);
          }
        } catch (err: unknown) {
          console.error('Initial key generation failed:', err);
        }
      }
    }
    void init();
    return () => {
      ignore = true;
    };
  }, [supported]);

  const handleGenerateKey = useCallback(async () => {
    try {
      const newKey = await generateAesKey();
      const hex = await exportKeyToHex(newKey);
      const b64 = await exportKeyToBase64(newKey);
      setKey(newKey);
      setKeyHex(hex);
      setKeyBase64(b64);
      // Invalidate existing ciphertexts created with previous key
      setEncResult(null);
      setRecoveredText(null);
      setAuthError(null);
    } catch (err: unknown) {
      console.error('Key generation failed:', err);
    }
  }, []);

  // Byte count of current plaintext
  const plaintextByteCount = useMemo(() => {
    return stringToUtf8Bytes(plaintext).length;
  }, [plaintext]);

  // Copy helper
  const handleCopy = (text: string, fieldId: string) => {
    if (!text) return;
    void navigator.clipboard.writeText(text);
    setCopiedField(fieldId);
    setTimeout(() => {
      setCopiedField((prev) => (prev === fieldId ? null : prev));
    }, 2000);
  };

  // Perform genuine encryption
  const handleEncrypt = async () => {
    if (!key || plaintext.trim().length === 0) return;
    setIsEncrypting(true);
    setAuthError(null);
    setRecoveredText(null);

    try {
      // Fresh 96-bit nonce generated for EVERY single encryption operation
      const nonce = generateNonce();
      const res = await encryptAesGcm(key, plaintext, nonce);
      setEncResult(res);
    } catch (err: unknown) {
      setAuthError((err as Error).message);
    } finally {
      setIsEncrypting(false);
    }
  };

  // Perform genuine authenticated decryption
  const handleDecrypt = async () => {
    if (!key || !encResult) return;
    setIsDecrypting(true);
    setAuthError(null);

    try {
      const res = await decryptAesGcm(
        key,
        encResult.ciphertext,
        encResult.tag,
        encResult.nonce
      );
      setRecoveredText(res.plaintext);
      setDecryptDurationMs(res.durationMs);
    } catch (err: unknown) {
      setRecoveredText(null);
      setAuthError((err as Error).message);
    } finally {
      setIsDecrypting(false);
    }
  };

  // Perform tamper demonstration
  const handleExecuteTamper = async () => {
    if (!key || !encResult) return;
    setIsTampering(true);
    setRecoveredText(null);
    setAuthError(null);

    try {
      let testCiphertext = new Uint8Array(encResult.ciphertext);
      let testTag = new Uint8Array(encResult.tag);
      let testNonce = new Uint8Array(encResult.nonce);
      let testKey = key;

      if (tamperTarget === 'ciphertext') {
        // Flip bit in first ciphertext byte
        testCiphertext = new Uint8Array(encResult.ciphertext);
        if (testCiphertext.length > 0) {
          testCiphertext[0] ^= 0x01;
        }
      } else if (tamperTarget === 'tag') {
        // Flip bit in authentication tag
        testTag = new Uint8Array(encResult.tag);
        testTag[0] ^= 0x01;
      } else if (tamperTarget === 'nonce') {
        // Corrupt nonce IV
        testNonce = new Uint8Array(encResult.nonce);
        testNonce[0] ^= 0x01;
      } else if (tamperTarget === 'key') {
        // Attempt decryption with a different random key
        testKey = await generateAesKey();
      }

      await decryptAesGcm(testKey, testCiphertext, testTag, testNonce);
      // If we reach here without error, authentication failed to catch it (should never happen)
      setAuthError('Anomaly: Decryption unexpectedly succeeded despite modification.');
    } catch (err: unknown) {
      // Genuine Web Crypto rejection
      setAuthError((err as Error).message);
    } finally {
      setIsTampering(false);
    }
  };

  // Reset entire playground
  const handleReset = () => {
    setPlaintext(DEFAULT_SAMPLE_PLAINTEXT);
    setEncResult(null);
    setRecoveredText(null);
    setAuthError(null);
    void handleGenerateKey();
  };

  if (!supported) {
    return (
      <Card className="p-6 bg-amber-50 dark:bg-amber-950/20 border-amber-300 dark:border-amber-800 text-amber-900 dark:text-amber-200">
        <div className="flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <h4 className="font-mono text-sm font-bold">Web Cryptography API Unavailable</h4>
            <p className="text-xs font-mono leading-relaxed">
              Browser-native cryptographic primitives (<code>crypto.subtle</code>) require a secure execution context (HTTPS or localhost). Please open Genetic Lab in a modern browser under a secure origin to activate the Encryption Playground.
            </p>
          </div>
        </div>
      </Card>
    );
  }

  // Active representations
  const ciphertextDisplay = encResult
    ? encodingFormat === 'hex'
      ? bytesToHex(encResult.ciphertext)
      : bytesToBase64(encResult.ciphertext)
    : '';

  const tagDisplay = encResult
    ? encodingFormat === 'hex'
      ? bytesToHex(encResult.tag)
      : bytesToBase64(encResult.tag)
    : '';

  const nonceDisplay = encResult
    ? encodingFormat === 'hex'
      ? bytesToHex(encResult.nonce)
      : bytesToBase64(encResult.nonce)
    : '';

  const activeKeyDisplay =
    encodingFormat === 'hex' ? keyHex : keyBase64;

  return (
    <div className={`space-y-6 ${className}`}>
      {/* 1. Cryptographic Configuration Ribbon */}
      <Card className="p-4 md:p-5 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-neutral-200 dark:border-neutral-800 pb-3">
          <div className="flex items-center gap-2">
            <KeyRound className="w-4 h-4 text-neutral-900 dark:text-neutral-100" />
            <h3 className="font-mono text-sm font-bold text-neutral-950 dark:text-neutral-50 uppercase tracking-wider">
              Demonstration Cipher Key & Format Controls
            </h3>
          </div>

          <div className="flex items-center gap-2">
            <span className="text-[11px] font-mono text-neutral-500">Output Encoding:</span>
            <div className="inline-flex rounded-md border border-neutral-200 dark:border-neutral-800 p-0.5 bg-neutral-50 dark:bg-neutral-950 text-xs font-mono">
              <button
                onClick={() => setEncodingFormat('hex')}
                className={`px-2.5 py-1 rounded transition-colors ${
                  encodingFormat === 'hex'
                    ? 'bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900 font-bold'
                    : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900'
                }`}
              >
                Hexadecimal
              </button>
              <button
                onClick={() => setEncodingFormat('base64')}
                className={`px-2.5 py-1 rounded transition-colors ${
                  encodingFormat === 'base64'
                    ? 'bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900 font-bold'
                    : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900'
                }`}
              >
                Base64
              </button>
            </div>
          </div>
        </div>

        {/* Key Display and Action Row */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-center">
          <div className="lg:col-span-8 flex flex-col sm:flex-row items-stretch sm:items-center gap-2">
            <div className="flex-1 font-mono text-xs px-3 py-2 rounded border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950/60 text-neutral-900 dark:text-neutral-100 overflow-x-auto whitespace-nowrap">
              <div className="flex items-center justify-between gap-2">
                <span className="text-neutral-400 select-none text-[10px] uppercase tracking-wider">
                  AES-128 Key (16B / 128-bit):
                </span>
                <span className="font-semibold">
                  {showKey ? activeKeyDisplay || 'Generating...' : '•'.repeat(32)}
                </span>
              </div>
            </div>

            <div className="flex items-center gap-1.5 shrink-0">
              <Button
                variant="outline"
                size="sm"
                onClick={() => setShowKey((v) => !v)}
                title={showKey ? 'Hide demonstration key' : 'Show demonstration key'}
                className="font-mono text-xs"
              >
                {showKey ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                <span className="ml-1.5">{showKey ? 'Hide' : 'Show'}</span>
              </Button>

              <Button
                variant="outline"
                size="sm"
                onClick={() => handleCopy(activeKeyDisplay, 'key')}
                className="font-mono text-xs"
              >
                {copiedField === 'key' ? (
                  <Check className="w-3.5 h-3.5 text-emerald-600" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
                <span className="ml-1.5">{copiedField === 'key' ? 'Copied' : 'Copy'}</span>
              </Button>
            </div>
          </div>

          <div className="lg:col-span-4 flex items-center justify-end gap-2">
            <Button
              variant="outline"
              size="sm"
              onClick={handleGenerateKey}
              className="font-mono text-xs w-full sm:w-auto"
            >
              <RefreshCw className="w-3.5 h-3.5 mr-1.5" />
              Generate Fresh Key
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={handleReset}
              className="font-mono text-xs text-neutral-500 hover:text-neutral-900"
              title="Reset all playground inputs and results"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </Button>
          </div>
        </div>

        <div className="text-[11px] font-mono text-neutral-500 flex flex-wrap items-center gap-x-4 gap-y-1 pt-1">
          <span>
            Storage: <strong>Transient Application Memory</strong> (never persisted in localStorage/logs)
          </span>
          <span>•</span>
          <span>
            Cryptographic Engine: <strong>Browser Native Web Cryptography API</strong>
          </span>
          <span>•</span>
          <span>
            Fresh IV/Nonce: <strong>96-bit CSPRNG per encryption</strong>
          </span>
        </div>
      </Card>

      {/* 2. Cryptographic Workflow Pipeline Diagram */}
      <Card className="p-4 bg-neutral-50/50 dark:bg-neutral-950/40 border-neutral-200 dark:border-neutral-800">
        <div className="text-[11px] font-mono uppercase tracking-wider text-neutral-400 mb-3 flex items-center justify-between">
          <span>AES-128-GCM Processing Pipeline Architecture</span>
          <span className="text-neutral-500">NIST SP 800-38D Standard</span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-5 gap-2 font-mono text-xs">
          {/* Step 1: Plaintext */}
          <div
            className={`p-3 rounded border text-center transition-all ${
              plaintext.length > 0
                ? 'border-neutral-900 dark:border-neutral-100 bg-white dark:bg-neutral-900 text-neutral-950 dark:text-neutral-50 font-medium'
                : 'border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-900/30 text-neutral-400'
            }`}
          >
            <div className="text-[10px] text-neutral-400 uppercase">Input Payload</div>
            <div className="font-bold mt-1">UTF-8 Plaintext</div>
            <div className="text-[10px] text-neutral-500 mt-0.5">{plaintextByteCount} Bytes</div>
          </div>

          {/* Step 2: Key & Nonce */}
          <div
            className={`p-3 rounded border text-center transition-all ${
              key
                ? 'border-neutral-900 dark:border-neutral-100 bg-white dark:bg-neutral-900 text-neutral-950 dark:text-neutral-50 font-medium'
                : 'border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-900/30 text-neutral-400'
            }`}
          >
            <div className="text-[10px] text-neutral-400 uppercase">Parameters</div>
            <div className="font-bold mt-1">Key + Nonce</div>
            <div className="text-[10px] text-neutral-500 mt-0.5">128-bit K • 96-bit IV</div>
          </div>

          {/* Step 3: Galois/Counter Engine */}
          <div
            className={`p-3 rounded border text-center transition-all ${
              encResult
                ? 'border-neutral-900 dark:border-neutral-100 bg-white dark:bg-neutral-900 text-neutral-950 dark:text-neutral-50 font-medium'
                : 'border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-900/30 text-neutral-400'
            }`}
          >
            <div className="text-[10px] text-neutral-400 uppercase">Cipher Primitive</div>
            <div className="font-bold mt-1">AES-GCM Engine</div>
            <div className="text-[10px] text-neutral-500 mt-0.5">CTR + GF(2¹²⁸) GMAC</div>
          </div>

          {/* Step 4: Ciphertext + GMAC Tag */}
          <div
            className={`p-3 rounded border text-center transition-all ${
              encResult
                ? 'border-neutral-900 dark:border-neutral-100 bg-white dark:bg-neutral-900 text-neutral-950 dark:text-neutral-50 font-medium'
                : 'border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-900/30 text-neutral-400'
            }`}
          >
            <div className="text-[10px] text-neutral-400 uppercase">Authenticated Output</div>
            <div className="font-bold mt-1">C + 16B Tag</div>
            <div className="text-[10px] text-neutral-500 mt-0.5">
              {encResult ? `${encResult.ciphertext.length + 16} Bytes` : 'Pending'}
            </div>
          </div>

          {/* Step 5: Verification & Decryption */}
          <div
            className={`p-3 rounded border text-center transition-all ${
              recoveredText
                ? 'border-emerald-600 dark:border-emerald-500 bg-emerald-50/50 dark:bg-emerald-950/20 text-emerald-950 dark:text-emerald-100 font-medium'
                : authError
                ? 'border-red-500 bg-red-50/50 dark:bg-red-950/20 text-red-950 dark:text-red-100'
                : 'border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-900/30 text-neutral-400'
            }`}
          >
            <div className="text-[10px] uppercase text-neutral-400">Integrity Check</div>
            <div className="font-bold mt-1">
              {recoveredText ? 'Tag Validated' : authError ? 'Tag Rejected' : 'Decryption'}
            </div>
            <div className="text-[10px] text-neutral-500 mt-0.5">
              {recoveredText ? 'Plaintext Released' : authError ? 'Zero Leakage' : 'Standby'}
            </div>
          </div>
        </div>
      </Card>

      {/* 3. Dual Split: Plaintext Input vs Ciphertext Output */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Left Column: Plaintext Input Area */}
        <Card className="p-4 md:p-5 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800 space-y-4">
          <div className="flex items-center justify-between border-b border-neutral-200 dark:border-neutral-800 pb-3">
            <div className="flex items-center gap-2">
              <Lock className="w-4 h-4 text-neutral-900 dark:text-neutral-100" />
              <h4 className="font-mono text-sm font-bold text-neutral-950 dark:text-neutral-50">
                Plaintext Genomic Demonstration Input
              </h4>
            </div>
            <div className="text-[11px] font-mono text-neutral-500">
              <span>{plaintext.length} chars</span> • <span>{plaintextByteCount} UTF-8 bytes</span>
            </div>
          </div>

          <div className="space-y-2">
            <textarea
              value={plaintext}
              onChange={(e) => {
                setPlaintext(e.target.value);
                setEncResult(null);
                setRecoveredText(null);
                setAuthError(null);
              }}
              rows={4}
              maxLength={2048}
              placeholder="Enter non-sensitive demonstration text for AES-128-GCM encryption..."
              className="w-full font-mono text-xs p-3 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-1 focus:ring-neutral-900 dark:focus:ring-neutral-100 resize-none leading-relaxed"
            />

            <div className="flex items-center justify-between text-xs font-mono">
              <span className="text-[11px] text-neutral-500 italic">
                Notice: Use educational non-sensitive text only.
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setPlaintext(DEFAULT_SAMPLE_PLAINTEXT);
                    setEncResult(null);
                    setRecoveredText(null);
                  }}
                  className="text-[11px] text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-200 underline"
                >
                  Restore Sample
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPlaintext('');
                    setEncResult(null);
                    setRecoveredText(null);
                  }}
                  className="text-[11px] text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-200 underline"
                >
                  Clear
                </button>
              </div>
            </div>
          </div>

          {/* Encrypt Action */}
          <Button
            onClick={handleEncrypt}
            disabled={isEncrypting || !key || plaintext.trim().length === 0}
            className="w-full font-mono text-xs"
          >
            {isEncrypting ? (
              <RefreshCw className="w-3.5 h-3.5 mr-2 animate-spin" />
            ) : (
              <ShieldCheck className="w-3.5 h-3.5 mr-2" />
            )}
            Encrypt with Genuine Web Crypto (AES-128-GCM)
          </Button>

          {/* Recovered Text confirmation if decryption succeeded */}
          {recoveredText && (
            <div className="p-3.5 rounded-lg border border-emerald-300 dark:border-emerald-800 bg-emerald-50 dark:bg-emerald-950/30 space-y-2">
              <div className="flex items-center justify-between text-xs font-mono text-emerald-800 dark:text-emerald-200">
                <span className="font-bold flex items-center gap-1.5">
                  <Check className="w-4 h-4 text-emerald-600" />
                  Authenticated Decryption Succeeded
                </span>
                <span>{decryptDurationMs?.toFixed(2)} ms</span>
              </div>
              <div className="font-mono text-xs p-2 rounded bg-white dark:bg-neutral-900 border border-emerald-200 dark:border-emerald-900 text-neutral-900 dark:text-neutral-100 break-words">
                {recoveredText}
              </div>
              <p className="text-[11px] font-mono text-emerald-700 dark:text-emerald-300">
                100% bitwise roundtrip match. Web Crypto verified GMAC tag before returning plaintext.
              </p>
            </div>
          )}
        </Card>

        {/* Right Column: Encrypted Output & Decrypt Actions */}
        <Card className="p-4 md:p-5 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800 space-y-4">
          <div className="flex items-center justify-between border-b border-neutral-200 dark:border-neutral-800 pb-3">
            <div className="flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-neutral-900 dark:text-neutral-100" />
              <h4 className="font-mono text-sm font-bold text-neutral-950 dark:text-neutral-50">
                Ciphertext & Cryptographic Artifacts
              </h4>
            </div>
            {encResult && (
              <Badge variant="subtle" className="font-mono text-[10px]">
                {encResult.durationMs.toFixed(2)} ms execution
              </Badge>
            )}
          </div>

          {encResult ? (
            <div className="space-y-3 font-mono text-xs">
              {/* Fresh Nonce */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[11px] text-neutral-500">
                  <span>Fresh Cryptographic Nonce (96 bits / 12 B):</span>
                  <button
                    onClick={() => handleCopy(nonceDisplay, 'nonce')}
                    className="hover:text-neutral-900 flex items-center gap-1 text-[10px]"
                  >
                    {copiedField === 'nonce' ? <Check className="w-3 h-3 text-emerald-600" /> : <Copy className="w-3 h-3" />}
                    <span>{copiedField === 'nonce' ? 'Copied' : 'Copy'}</span>
                  </button>
                </div>
                <div className="p-2 rounded border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 break-all select-all text-neutral-800 dark:text-neutral-200">
                  {nonceDisplay}
                </div>
              </div>

              {/* Raw Ciphertext */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[11px] text-neutral-500">
                  <span>Encrypted Payload ({encResult.ciphertext.length} Bytes):</span>
                  <button
                    onClick={() => handleCopy(ciphertextDisplay, 'ciphertext')}
                    className="hover:text-neutral-900 flex items-center gap-1 text-[10px]"
                  >
                    {copiedField === 'ciphertext' ? <Check className="w-3 h-3 text-emerald-600" /> : <Copy className="w-3 h-3" />}
                    <span>{copiedField === 'ciphertext' ? 'Copied' : 'Copy'}</span>
                  </button>
                </div>
                <div className="p-2 rounded border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 break-all select-all text-neutral-800 dark:text-neutral-200 max-h-24 overflow-y-auto">
                  {ciphertextDisplay}
                </div>
              </div>

              {/* GMAC Authentication Tag */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[11px] text-neutral-500">
                  <span>GMAC Authentication Tag (128 bits / 16 B):</span>
                  <button
                    onClick={() => handleCopy(tagDisplay, 'tag')}
                    className="hover:text-neutral-900 flex items-center gap-1 text-[10px]"
                  >
                    {copiedField === 'tag' ? <Check className="w-3 h-3 text-emerald-600" /> : <Copy className="w-3 h-3" />}
                    <span>{copiedField === 'tag' ? 'Copied' : 'Copy'}</span>
                  </button>
                </div>
                <div className="p-2 rounded border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 break-all select-all font-semibold text-neutral-900 dark:text-neutral-100">
                  {tagDisplay}
                </div>
              </div>

              {/* Decrypt & Authenticate Action Button */}
              <Button
                variant="outline"
                onClick={handleDecrypt}
                disabled={isDecrypting}
                className="w-full font-mono text-xs mt-2"
              >
                {isDecrypting ? (
                  <RefreshCw className="w-3.5 h-3.5 mr-2 animate-spin" />
                ) : (
                  <Unlock className="w-3.5 h-3.5 mr-2" />
                )}
                Decrypt & Authenticate Valid Ciphertext
              </Button>
            </div>
          ) : (
            <div className="p-8 border border-dashed border-neutral-200 dark:border-neutral-800 rounded-lg text-center font-mono text-xs text-neutral-400 space-y-2">
              <Lock className="w-6 h-6 mx-auto text-neutral-300 dark:text-neutral-700" />
              <p>Click &quot;Encrypt with Genuine Web Crypto&quot; to generate authenticated ciphertext.</p>
            </div>
          )}
        </Card>
      </div>

      {/* 4. Cryptographic Tamper-Detection Laboratory */}
      <Card className="p-5 bg-white dark:bg-neutral-900 border-neutral-200 dark:border-neutral-800 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-neutral-200 dark:border-neutral-800 pb-3">
          <div className="flex items-center gap-2">
            <ShieldAlert className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
            <div>
              <h4 className="font-mono text-sm font-bold text-neutral-950 dark:text-neutral-50">
                Cryptographic Tamper-Detection Laboratory
              </h4>
              <p className="text-xs text-neutral-500 font-mono mt-0.5">
                Demonstrate AEAD integrity rejection when ciphertext, authentication tag, nonce, or key is modified.
              </p>
            </div>
          </div>
          <Badge variant="subtle" className="font-mono text-[10px]">
            AEAD Authenticated Decryption
          </Badge>
        </div>

        {encResult ? (
          <div className="space-y-4">
            <div className="space-y-2">
              <label className="text-xs font-mono text-neutral-600 dark:text-neutral-400 block font-semibold">
                Select Tamper Injection Scenario:
              </label>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 font-mono text-xs">
                <button
                  type="button"
                  onClick={() => setTamperTarget('ciphertext')}
                  className={`p-3 rounded border text-left transition-colors ${
                    tamperTarget === 'ciphertext'
                      ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900'
                      : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 text-neutral-800 dark:text-neutral-200 hover:bg-neutral-100'
                  }`}
                >
                  <div className="font-bold">1. Corrupt Ciphertext</div>
                  <div className="text-[10px] opacity-75 mt-0.5">Flip 1 bit in encrypted payload</div>
                </button>

                <button
                  type="button"
                  onClick={() => setTamperTarget('tag')}
                  className={`p-3 rounded border text-left transition-colors ${
                    tamperTarget === 'tag'
                      ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900'
                      : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 text-neutral-800 dark:text-neutral-200 hover:bg-neutral-100'
                  }`}
                >
                  <div className="font-bold">2. Corrupt GMAC Tag</div>
                  <div className="text-[10px] opacity-75 mt-0.5">Flip 1 bit in 16-byte MAC tag</div>
                </button>

                <button
                  type="button"
                  onClick={() => setTamperTarget('nonce')}
                  className={`p-3 rounded border text-left transition-colors ${
                    tamperTarget === 'nonce'
                      ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900'
                      : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 text-neutral-800 dark:text-neutral-200 hover:bg-neutral-100'
                  }`}
                >
                  <div className="font-bold">3. Modify Nonce (IV)</div>
                  <div className="text-[10px] opacity-75 mt-0.5">Alter 96-bit initialization vector</div>
                </button>

                <button
                  type="button"
                  onClick={() => setTamperTarget('key')}
                  className={`p-3 rounded border text-left transition-colors ${
                    tamperTarget === 'key'
                      ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-900'
                      : 'border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 text-neutral-800 dark:text-neutral-200 hover:bg-neutral-100'
                  }`}
                >
                  <div className="font-bold">4. Supply Wrong Key</div>
                  <div className="text-[10px] opacity-75 mt-0.5">Attempt decryption with key B</div>
                </button>
              </div>
            </div>

            <Button
              variant="outline"
              onClick={handleExecuteTamper}
              disabled={isTampering}
              className="w-full font-mono text-xs border-amber-300 dark:border-amber-800 hover:bg-amber-50 dark:hover:bg-amber-950/30 text-amber-900 dark:text-amber-200"
            >
              {isTampering ? (
                <RefreshCw className="w-3.5 h-3.5 mr-2 animate-spin" />
              ) : (
                <AlertTriangle className="w-3.5 h-3.5 mr-2 text-amber-600" />
              )}
              Execute Tamper Test & Verify Web Crypto Rejection
            </Button>

            {/* Error / Failure Banner Display */}
            {authError && (
              <div className="p-4 rounded-xl border border-red-300 dark:border-red-900/60 bg-red-50 dark:bg-red-950/30 text-red-950 dark:text-red-200 space-y-2 font-mono text-xs">
                <div className="flex items-center gap-2 font-bold text-red-700 dark:text-red-400">
                  <ShieldAlert className="w-4 h-4 shrink-0" />
                  <span>Genuine Web Crypto Authentication Failure Detected</span>
                </div>
                <div className="p-2 rounded bg-white dark:bg-neutral-900 border border-red-200 dark:border-red-900 text-neutral-800 dark:text-neutral-200 text-[11px] break-words">
                  {authError}
                </div>
                <p className="text-[11px] leading-relaxed text-red-900 dark:text-red-300">
                  <strong>Cryptographic Principle:</strong> Galois/Counter Mode computes an authentication tag over the ciphertext and nonce using polynomial arithmetic over the Galois field GF(2¹²⁸). Because the GMAC polynomial tag is mathematically bound to the exact ciphertext bytes, even a 1-bit modification causes evaluation to diverge. The Web Crypto API strictly refuses to return unauthenticated plaintext, preventing chosen-ciphertext and padding-oracle attacks.
                </p>
              </div>
            )}
          </div>
        ) : (
          <div className="p-4 border border-dashed border-neutral-200 dark:border-neutral-800 rounded font-mono text-xs text-neutral-400 text-center">
            Perform an initial encryption above to enable the tamper-detection laboratory.
          </div>
        )}
      </Card>
    </div>
  );
};
