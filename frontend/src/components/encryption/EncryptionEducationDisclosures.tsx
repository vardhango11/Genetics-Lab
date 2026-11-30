/**
 * src/components/encryption/EncryptionEducationDisclosures.tsx
 *
 * Pedagogical and scientific disclosures covering symmetric cryptography,
 * Galois/Counter Mode (GCM), GMAC polynomial authentication, nonce uniqueness,
 * and confidential computing threat models (data at rest, in transit, in use).
 */

import React, { useState } from 'react';
import {
  ShieldCheck,
  ChevronDown,
  ChevronUp,
  AlertTriangle,
} from 'lucide-react';
import { Card } from '@/components/ui/Card';
import { Badge } from '@/components/ui/Badge';

export interface EncryptionEducationDisclosuresProps {
  className?: string;
}

interface DisclosureSection {
  id: string;
  title: string;
  badge: string;
  summary: string;
  details: React.ReactNode;
}

export const EncryptionEducationDisclosures: React.FC<EncryptionEducationDisclosuresProps> = ({
  className = '',
}) => {
  const [openSections, setOpenSections] = useState<Record<string, boolean>>({
    aead: true,
    nonces: false,
    framing: false,
    threat_models: true,
  });

  const toggleSection = (id: string) => {
    setOpenSections((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const sections: DisclosureSection[] = [
    {
      id: 'aead',
      title: 'Authenticated Encryption with Associated Data (AEAD) & AES-128-GCM',
      badge: 'NIST SP 800-38D',
      summary:
        'Combines AES counter-mode encryption (CTR) for confidentiality with Galois Message Authentication Code (GMAC) for integrity and authenticity.',
      details: (
        <div className="space-y-2 text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed">
          <p>
            Traditional symmetric ciphers (such as AES in CBC or CTR mode) provide <em>confidentiality</em> (eavesdroppers cannot read plaintext) but fail to guarantee <em>integrity</em> or <em>authenticity</em>. Without a cryptographic MAC, an active adversary can flip bits in ciphertext to predictably alter decrypted values—a vulnerability that can corrupt genomic variant calling or flip disease risk phenotypes without throwing an error.
          </p>
          <p>
            <strong>Galois/Counter Mode (GCM)</strong> solves this by evaluating a polynomial in the Galois field GF(2¹²⁸) over both the ciphertext stream and unencrypted Additional Authenticated Data (AAD). The resulting 128-bit authentication tag guarantees that any modification to ciphertext, nonce, or metadata causes decryption to abort before releasing invalid plaintext.
          </p>
        </div>
      ),
    },
    {
      id: 'nonces',
      title: 'Nonce Uniqueness & The Catastrophic Nonce-Reuse Vulnerability',
      badge: 'Cryptographic Rule',
      summary:
        'In AES-GCM, reusing a 96-bit nonce under the same key completely destroys authentication security.',
      details: (
        <div className="space-y-2 text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed">
          <p>
            A <strong>nonce</strong> (Number used ONCE) is a 96-bit (12-byte) initialization vector that must never be repeated under the same key. In GCM, if two different messages are encrypted using identical key-nonce pairs:
          </p>
          <ul className="list-disc pl-5 space-y-1">
            <li>
              <strong>Confidentiality Breach:</strong> An attacker can XOR the two ciphertexts (C₁ ⊕ C₂) to cancel out the keystream, directly obtaining the XOR of the original plaintexts (P₁ ⊕ P₂).
            </li>
            <li>
              <strong>Total Authentication Compromise (Forbidden Attack):</strong> Evaluating the difference between the two GMAC tags enables an attacker to solve for the internal authentication hash key H = AES_K(0), allowing forged authentication tags for arbitrary fraudulent ciphertexts.
            </li>
          </ul>
          <p>
            In Genetic Lab, every single browser encryption generates a fresh 96-bit nonce using cryptographically secure random values (<code>crypto.getRandomValues</code>), adhering to NIST SP 800-38D guidelines.
          </p>
        </div>
      ),
    },
    {
      id: 'framing',
      title: 'Chunked Streaming & Domain-Separated Additional Authenticated Data (AAD)',
      badge: '.gwasenc v1 Specification',
      summary:
        'Chunking genomic files into 4 MiB segments bounds RAM usage during processing while AAD binds chunk order and container identity.',
      details: (
        <div className="space-y-2 text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed">
          <p>
            Genomic datasets frequently scale from 10 GB to hundreds of gigabytes. Attempting to encrypt or decrypt such workloads as a single contiguous buffer would require massive working RAM. The <code>.gwasenc v1</code> container format divides datasets into independent <strong>4 MiB chunks</strong>, streaming each chunk with individual 36-byte framing overhead (4B index + 12B nonce + 4B len + 16B tag = 36 bytes).
          </p>
          <p>
            To prevent an adversary from reordering, duplicating, or splicing chunks across different datasets, each chunk&apos;s GMAC tag incorporates structured <strong>Additional Authenticated Data (AAD)</strong>:
          </p>
          <div className="p-2.5 rounded border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 font-mono text-[11px] text-neutral-800 dark:text-neutral-200">
            AAD = <code>b&quot;GWASENC_CHUNK_V1:&quot; + Header_SHA256_Digest + uint32(chunk_index) + uint32(total_chunks) + uint64(byte_offset)</code>
          </div>
          <p>
            Because the AAD cryptographically binds container identity, chunk sequence, and position, any chunk swapping or truncation is immediately caught during ingestion.
          </p>
        </div>
      ),
    },
    {
      id: 'threat_models',
      title: 'Three Security Contexts: Browser Playground vs Phase 1 vs Hardware TEE',
      badge: 'Threat Model Scope',
      summary:
        'Clearly distinguishing local educational demonstrations, Phase 1 research containers, and future hardware-backed confidential computing.',
      details: (
        <div className="space-y-3 text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-2 text-[11px]">
            <div className="p-3 rounded border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 space-y-1">
              <strong className="text-neutral-950 dark:text-neutral-50 block">1. Browser Playground</strong>
              <p>
                An in-browser educational lab executing local Web Cryptography API calls. Keys are transient in memory and never stored. <em>Not intended for production clinical or patient records.</em>
              </p>
            </div>

            <div className="p-3 rounded border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 space-y-1">
              <strong className="text-neutral-950 dark:text-neutral-50 block">2. Phase 1 Research Implementation</strong>
              <p>
                The implemented Python/CUDA research pipeline protecting data at rest and in transit via <code>.gwasenc</code>. Data is authenticated prior to compute, but staged in host RAM for standard GPU execution.
              </p>
            </div>

            <div className="p-3 rounded border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 space-y-1">
              <strong className="text-neutral-950 dark:text-neutral-50 block">3. Proposed Phase 2 (TEE)</strong>
              <p>
                Future confidential computing research investigating hardware enclaves (NVIDIA Hopper/Blackwell CC, AMD SEV-SNP) to protect <em>data in use</em> from compromised root OS/hypervisors.
              </p>
            </div>
          </div>

          <div className="p-3 rounded-lg border border-amber-300 dark:border-amber-800/60 bg-amber-50/50 dark:bg-amber-950/20 text-amber-900 dark:text-amber-200 flex items-start gap-2">
            <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
            <div className="text-[11px]">
              <strong>Security Disclaimer:</strong> AES-128-GCM provides exceptional algorithmic security under standard cryptographic assumptions, but practical security fundamentally depends on rigorous key management, side-channel resistance, and trusted host environments. Neither AES-128-GCM nor Genetic Lab constitutes an unbreakable or zero-trust solution on compromised physical hardware.
            </div>
          </div>
        </div>
      ),
    },
  ];

  return (
    <div className={`space-y-3 ${className}`}>
      <div className="flex items-center gap-2 border-b border-neutral-200 dark:border-neutral-800 pb-2">
        <ShieldCheck className="w-4 h-4 text-neutral-900 dark:text-neutral-100" />
        <h4 className="font-mono text-xs font-bold text-neutral-950 dark:text-neutral-50 uppercase tracking-wider">
          Cryptographic Principles & Scientific Architecture Disclosures
        </h4>
      </div>

      <div className="space-y-2">
        {sections.map((section) => {
          const isOpen = openSections[section.id] ?? false;
          return (
            <Card
              key={section.id}
              className="border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden"
            >
              <button
                onClick={() => toggleSection(section.id)}
                className="w-full p-3.5 text-left flex items-center justify-between gap-3 hover:bg-neutral-50/50 dark:hover:bg-neutral-800/30 transition-colors"
              >
                <div className="flex flex-col sm:flex-row sm:items-center gap-2">
                  <span className="font-mono text-xs font-bold text-neutral-900 dark:text-neutral-100">
                    {section.title}
                  </span>
                  <Badge variant="subtle" className="text-[10px] font-mono self-start sm:self-auto">
                    {section.badge}
                  </Badge>
                </div>
                <div className="text-neutral-400 shrink-0">
                  {isOpen ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                </div>
              </button>

              {isOpen && (
                <div className="px-3.5 pb-4 pt-1 border-t border-neutral-100 dark:border-neutral-800/60 space-y-2">
                  <p className="text-xs font-mono font-medium text-neutral-800 dark:text-neutral-200">
                    {section.summary}
                  </p>
                  {section.details}
                </div>
              )}
            </Card>
          );
        })}
      </div>
    </div>
  );
};
