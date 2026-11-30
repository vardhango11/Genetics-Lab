"""
crypto_engine.py - AES-128-GCM Authenticated Encryption & Secure Genomic File Storage.

Provides bounded-memory chunked authenticated encryption for genomic datasets at rest,
tamper and truncation detection, authenticated associated data (AAD) binding, and safe
atomic file operations.
"""

from __future__ import annotations

import argparse
import os
import secrets
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional, Union

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from privacy.container_format import (
    CHUNK_HEADER_SIZE,
    CIPHER_SUITE_AES_128_GCM,
    DEFAULT_CHUNK_SIZE,
    FORMAT_VERSION,
    KEY_SIZE,
    MAX_CHUNK_SIZE,
    MIN_CHUNK_SIZE,
    NONCE_SIZE,
    TAG_SIZE,
    ChunkOrderError,
    ContainerFormatError,
    ContainerHeader,
    TruncatedContainerError,
    compute_chunk_aad,
)


# ==============================================================================
# Exceptions
# ==============================================================================

class CryptoEngineError(Exception):
    """Base exception for all cryptographic storage errors."""
    pass


class InvalidKeyError(CryptoEngineError):
    """Raised when an encryption key is invalid in format or length."""
    pass


class AuthenticationError(CryptoEngineError):
    """Raised when ciphertext authentication or MAC validation fails."""
    pass


class TamperError(AuthenticationError):
    """Raised when modification, corruption, truncation, or tampering is detected."""
    pass


class ContextMismatchError(AuthenticationError):
    """Raised when expected dataset ID or file role does not match container metadata."""
    pass


class FileOperationError(CryptoEngineError):
    """Raised when safe file I/O operations are violated."""
    pass


# ==============================================================================
# Key Management
# ==============================================================================

def generate_key() -> bytes:
    """Generate a fresh cryptographically secure 128-bit (16-byte) AES key."""
    return secrets.token_bytes(KEY_SIZE)


def validate_key(key: Union[bytes, str]) -> bytes:
    """
    Validate and return an AES-128 key.
    
    Accepts:
      - bytes: exactly 16 bytes.
      - str: exactly 32 hexadecimal characters.
      
    Never logs or prints the key value.
    """
    if isinstance(key, bytes):
        if len(key) != KEY_SIZE:
            raise InvalidKeyError(
                f"Invalid key length: got {len(key)} bytes, expected exactly {KEY_SIZE} bytes (128 bits)"
            )
        return key

    if isinstance(key, str):
        clean_key = key.strip()
        if len(clean_key) != KEY_SIZE * 2:
            raise InvalidKeyError(
                f"Invalid hexadecimal key length: got {len(clean_key)} hex chars, expected exactly {KEY_SIZE * 2}"
            )
        try:
            raw_key = bytes.fromhex(clean_key)
            if len(raw_key) != KEY_SIZE:
                raise InvalidKeyError(f"Hex key decoded to {len(raw_key)} bytes, expected {KEY_SIZE}")
            return raw_key
        except ValueError as exc:
            raise InvalidKeyError("Invalid hexadecimal key: contains non-hex characters") from exc

    raise InvalidKeyError(f"Unsupported key type '{type(key).__name__}'; expected bytes or hex string")


def load_key_from_env(env_var: str = "GWAS_AES_KEY_HEX") -> bytes:
    """
    Read an AES-128 hex key from the specified environment variable.
    
    Provides prototype convenience; production systems must use an enterprise KMS/HSM.
    """
    key_hex = os.environ.get(env_var)
    if not key_hex:
        raise InvalidKeyError(
            f"Environment variable '{env_var}' is not set. "
            f"Please export a 32-character hexadecimal AES-128 key."
        )
    return validate_key(key_hex)


# ==============================================================================
# Core Encryption & Decryption APIs
# ==============================================================================

def encrypt_file(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    key: Union[bytes, str],
    dataset_id: str,
    file_role: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Encrypt a genomic data file using chunked AES-128-GCM authenticated encryption.

    Guarantees:
      - Bounded memory usage (streams 1 chunk at a time, default 4 MiB).
      - Authenticated Associated Data (AAD) binds dataset_id, file_role, and chunk index.
      - Safe atomic file creation via temporary file with restricted permissions (0o600).
      - Preserves original input file unmodified.
      - Never overwrites existing output unless overwrite=True.
    """
    raw_key = validate_key(key)
    abs_input = Path(input_path).resolve()
    abs_output = Path(output_path).resolve()

    if not abs_input.is_file():
        raise FileOperationError(f"Input file does not exist or is not a regular file: '{abs_input}'")
    if abs_input == abs_output:
        raise FileOperationError("Input path and output path cannot be identical")
    if abs_output.exists() and not overwrite:
        raise FileOperationError(
            f"Output file '{abs_output}' already exists and overwrite is False"
        )
    if not (MIN_CHUNK_SIZE <= chunk_size <= MAX_CHUNK_SIZE):
        raise CryptoEngineError(
            f"Chunk size {chunk_size} out of bounds [{MIN_CHUNK_SIZE}, {MAX_CHUNK_SIZE}]"
        )

    output_dir = abs_output.parent
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)

    plaintext_length = abs_input.stat().st_size
    chunk_count = (
        0 if plaintext_length == 0
        else (plaintext_length + chunk_size - 1) // chunk_size
    )

    header_nonce = secrets.token_bytes(NONCE_SIZE)
    aesgcm = AESGCM(raw_key)

    # Temporary header without tag to generate canonical body and compute AAD
    proto_header = ContainerHeader(
        version=FORMAT_VERSION,
        cipher_suite=CIPHER_SUITE_AES_128_GCM,
        chunk_size=chunk_size,
        plaintext_length=plaintext_length,
        chunk_count=chunk_count,
        dataset_id=dataset_id,
        file_role=file_role,
        header_nonce=header_nonce,
        header_tag=b"\x00" * TAG_SIZE,
    )
    header_aad = proto_header.get_header_aad()
    # AES-GCM with empty plaintext yields exactly 16 bytes of authentication tag
    header_tag = aesgcm.encrypt(header_nonce, b"", header_aad)

    # Final authenticated header
    header = ContainerHeader(
        version=FORMAT_VERSION,
        cipher_suite=CIPHER_SUITE_AES_128_GCM,
        chunk_size=chunk_size,
        plaintext_length=plaintext_length,
        chunk_count=chunk_count,
        dataset_id=dataset_id,
        file_role=file_role,
        header_nonce=header_nonce,
        header_tag=header_tag,
    )
    header.validate_structural_invariants()
    header_digest = header.get_header_digest()

    temp_fd, temp_path_str = tempfile.mkstemp(
        dir=str(output_dir),
        prefix=".gwasenc_tmp_",
        suffix=".tmp",
    )
    os.close(temp_fd)
    temp_path = Path(temp_path_str)
    # Restrict permissions: owner read/write only
    os.chmod(temp_path, 0o600)

    try:
        with open(abs_input, "rb") as in_fp, open(temp_path, "wb") as out_fp:
            header.write_to(out_fp)

            bytes_read_total = 0
            for chunk_idx in range(chunk_count):
                chunk_data = in_fp.read(chunk_size)
                chunk_len = len(chunk_data)
                if chunk_len == 0:
                    raise FileOperationError(
                        f"Premature EOF while reading input file at chunk {chunk_idx}"
                    )

                chunk_nonce = secrets.token_bytes(NONCE_SIZE)
                chunk_aad = compute_chunk_aad(
                    header_digest=header_digest,
                    chunk_index=chunk_idx,
                    chunk_count=chunk_count,
                    plaintext_offset=bytes_read_total,
                    chunk_plaintext_length=chunk_len,
                )

                ciphertext_and_tag = aesgcm.encrypt(chunk_nonce, chunk_data, chunk_aad)

                out_fp.write(struct.pack(">I", chunk_idx))
                out_fp.write(chunk_nonce)
                out_fp.write(struct.pack(">I", len(ciphertext_and_tag)))
                out_fp.write(ciphertext_and_tag)

                bytes_read_total += chunk_len

            if bytes_read_total != plaintext_length:
                raise FileOperationError(
                    f"Read {bytes_read_total} bytes, but file size was {plaintext_length}"
                )

            out_fp.flush()
            os.fsync(out_fp.fileno())

        # Atomic commit
        os.replace(temp_path, abs_output)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    final_size = abs_output.stat().st_size
    overhead_bytes = final_size - plaintext_length
    overhead_pct = (overhead_bytes / plaintext_length * 100.0) if plaintext_length > 0 else 0.0

    return {
        "status": "ENCRYPTED",
        "input_path": str(abs_input),
        "output_path": str(abs_output),
        "dataset_id": dataset_id,
        "file_role": file_role,
        "plaintext_length": plaintext_length,
        "ciphertext_length": final_size,
        "chunk_count": chunk_count,
        "chunk_size": chunk_size,
        "overhead_bytes": overhead_bytes,
        "overhead_percent": overhead_pct,
    }


def decrypt_file(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    key: Union[bytes, str],
    expected_dataset_id: Optional[str] = None,
    expected_file_role: Optional[str] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Decrypt a .gwasenc genomic container using chunked AES-128-GCM authenticated decryption.

    Guarantees:
      - Authenticates container header before trusting any metadata.
      - Verifies each chunk's GCM authentication tag before committing plaintext.
      - Detects tampering, truncated containers, reordered chunks, and unexpected trailing bytes.
      - Safe atomic output creation via temporary file with restricted permissions (0o600).
      - Rejects mismatching expected_dataset_id or expected_file_role.
    """
    raw_key = validate_key(key)
    abs_input = Path(input_path).resolve()
    abs_output = Path(output_path).resolve()

    if not abs_input.is_file():
        raise FileOperationError(f"Encrypted container does not exist: '{abs_input}'")
    if abs_input == abs_output:
        raise FileOperationError("Input path and output path cannot be identical")
    if abs_output.exists() and not overwrite:
        raise FileOperationError(
            f"Output file '{abs_output}' already exists and overwrite is False"
        )

    output_dir = abs_output.parent
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)

    aesgcm = AESGCM(raw_key)

    temp_fd, temp_path_str = tempfile.mkstemp(
        dir=str(output_dir),
        prefix=".gwasenc_dec_tmp_",
        suffix=".tmp",
    )
    os.close(temp_fd)
    temp_path = Path(temp_path_str)
    os.chmod(temp_path, 0o600)

    try:
        with open(abs_input, "rb") as in_fp, open(temp_path, "wb") as out_fp:
            # 1. Parse container header
            header = ContainerHeader.read_from(in_fp)

            # 2. Authenticate header with provided key
            header_aad = header.get_header_aad()
            try:
                aesgcm.decrypt(header.header_nonce, header.header_tag, header_aad)
            except InvalidTag as exc:
                raise AuthenticationError(
                    "Header authentication failed: invalid key, corrupted metadata, or header tampering"
                ) from exc

            # 3. Context validation
            if expected_dataset_id is not None and header.dataset_id != expected_dataset_id:
                raise ContextMismatchError(
                    f"Dataset ID mismatch: expected '{expected_dataset_id}', container has '{header.dataset_id}'"
                )
            if expected_file_role is not None and header.file_role != expected_file_role:
                raise ContextMismatchError(
                    f"File role mismatch: expected '{expected_file_role}', container has '{header.file_role}'"
                )

            header_digest = header.get_header_digest()
            total_decrypted_bytes = 0

            # 4. Stream & authenticate each chunk
            for expected_idx in range(header.chunk_count):
                idx_bytes = in_fp.read(4)
                if len(idx_bytes) < 4:
                    raise TruncatedContainerError(
                        f"Truncated container: EOF reached before chunk index {expected_idx}"
                    )
                chunk_idx = struct.unpack(">I", idx_bytes)[0]
                if chunk_idx != expected_idx:
                    raise ChunkOrderError(
                        f"Chunk sequence violation: expected chunk index {expected_idx}, got {chunk_idx}"
                    )

                chunk_nonce = in_fp.read(NONCE_SIZE)
                if len(chunk_nonce) < NONCE_SIZE:
                    raise TruncatedContainerError(
                        f"Truncated container: incomplete nonce for chunk {expected_idx}"
                    )

                len_bytes = in_fp.read(4)
                if len(len_bytes) < 4:
                    raise TruncatedContainerError(
                        f"Truncated container: incomplete ciphertext length field for chunk {expected_idx}"
                    )
                ciphertext_len = struct.unpack(">I", len_bytes)[0]
                if ciphertext_len < TAG_SIZE:
                    raise ContainerFormatError(
                        f"Invalid ciphertext length {ciphertext_len} (must be >= tag size {TAG_SIZE})"
                    )

                expected_chunk_pt_len = min(
                    header.chunk_size,
                    header.plaintext_length - total_decrypted_bytes,
                )
                if ciphertext_len != expected_chunk_pt_len + TAG_SIZE:
                    raise ContainerFormatError(
                        f"Ciphertext length mismatch for chunk {expected_idx}: "
                        f"got {ciphertext_len}, expected {expected_chunk_pt_len + TAG_SIZE}"
                    )

                ciphertext_and_tag = in_fp.read(ciphertext_len)
                if len(ciphertext_and_tag) < ciphertext_len:
                    raise TruncatedContainerError(
                        f"Truncated container: expected {ciphertext_len} ciphertext bytes, got {len(ciphertext_and_tag)}"
                    )

                chunk_aad = compute_chunk_aad(
                    header_digest=header_digest,
                    chunk_index=expected_idx,
                    chunk_count=header.chunk_count,
                    plaintext_offset=total_decrypted_bytes,
                    chunk_plaintext_length=expected_chunk_pt_len,
                )

                try:
                    plaintext_chunk = aesgcm.decrypt(
                        chunk_nonce,
                        ciphertext_and_tag,
                        chunk_aad,
                    )
                except InvalidTag as exc:
                    raise TamperError(
                        f"Authentication failed for chunk {expected_idx}: ciphertext corrupted or modified"
                    ) from exc

                out_fp.write(plaintext_chunk)
                total_decrypted_bytes += len(plaintext_chunk)

            # 5. Check for unexpected trailing data
            trailing_data = in_fp.read(1)
            if trailing_data:
                raise TamperError(
                    "Unexpected trailing bytes detected past the end of the authenticated container"
                )

            # 6. Verify full plaintext length
            if total_decrypted_bytes != header.plaintext_length:
                raise TamperError(
                    f"Decrypted length mismatch: expected {header.plaintext_length} bytes, got {total_decrypted_bytes}"
                )

            out_fp.flush()
            os.fsync(out_fp.fileno())

        # Atomic commit
        os.replace(temp_path, abs_output)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    return {
        "status": "DECRYPTED",
        "input_path": str(abs_input),
        "output_path": str(abs_output),
        "dataset_id": header.dataset_id,
        "file_role": header.file_role,
        "plaintext_length": header.plaintext_length,
        "chunk_count": header.chunk_count,
        "verified": True,
    }


def verify_container_integrity(
    path: Union[str, Path],
    key: Union[bytes, str],
    expected_dataset_id: Optional[str] = None,
    expected_file_role: Optional[str] = None,
) -> bool:
    """
    Verify complete cryptographic integrity of a .gwasenc container without writing plaintext to disk.
    
    Verifies:
      - Header authenticity and metadata fields.
      - Expected dataset ID and file role.
      - Every data chunk's GCM authentication tag against its bound AAD.
      - Absence of unexpected trailing bytes.
    """
    raw_key = validate_key(key)
    abs_input = Path(path).resolve()
    if not abs_input.is_file():
        raise FileOperationError(f"Container does not exist: '{abs_input}'")

    aesgcm = AESGCM(raw_key)

    with open(abs_input, "rb") as in_fp:
        # 1. Parse container header
        header = ContainerHeader.read_from(in_fp)

        # 2. Authenticate header
        header_aad = header.get_header_aad()
        try:
            aesgcm.decrypt(header.header_nonce, header.header_tag, header_aad)
        except InvalidTag as exc:
            raise AuthenticationError(
                "Header authentication failed: invalid key, corrupted metadata, or header tampering"
            ) from exc

        # 3. Context validation
        if expected_dataset_id is not None and header.dataset_id != expected_dataset_id:
            raise ContextMismatchError(
                f"Dataset ID mismatch: expected '{expected_dataset_id}', container has '{header.dataset_id}'"
            )
        if expected_file_role is not None and header.file_role != expected_file_role:
            raise ContextMismatchError(
                f"File role mismatch: expected '{expected_file_role}', container has '{header.file_role}'"
            )

        header_digest = header.get_header_digest()
        total_decrypted_bytes = 0

        # 4. Stream & authenticate each chunk
        for expected_idx in range(header.chunk_count):
            idx_bytes = in_fp.read(4)
            if len(idx_bytes) < 4:
                raise TruncatedContainerError(
                    f"Truncated container: EOF reached before chunk index {expected_idx}"
                )
            chunk_idx = struct.unpack(">I", idx_bytes)[0]
            if chunk_idx != expected_idx:
                raise ChunkOrderError(
                    f"Chunk sequence violation: expected chunk index {expected_idx}, got {chunk_idx}"
                )

            chunk_nonce = in_fp.read(NONCE_SIZE)
            if len(chunk_nonce) < NONCE_SIZE:
                raise TruncatedContainerError(
                    f"Truncated container: incomplete nonce for chunk {expected_idx}"
                )

            len_bytes = in_fp.read(4)
            if len(len_bytes) < 4:
                raise TruncatedContainerError(
                    f"Truncated container: incomplete ciphertext length field for chunk {expected_idx}"
                )
            ciphertext_len = struct.unpack(">I", len_bytes)[0]
            if ciphertext_len < TAG_SIZE:
                raise ContainerFormatError(
                    f"Invalid ciphertext length {ciphertext_len} (must be >= tag size {TAG_SIZE})"
                )

            expected_chunk_pt_len = min(
                header.chunk_size,
                header.plaintext_length - total_decrypted_bytes,
            )
            if ciphertext_len != expected_chunk_pt_len + TAG_SIZE:
                raise ContainerFormatError(
                    f"Ciphertext length mismatch for chunk {expected_idx}: "
                    f"got {ciphertext_len}, expected {expected_chunk_pt_len + TAG_SIZE}"
                )

            ciphertext_and_tag = in_fp.read(ciphertext_len)
            if len(ciphertext_and_tag) < ciphertext_len:
                raise TruncatedContainerError(
                    f"Truncated container: expected {ciphertext_len} ciphertext bytes, got {len(ciphertext_and_tag)}"
                )

            chunk_aad = compute_chunk_aad(
                header_digest=header_digest,
                chunk_index=expected_idx,
                chunk_count=header.chunk_count,
                plaintext_offset=total_decrypted_bytes,
                chunk_plaintext_length=expected_chunk_pt_len,
            )

            try:
                # Decrypt verifies the GCM tag
                aesgcm.decrypt(
                    chunk_nonce,
                    ciphertext_and_tag,
                    chunk_aad,
                )
            except InvalidTag as exc:
                raise TamperError(
                    f"Authentication failed for chunk {expected_idx}: ciphertext corrupted or modified"
                ) from exc

            total_decrypted_bytes += expected_chunk_pt_len

        # 5. Check trailing data
        trailing_data = in_fp.read(1)
        if trailing_data:
            raise TamperError(
                "Unexpected trailing bytes detected past the end of the authenticated container"
            )

        if total_decrypted_bytes != header.plaintext_length:
            raise TamperError(
                f"Decrypted length mismatch: expected {header.plaintext_length} bytes, got {total_decrypted_bytes}"
            )

    return True


def inspect_container(
    path: Union[str, Path],
    key: Optional[Union[bytes, str]] = None,
) -> Dict[str, Any]:
    """
    Inspect a .gwasenc container and return structural metadata.
    
    If key is provided, verifies header authentication.
    If key is None, metadata is explicitly marked as UNVERIFIED.
    """
    abs_path = Path(path).resolve()
    if not abs_path.is_file():
        raise FileOperationError(f"Container file does not exist: '{abs_path}'")

    with open(abs_path, "rb") as fp:
        header = ContainerHeader.read_from(fp)

    info: Dict[str, Any] = {
        "file_path": str(abs_path),
        "file_size": abs_path.stat().st_size,
        "format_version": header.version,
        "cipher_suite": "AES-128-GCM" if header.cipher_suite == CIPHER_SUITE_AES_128_GCM else f"Unknown ({header.cipher_suite})",
        "dataset_id": header.dataset_id,
        "file_role": header.file_role,
        "plaintext_length": header.plaintext_length,
        "chunk_size": header.chunk_size,
        "chunk_count": header.chunk_count,
        "header_nonce_hex": header.header_nonce.hex(),
        "header_tag_hex": header.header_tag.hex(),
    }

    if key is not None:
        try:
            raw_key = validate_key(key)
            aesgcm = AESGCM(raw_key)
            aesgcm.decrypt(header.header_nonce, header.header_tag, header.get_header_aad())
            info["header_authentication"] = "VERIFIED_AUTHENTIC"
            info["is_authentic"] = True
        except (InvalidKeyError, InvalidTag):
            info["header_authentication"] = "FAILED (Invalid key or tampered header)"
            info["is_authentic"] = False
    else:
        info["header_authentication"] = "UNVERIFIED (No key provided; metadata is UNTRUSTED until authenticated)"
        info["is_authentic"] = False

    return info


# ==============================================================================
# Command-Line Interface (CLI)
# ==============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m privacy.crypto_engine",
        description="AES-128-GCM Authenticated Encryption Engine for Genomic Datasets (.gwasenc)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Encrypt
    enc_parser = subparsers.add_parser("encrypt", help="Encrypt a file to .gwasenc format")
    enc_parser.add_argument("--input", "-i", required=True, help="Input plaintext file path")
    enc_parser.add_argument("--output", "-o", required=True, help="Output .gwasenc file path")
    enc_parser.add_argument("--dataset-id", "-d", required=True, help="Dataset identifier to bind in AAD")
    enc_parser.add_argument("--role", "-r", required=True, help="File role to bind in AAD (e.g. genotypes, covariates)")
    enc_parser.add_argument(
        "--chunk-size",
        "-c",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Chunk size in bytes (default: {DEFAULT_CHUNK_SIZE} = 4 MiB)",
    )
    enc_parser.add_argument("--overwrite", "-f", action="store_true", help="Overwrite output file if it exists")

    # Decrypt
    dec_parser = subparsers.add_parser("decrypt", help="Decrypt a .gwasenc container")
    dec_parser.add_argument("--input", "-i", required=True, help="Input .gwasenc file path")
    dec_parser.add_argument("--output", "-o", required=True, help="Output decrypted plaintext file path")
    dec_parser.add_argument("--dataset-id", "-d", default=None, help="Expected dataset identifier")
    dec_parser.add_argument("--role", "-r", default=None, help="Expected file role")
    dec_parser.add_argument("--overwrite", "-f", action="store_true", help="Overwrite output file if it exists")

    # Inspect
    insp_parser = subparsers.add_parser("inspect", help="Inspect .gwasenc container structural metadata")
    insp_parser.add_argument("--input", "-i", required=True, help="Path to .gwasenc container")

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "encrypt":
            key = load_key_from_env()
            res = encrypt_file(
                input_path=args.input,
                output_path=args.output,
                key=key,
                dataset_id=args.dataset_id,
                file_role=args.role,
                chunk_size=args.chunk_size,
                overwrite=args.overwrite,
            )
            print("=================================================================")
            print(" AES-128-GCM Authenticated Encryption: SUCCESS")
            print("=================================================================")
            print(f"  Input:         {res['input_path']}")
            print(f"  Output:        {res['output_path']}")
            print(f"  Dataset ID:    {res['dataset_id']}")
            print(f"  File Role:     {res['file_role']}")
            print(f"  Plaintext:     {res['plaintext_length']:,} bytes")
            print(f"  Ciphertext:    {res['ciphertext_length']:,} bytes")
            print(f"  Chunks:        {res['chunk_count']} (chunk size: {res['chunk_size']:,} bytes)")
            print(f"  Overhead:      {res['overhead_bytes']:,} bytes ({res['overhead_percent']:.4f}%)")
            print("=================================================================")
            return 0

        elif args.command == "decrypt":
            key = load_key_from_env()
            res = decrypt_file(
                input_path=args.input,
                output_path=args.output,
                key=key,
                expected_dataset_id=args.dataset_id,
                expected_file_role=args.role,
                overwrite=args.overwrite,
            )
            print("=================================================================")
            print(" AES-128-GCM Authenticated Decryption: SUCCESS & VERIFIED")
            print("=================================================================")
            print(f"  Input:         {res['input_path']}")
            print(f"  Output:        {res['output_path']}")
            print(f"  Dataset ID:    {res['dataset_id']}")
            print(f"  File Role:     {res['file_role']}")
            print(f"  Plaintext:     {res['plaintext_length']:,} bytes")
            print(f"  Chunks:        {res['chunk_count']}")
            print("=================================================================")
            return 0

        elif args.command == "inspect":
            key: Optional[bytes] = None
            if "GWAS_AES_KEY_HEX" in os.environ:
                try:
                    key = load_key_from_env()
                except InvalidKeyError:
                    pass

            info = inspect_container(args.input, key=key)
            print("=================================================================")
            print(" .gwasenc Container Inspection")
            print("=================================================================")
            print(f"  Container File:   {info['file_path']}")
            print(f"  File Size:        {info['file_size']:,} bytes")
            print(f"  Format Version:   v{info['format_version']}")
            print(f"  Cipher Suite:     {info['cipher_suite']}")
            print(f"  Dataset ID:       {info['dataset_id']}")
            print(f"  File Role:        {info['file_role']}")
            print(f"  Plaintext Length: {info['plaintext_length']:,} bytes")
            print(f"  Chunk Size:       {info['chunk_size']:,} bytes")
            print(f"  Chunk Count:      {info['chunk_count']}")
            print(f"  Header Nonce:     {info['header_nonce_hex']}")
            print(f"  Header Tag:       {info['header_tag_hex']}")
            print(f"  Authentication:   {info['header_authentication']}")
            print("=================================================================")
            return 0

    except CryptoEngineError as exc:
        print(f"[CRYPTO ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[UNEXPECTED ERROR] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
