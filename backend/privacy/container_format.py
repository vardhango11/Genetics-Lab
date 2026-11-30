"""
container_format.py - Binary Container Specification for .gwasenc Files.

Defines the on-disk binary format for chunked AES-128-GCM authenticated
encryption of genomic datasets at rest.

Binary Layout Specification (.gwasenc v1):
================================================================================
Header (Variable, max 64 KiB):
  [00..07]  Magic Bytes: b"GWASENC1" (8 bytes)
  [08..09]  Header Body Length: uint16 big-endian (H)
  Header Body:
    [00..01]  Format Version: uint16 (1)
    [02..03]  Cipher Suite ID: uint16 (1 = AES-128-GCM)
    [04..07]  Chunk Size (bytes): uint32 (I)
    [08..15]  Total Plaintext Length (bytes): uint64 (Q)
    [16..19]  Total Chunk Count: uint32 (I)
    [20..21]  Dataset ID Length (bytes): uint16 (H)
    [..]      Dataset ID: UTF-8 bytes (max 256 bytes)
    [..]      File Role Length (bytes): uint16 (H)
    [..]      File Role: UTF-8 bytes (max 256 bytes)
  Header Crypto:
    [..]      Header Nonce: 12 bytes (96 bits)
    [..]      Header Tag: 16 bytes (128 bits)

Data Chunks (Repeated `Total Chunk Count` times):
  [00..03]  Chunk Index: uint32 big-endian (I)
  [04..15]  Chunk Nonce: 12 bytes (96 bits)
  [16..19]  Ciphertext Length: uint32 big-endian (I) (chunk_plaintext_len + 16)
  [20..]    Ciphertext + GCM Tag: bytes
================================================================================
"""

from __future__ import annotations
import struct
import hashlib
from dataclasses import dataclass
from typing import BinaryIO

# Format Constants
MAGIC: bytes = b"GWASENC1"
FORMAT_VERSION: int = 1
CIPHER_SUITE_AES_128_GCM: int = 1

NONCE_SIZE: int = 12   # 96 bits
TAG_SIZE: int = 16     # 128 bits
KEY_SIZE: int = 16     # 128 bits

DEFAULT_CHUNK_SIZE: int = 4 * 1024 * 1024  # 4 MiB
MIN_CHUNK_SIZE: int = 1024                 # 1 KiB
MAX_CHUNK_SIZE: int = 64 * 1024 * 1024     # 64 MiB
MAX_HEADER_SIZE: int = 32 * 1024           # 32 KiB max header body
MAX_ID_LENGTH: int = 256                   # max 256 bytes for dataset_id / role

# Chunk Record Fixed Overhead: index(4) + nonce(12) + ciphertext_len(4)
CHUNK_HEADER_SIZE: int = 4 + NONCE_SIZE + 4  # 20 bytes


class ContainerFormatError(Exception):
    """Raised when container format, magic bytes, or framing is malformed."""
    pass


class TruncatedContainerError(ContainerFormatError):
    """Raised when container ends prematurely during reading."""
    pass


class ChunkOrderError(ContainerFormatError):
    """Raised when chunk index sequence is out of order or corrupted."""
    pass


@dataclass(frozen=True)
class ContainerHeader:
    version: int
    cipher_suite: int
    chunk_size: int
    plaintext_length: int
    chunk_count: int
    dataset_id: str
    file_role: str
    header_nonce: bytes
    header_tag: bytes

    def validate_structural_invariants(self) -> None:
        """Validate structural sanity without cryptographic trust."""
        if self.version != FORMAT_VERSION:
            raise ContainerFormatError(
                f"Unsupported container version: {self.version} (expected {FORMAT_VERSION})"
            )
        if self.cipher_suite != CIPHER_SUITE_AES_128_GCM:
            raise ContainerFormatError(
                f"Unsupported cipher suite: {self.cipher_suite} (expected AES-128-GCM={CIPHER_SUITE_AES_128_GCM})"
            )
        if not (MIN_CHUNK_SIZE <= self.chunk_size <= MAX_CHUNK_SIZE):
            raise ContainerFormatError(
                f"Invalid chunk size: {self.chunk_size} bytes (must be between {MIN_CHUNK_SIZE} and {MAX_CHUNK_SIZE})"
            )
        if self.plaintext_length < 0:
            raise ContainerFormatError(
                f"Negative plaintext length: {self.plaintext_length}"
            )
        
        expected_chunks = (
            0 if self.plaintext_length == 0
            else (self.plaintext_length + self.chunk_size - 1) // self.chunk_size
        )
        if self.chunk_count != expected_chunks:
            raise ContainerFormatError(
                f"Chunk count mismatch: header specifies {self.chunk_count} chunks, "
                f"but plaintext length {self.plaintext_length} with chunk size {self.chunk_size} requires {expected_chunks}"
            )
        
        if len(self.dataset_id.encode("utf-8")) > MAX_ID_LENGTH:
            raise ContainerFormatError(
                f"Dataset ID exceeds maximum allowed length of {MAX_ID_LENGTH} bytes"
            )
        if len(self.file_role.encode("utf-8")) > MAX_ID_LENGTH:
            raise ContainerFormatError(
                f"File role exceeds maximum allowed length of {MAX_ID_LENGTH} bytes"
            )
        if len(self.header_nonce) != NONCE_SIZE:
            raise ContainerFormatError(
                f"Invalid header nonce size: {len(self.header_nonce)} bytes (expected {NONCE_SIZE})"
            )
        if len(self.header_tag) != TAG_SIZE:
            raise ContainerFormatError(
                f"Invalid header tag size: {len(self.header_tag)} bytes (expected {TAG_SIZE})"
            )

    def serialize_body(self) -> bytes:
        """Return the canonical serialized body bytes (excluding magic, length, nonce, tag)."""
        ds_bytes = self.dataset_id.encode("utf-8")
        role_bytes = self.file_role.encode("utf-8")

        fixed_part = struct.pack(
            ">HHIIQ",  # version, cipher_suite, chunk_size, chunk_count, plaintext_length
            self.version,
            self.cipher_suite,
            self.chunk_size,
            self.chunk_count,
            self.plaintext_length,
        )
        return (
            fixed_part
            + struct.pack(">H", len(ds_bytes))
            + ds_bytes
            + struct.pack(">H", len(role_bytes))
            + role_bytes
        )

    def get_header_aad(self) -> bytes:
        """
        Compute the Authenticated Associated Data (AAD) for the header.
        Binds domain separator and canonical header body.
        """
        return b"GWASENC_HEADER_V1:" + self.serialize_body()

    def get_header_digest(self) -> bytes:
        """Return the SHA-256 digest of canonical header body for binding into chunk AAD."""
        return hashlib.sha256(self.serialize_body()).digest()

    def write_to(self, stream: BinaryIO) -> None:
        """Write the complete container header to an open binary stream."""
        body = self.serialize_body()
        if len(body) > MAX_HEADER_SIZE:
            raise ContainerFormatError(f"Header body exceeds max size ({len(body)} > {MAX_HEADER_SIZE})")

        stream.write(MAGIC)
        stream.write(struct.pack(">H", len(body)))
        stream.write(body)
        stream.write(self.header_nonce)
        stream.write(self.header_tag)

    @classmethod
    def read_from(cls, stream: BinaryIO) -> ContainerHeader:
        """
        Read and parse the container header from an open binary stream.
        Note: Metadata returned is structural only; must be authenticated before trusting.
        """
        magic = stream.read(len(MAGIC))
        if len(magic) == 0:
            raise TruncatedContainerError("Empty file; missing GWASENC magic bytes")
        if magic != MAGIC:
            raise ContainerFormatError(
                f"Invalid magic bytes: {magic!r} (expected {MAGIC!r})"
            )

        len_bytes = stream.read(2)
        if len(len_bytes) < 2:
            raise TruncatedContainerError("Truncated header: missing body length field")
        body_len = struct.unpack(">H", len_bytes)[0]
        if body_len > MAX_HEADER_SIZE or body_len < 20:
            raise ContainerFormatError(
                f"Header body length out of bounds: {body_len} bytes"
            )

        body = stream.read(body_len)
        if len(body) < body_len:
            raise TruncatedContainerError("Truncated header: body incomplete")

        # Parse fixed fields from body: version(2) + cipher(2) + chunk_size(4) + chunk_count(4) + plaintext_len(8) = 20
        version, cipher_suite, chunk_size, chunk_count, plaintext_length = struct.unpack_from(">HHIIQ", body, 0)
        offset = 20

        if offset + 2 > body_len:
            raise ContainerFormatError("Malformed header body: missing dataset ID length")
        ds_len = struct.unpack_from(">H", body, offset)[0]
        offset += 2
        if ds_len > MAX_ID_LENGTH or offset + ds_len > body_len:
            raise ContainerFormatError("Malformed header body: invalid dataset ID length")
        dataset_id = body[offset : offset + ds_len].decode("utf-8", errors="replace")
        offset += ds_len

        if offset + 2 > body_len:
            raise ContainerFormatError("Malformed header body: missing file role length")
        role_len = struct.unpack_from(">H", body, offset)[0]
        offset += 2
        if role_len > MAX_ID_LENGTH or offset + role_len > body_len:
            raise ContainerFormatError("Malformed header body: invalid file role length")
        file_role = body[offset : offset + role_len].decode("utf-8", errors="replace")
        offset += role_len

        if offset != body_len:
            raise ContainerFormatError(
                f"Malformed header body: parsed {offset} bytes but expected {body_len}"
            )

        header_nonce = stream.read(NONCE_SIZE)
        if len(header_nonce) < NONCE_SIZE:
            raise TruncatedContainerError("Truncated header: missing header nonce")

        header_tag = stream.read(TAG_SIZE)
        if len(header_tag) < TAG_SIZE:
            raise TruncatedContainerError("Truncated header: missing header tag")

        header = cls(
            version=version,
            cipher_suite=cipher_suite,
            chunk_size=chunk_size,
            plaintext_length=plaintext_length,
            chunk_count=chunk_count,
            dataset_id=dataset_id,
            file_role=file_role,
            header_nonce=header_nonce,
            header_tag=header_tag,
        )
        header.validate_structural_invariants()
        return header


def compute_chunk_aad(
    header_digest: bytes,
    chunk_index: int,
    chunk_count: int,
    plaintext_offset: int,
    chunk_plaintext_length: int,
) -> bytes:
    """
    Construct unambiguous binary Authenticated Associated Data (AAD) for a data chunk.
    Binds header digest, chunk index, chunk count, byte offset, and chunk size.
    """
    return (
        b"GWASENC_CHUNK_V1:"
        + header_digest
        + struct.pack(">IIQI", chunk_index, chunk_count, plaintext_offset, chunk_plaintext_length)
    )
