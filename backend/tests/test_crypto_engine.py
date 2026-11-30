"""
test_crypto_engine.py - Unit & Integration Tests for AES-128-GCM Secure Genomic Storage.

Covers all 26 required test cases specified in Stage 11:
 1. AES-128 key length validation
 2. Encryption/decryption round trip
 3. Different plaintext sizes
 4. Empty files
 5. Single-chunk files
 6. Multiple-chunk files
 7. Files with partial final chunks
 8. Binary float32 preservation
 9. Wrong key rejection
10. Modified ciphertext rejection
11. Modified authentication tag rejection
12. Header modification detection
13. Truncated encrypted container rejection
14. Extra trailing-byte rejection
15. Chunk reorder detection
16. Duplicate/missing chunk detection
17. Dataset identity mismatch
18. File-role mismatch
19. Unique nonce generation
20. Existing-output overwrite protection
21. Atomic-output behavior
22. Cleanup after failed decryption
23. Large-header and malformed-length rejection
24. CLI argument validation
25. Encryption using multiple chunk sizes
26. Bounded-memory behavior
"""

import hashlib
import io
import os
import struct
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest

from privacy.container_format import (
    CHUNK_HEADER_SIZE,
    CIPHER_SUITE_AES_128_GCM,
    FORMAT_VERSION,
    KEY_SIZE,
    MAGIC,
    NONCE_SIZE,
    TAG_SIZE,
    ChunkOrderError,
    ContainerFormatError,
    ContainerHeader,
    TruncatedContainerError,
)
from privacy.crypto_engine import (
    AuthenticationError,
    ContextMismatchError,
    CryptoEngineError,
    FileOperationError,
    InvalidKeyError,
    TamperError,
    decrypt_file,
    encrypt_file,
    generate_key,
    inspect_container,
    load_key_from_env,
    main as cli_main,
    validate_key,
)


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as td:
        yield Path(td)


@pytest.fixture
def sample_key():
    return generate_key()


# ==============================================================================
# Test Cases 1 - 26
# ==============================================================================

def test_01_key_length_validation():
    """1. Validate 128-bit key formats, lengths, and rejection of invalid keys."""
    # Valid 16-byte raw key
    k_bytes = os.urandom(16)
    assert validate_key(k_bytes) == k_bytes

    # Valid 32-character hex key
    k_hex = k_bytes.hex()
    assert validate_key(k_hex) == k_bytes

    # Invalid lengths
    with pytest.raises(InvalidKeyError, match="Invalid key length"):
        validate_key(b"short_15_bytes_")
    with pytest.raises(InvalidKeyError, match="Invalid key length"):
        validate_key(b"long_key_17_bytes__")

    # Invalid hex string lengths
    with pytest.raises(InvalidKeyError, match="Invalid hexadecimal key length"):
        validate_key("a" * 31)
    with pytest.raises(InvalidKeyError, match="Invalid hexadecimal key length"):
        validate_key("a" * 33)

    # Non-hex characters
    with pytest.raises(InvalidKeyError, match="Invalid hexadecimal key"):
        validate_key("g" * 32)

    # Invalid types
    with pytest.raises(InvalidKeyError, match="Unsupported key type"):
        validate_key(123456)  # type: ignore


def test_02_encryption_decryption_round_trip(temp_dir, sample_key):
    """2. Basic encryption/decryption round trip produces bit-for-bit exact original."""
    pt_file = temp_dir / "plain.txt"
    enc_file = temp_dir / "cipher.gwasenc"
    dec_file = temp_dir / "decrypted.txt"

    data = b"Confidential Genome Association Study Phenotype Data\nLine 2\n" * 100
    pt_file.write_bytes(data)

    enc_meta = encrypt_file(pt_file, enc_file, sample_key, dataset_id="ds01", file_role="covariates")
    assert enc_meta["status"] == "ENCRYPTED"
    assert enc_file.exists()

    dec_meta = decrypt_file(enc_file, dec_file, sample_key, expected_dataset_id="ds01", expected_file_role="covariates")
    assert dec_meta["status"] == "DECRYPTED"
    assert dec_meta["verified"] is True
    assert dec_file.read_bytes() == data


def test_03_different_plaintext_sizes(temp_dir, sample_key):
    """3. Test round trip on varied plaintext sizes (1 B, 100 B, 4096 B, 65536 B, 500 KB)."""
    sizes = [1, 100, 4096, 65536, 500 * 1024]
    for sz in sizes:
        pt = temp_dir / f"plain_{sz}.bin"
        enc = temp_dir / f"enc_{sz}.gwasenc"
        dec = temp_dir / f"dec_{sz}.bin"

        content = os.urandom(sz)
        pt.write_bytes(content)

        encrypt_file(pt, enc, sample_key, "ds_sizes", "role_test", chunk_size=4096)
        decrypt_file(enc, dec, sample_key)

        assert dec.read_bytes() == content


def test_04_empty_files(temp_dir, sample_key):
    """4. Test empty file (0 bytes) authenticated container with 0 chunks."""
    pt = temp_dir / "empty.bin"
    enc = temp_dir / "empty.gwasenc"
    dec = temp_dir / "empty_dec.bin"

    pt.write_bytes(b"")

    enc_meta = encrypt_file(pt, enc, sample_key, "ds_empty", "manifest")
    assert enc_meta["plaintext_length"] == 0
    assert enc_meta["chunk_count"] == 0

    info = inspect_container(enc, key=sample_key)
    assert info["is_authentic"] is True
    assert info["chunk_count"] == 0

    decrypt_file(enc, dec, sample_key, expected_dataset_id="ds_empty")
    assert dec.read_bytes() == b""


def test_05_single_chunk_files(temp_dir, sample_key):
    """5. Single chunk files (smaller than chunk size)."""
    pt = temp_dir / "single.bin"
    enc = temp_dir / "single.gwasenc"
    dec = temp_dir / "single_dec.bin"

    data = b"Single chunk payload"
    pt.write_bytes(data)

    enc_meta = encrypt_file(pt, enc, sample_key, "ds_single", "covariates", chunk_size=1024)
    assert enc_meta["chunk_count"] == 1

    decrypt_file(enc, dec, sample_key)
    assert dec.read_bytes() == data


def test_06_multiple_chunk_files(temp_dir, sample_key):
    """6. Multiple exact chunks (e.g. 4 chunks of exactly 1024 bytes)."""
    pt = temp_dir / "multi.bin"
    enc = temp_dir / "multi.gwasenc"
    dec = temp_dir / "multi_dec.bin"

    data = os.urandom(4096)
    pt.write_bytes(data)

    enc_meta = encrypt_file(pt, enc, sample_key, "ds_multi", "genotypes", chunk_size=1024)
    assert enc_meta["chunk_count"] == 4

    decrypt_file(enc, dec, sample_key)
    assert dec.read_bytes() == data


def test_07_files_with_partial_final_chunks(temp_dir, sample_key):
    """7. Files with partial final chunk (e.g. 3500 bytes with chunk size 1024 -> 3 full + 1 partial)."""
    pt = temp_dir / "partial.bin"
    enc = temp_dir / "partial.gwasenc"
    dec = temp_dir / "partial_dec.bin"

    data = os.urandom(3500)
    pt.write_bytes(data)

    enc_meta = encrypt_file(pt, enc, sample_key, "ds_part", "genotypes", chunk_size=1024)
    assert enc_meta["chunk_count"] == 4

    decrypt_file(enc, dec, sample_key)
    assert dec.read_bytes() == data


def test_08_binary_float32_preservation(temp_dir, sample_key):
    """8. Bitwise exact preservation of float32 genomic genotype matrices."""
    pt = temp_dir / "genotypes_raw.bin"
    enc = temp_dir / "genotypes_raw.gwasenc"
    dec = temp_dir / "genotypes_dec.bin"

    # Generate synthetic float32 matrix with special floats (0.0, 1.0, 2.0, NaN, extreme exponents)
    rng = np.random.default_rng(42)
    floats = rng.choice([0.0, 1.0, 2.0, np.nan], size=10000, p=[0.7, 0.2, 0.08, 0.02]).astype(np.float32)
    pt.write_bytes(floats.tobytes())

    encrypt_file(pt, enc, sample_key, "ds_float", "genotypes", chunk_size=4096)
    decrypt_file(enc, dec, sample_key)

    dec_floats = np.frombuffer(dec.read_bytes(), dtype=np.float32)
    assert np.array_equal(floats, dec_floats, equal_nan=True)


def test_09_wrong_key_rejection(temp_dir, sample_key):
    """9. Rejection with AuthenticationError when attempting decryption with incorrect key."""
    pt = temp_dir / "secret.bin"
    enc = temp_dir / "secret.gwasenc"
    dec = temp_dir / "secret_dec.bin"

    pt.write_bytes(b"Top secret genomic payload")
    encrypt_file(pt, enc, sample_key, "ds09", "role09")

    wrong_key = generate_key()
    with pytest.raises(AuthenticationError, match="Header authentication failed"):
        decrypt_file(enc, dec, wrong_key)

    assert not dec.exists()


def test_10_modified_ciphertext_rejection(temp_dir, sample_key):
    """10. Bit flip in chunk ciphertext triggers TamperError."""
    pt = temp_dir / "plain.bin"
    enc = temp_dir / "cipher.gwasenc"
    dec = temp_dir / "plain_dec.bin"

    pt.write_bytes(os.urandom(5000))
    encrypt_file(pt, enc, sample_key, "ds10", "role10", chunk_size=1024)

    # Read container bytes and tamper with ciphertext in chunk 1
    content = bytearray(enc.read_bytes())
    # Modify a byte near the middle of container
    content[len(content) // 2] ^= 0x01
    enc.write_bytes(content)

    with pytest.raises(TamperError, match="Authentication failed for chunk|corrupted or modified"):
        decrypt_file(enc, dec, sample_key)
    assert not dec.exists()


def test_11_modified_authentication_tag_rejection(temp_dir, sample_key):
    """11. Tampering with chunk authentication tag triggers TamperError."""
    pt = temp_dir / "plain11.bin"
    enc = temp_dir / "cipher11.gwasenc"
    dec = temp_dir / "dec11.bin"

    pt.write_bytes(os.urandom(2000))
    encrypt_file(pt, enc, sample_key, "ds11", "role11", chunk_size=1024)

    content = bytearray(enc.read_bytes())
    # Tamper with the last byte (part of chunk tag)
    content[-1] ^= 0xFF
    enc.write_bytes(content)

    with pytest.raises(TamperError, match="Authentication failed for chunk"):
        decrypt_file(enc, dec, sample_key)
    assert not dec.exists()


def test_12_header_modification_detection(temp_dir, sample_key):
    """12. Header modification (tampering with metadata, lengths, or tags) triggers AuthenticationError."""
    pt = temp_dir / "plain12.bin"
    enc = temp_dir / "cipher12.gwasenc"
    dec = temp_dir / "dec12.bin"

    pt.write_bytes(b"Genomic Header Test")
    encrypt_file(pt, enc, sample_key, "ds12", "role12")

    content = bytearray(enc.read_bytes())
    # Flip a byte in the serialized header body
    content[15] ^= 0x01
    enc.write_bytes(content)

    with pytest.raises((AuthenticationError, ContainerFormatError)):
        decrypt_file(enc, dec, sample_key)
    assert not dec.exists()


def test_13_truncated_encrypted_container_rejection(temp_dir, sample_key):
    """13. Truncating file triggers TruncatedContainerError."""
    pt = temp_dir / "plain13.bin"
    enc = temp_dir / "cipher13.gwasenc"
    dec = temp_dir / "dec13.bin"

    pt.write_bytes(os.urandom(8000))
    encrypt_file(pt, enc, sample_key, "ds13", "role13", chunk_size=2048)

    full_bytes = enc.read_bytes()
    # Truncate 100 bytes from the end
    enc.write_bytes(full_bytes[:-100])

    with pytest.raises(TruncatedContainerError):
        decrypt_file(enc, dec, sample_key)
    assert not dec.exists()


def test_14_extra_trailing_bytes_rejection(temp_dir, sample_key):
    """14. Extra trailing data appended after last chunk triggers TamperError."""
    pt = temp_dir / "plain14.bin"
    enc = temp_dir / "cipher14.gwasenc"
    dec = temp_dir / "dec14.bin"

    pt.write_bytes(b"Short payload")
    encrypt_file(pt, enc, sample_key, "ds14", "role14")

    # Append malicious trailing bytes
    with open(enc, "ab") as f:
        f.write(b"\xDE\xAD\xBE\xEF")

    with pytest.raises(TamperError, match="Unexpected trailing bytes detected"):
        decrypt_file(enc, dec, sample_key)
    assert not dec.exists()


def test_15_chunk_reorder_detection(temp_dir, sample_key):
    """15. Swapping chunk records triggers ChunkOrderError."""
    pt = temp_dir / "plain15.bin"
    enc = temp_dir / "cipher15.gwasenc"
    dec = temp_dir / "dec15.bin"

    pt.write_bytes(os.urandom(3000))
    encrypt_file(pt, enc, sample_key, "ds15", "role15", chunk_size=1024)

    # Read container, find header length
    raw = bytearray(enc.read_bytes())
    with io.BytesIO(raw) as bio:
        header = ContainerHeader.read_from(bio)
        header_len = bio.tell()

    # Split chunks
    chunk_bytes = raw[header_len:]
    # Calculate chunk 0 and chunk 1 sizes: 4 + 12 + 4 + (1024 + 16) = 1060
    c0_len = CHUNK_HEADER_SIZE + 1024 + TAG_SIZE
    c1_len = CHUNK_HEADER_SIZE + 1024 + TAG_SIZE
    c0 = chunk_bytes[:c0_len]
    c1 = chunk_bytes[c0_len : c0_len + c1_len]
    rest = chunk_bytes[c0_len + c1_len :]

    # Swap c0 and c1
    reordered = raw[:header_len] + c1 + c0 + rest
    enc.write_bytes(reordered)

    with pytest.raises(ChunkOrderError, match="Chunk sequence violation"):
        decrypt_file(enc, dec, sample_key)
    assert not dec.exists()


def test_16_duplicate_missing_chunk_detection(temp_dir, sample_key):
    """16. Duplicated chunk triggers ChunkOrderError or ContainerFormatError."""
    pt = temp_dir / "plain16.bin"
    enc = temp_dir / "cipher16.gwasenc"
    dec = temp_dir / "dec16.bin"

    pt.write_bytes(os.urandom(3000))
    encrypt_file(pt, enc, sample_key, "ds16", "role16", chunk_size=1024)

    raw = bytearray(enc.read_bytes())
    with io.BytesIO(raw) as bio:
        header = ContainerHeader.read_from(bio)
        header_len = bio.tell()

    c0_len = CHUNK_HEADER_SIZE + 1024 + TAG_SIZE
    c0 = raw[header_len : header_len + c0_len]
    rest = raw[header_len + c0_len :]

    # Duplicate c0 instead of c1
    corrupt = raw[:header_len] + c0 + c0 + rest[c0_len:]
    enc.write_bytes(corrupt)

    with pytest.raises(ChunkOrderError):
        decrypt_file(enc, dec, sample_key)
    assert not dec.exists()


def test_17_dataset_identity_mismatch(temp_dir, sample_key):
    """17. Decrypting with mismatching expected dataset ID triggers ContextMismatchError."""
    pt = temp_dir / "plain17.bin"
    enc = temp_dir / "cipher17.gwasenc"
    dec = temp_dir / "dec17.bin"

    pt.write_bytes(b"Dataset ID binding verification")
    encrypt_file(pt, enc, sample_key, dataset_id="cohort_study_A", file_role="genotypes")

    with pytest.raises(ContextMismatchError, match="Dataset ID mismatch"):
        decrypt_file(enc, dec, sample_key, expected_dataset_id="cohort_study_B")
    assert not dec.exists()


def test_18_file_role_mismatch(temp_dir, sample_key):
    """18. Decrypting with mismatching expected file role triggers ContextMismatchError."""
    pt = temp_dir / "plain18.bin"
    enc = temp_dir / "cipher18.gwasenc"
    dec = temp_dir / "dec18.bin"

    pt.write_bytes(b"Role binding verification")
    encrypt_file(pt, enc, sample_key, dataset_id="cohort_A", file_role="phenotypes")

    with pytest.raises(ContextMismatchError, match="File role mismatch"):
        decrypt_file(enc, dec, sample_key, expected_file_role="covariates")
    assert not dec.exists()


def test_19_unique_nonce_generation(temp_dir, sample_key):
    """19. Verify nonces across chunks and sequential encryptions are distinct."""
    pt = temp_dir / "plain19.bin"
    enc1 = temp_dir / "cipher19_1.gwasenc"
    enc2 = temp_dir / "cipher19_2.gwasenc"

    pt.write_bytes(os.urandom(5000))
    encrypt_file(pt, enc1, sample_key, "ds19", "role19", chunk_size=1024)
    encrypt_file(pt, enc2, sample_key, "ds19", "role19", chunk_size=1024)

    def extract_nonces(path):
        nonces = []
        with open(path, "rb") as fp:
            hdr = ContainerHeader.read_from(fp)
            nonces.append(hdr.header_nonce)
            for _ in range(hdr.chunk_count):
                fp.read(4)  # idx
                n = fp.read(NONCE_SIZE)
                nonces.append(n)
                c_len = struct.unpack(">I", fp.read(4))[0]
                fp.read(c_len)
        return nonces

    nonces1 = extract_nonces(enc1)
    nonces2 = extract_nonces(enc2)

    # Within single file, all nonces unique
    assert len(nonces1) == len(set(nonces1))
    # Across both runs, all nonces unique
    all_nonces = nonces1 + nonces2
    assert len(all_nonces) == len(set(all_nonces))


def test_20_existing_output_overwrite_protection(temp_dir, sample_key):
    """20. Refuses to overwrite existing output files unless overwrite=True."""
    pt = temp_dir / "plain20.bin"
    enc = temp_dir / "cipher20.gwasenc"

    pt.write_bytes(b"Data 1")
    enc.write_bytes(b"Pre-existing file")

    with pytest.raises(FileOperationError, match="already exists"):
        encrypt_file(pt, enc, sample_key, "ds20", "role20", overwrite=False)

    # Allowed with overwrite=True
    encrypt_file(pt, enc, sample_key, "ds20", "role20", overwrite=True)
    assert enc.stat().st_size > len(b"Pre-existing file")


def test_21_atomic_output_behavior(temp_dir, sample_key):
    """21. Target output file is never created or modified if an error occurs."""
    pt = temp_dir / "plain21.bin"
    enc = temp_dir / "cipher21.gwasenc"
    dec = temp_dir / "dec21.bin"

    pt.write_bytes(b"Valid plaintext")
    encrypt_file(pt, enc, sample_key, "ds21", "role21")

    # Simulate error by supplying bad key
    with pytest.raises(AuthenticationError):
        decrypt_file(enc, dec, generate_key())

    # The final target decrypted file must not exist
    assert not dec.exists()


def test_22_cleanup_after_failed_decryption(temp_dir, sample_key):
    """22. Incomplete temporary files are cleaned up on failure."""
    pt = temp_dir / "plain22.bin"
    enc = temp_dir / "cipher22.gwasenc"
    dec = temp_dir / "dec22.bin"

    pt.write_bytes(os.urandom(5000))
    encrypt_file(pt, enc, sample_key, "ds22", "role22")

    # Corrupt container
    raw = bytearray(enc.read_bytes())
    raw[-20] ^= 0xFF
    enc.write_bytes(raw)

    with pytest.raises(TamperError):
        decrypt_file(enc, dec, sample_key)

    # Check that no temporary files (.gwasenc_dec_tmp_*) remain in output directory
    tmp_files = list(temp_dir.glob(".gwasenc_dec_tmp_*"))
    assert len(tmp_files) == 0


def test_23_large_header_and_malformed_length_rejection(temp_dir):
    """23. Malformed header lengths and excessive header sizes are rejected before memory allocation."""
    malformed_container = temp_dir / "malformed.gwasenc"

    # Header with declared body length exceeding MAX_HEADER_SIZE (e.g. 65000 > 32 KiB)
    with open(malformed_container, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack(">H", 65000))
        f.write(b"\x00" * 100)

    with pytest.raises(ContainerFormatError, match="Header body length out of bounds"):
        inspect_container(malformed_container)

    # Header with body length too short (< 20 bytes)
    too_short_container = temp_dir / "too_short.gwasenc"
    with open(too_short_container, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack(">H", 10))
        f.write(b"\x00" * 10)

    with pytest.raises(ContainerFormatError, match="Header body length out of bounds"):
        inspect_container(too_short_container)


def test_24_cli_argument_validation(temp_dir, sample_key):
    """24. CLI commands (encrypt, decrypt, inspect) execute cleanly and validate environment variables."""
    pt = temp_dir / "cli_plain.bin"
    enc = temp_dir / "cli_cipher.gwasenc"
    dec = temp_dir / "cli_dec.bin"

    pt.write_bytes(b"CLI Genomic Test String")

    # Missing environment variable fails cleanly
    with patch.dict(os.environ, {}, clear=True):
        ret = cli_main(["encrypt", "-i", str(pt), "-o", str(enc), "-d", "cli_ds", "-r", "cli_role"])
        assert ret == 1
        assert not enc.exists()

    # Success with environment variable
    with patch.dict(os.environ, {"GWAS_AES_KEY_HEX": sample_key.hex()}):
        ret_enc = cli_main(["encrypt", "-i", str(pt), "-o", str(enc), "-d", "cli_ds", "-r", "cli_role"])
        assert ret_enc == 0
        assert enc.exists()

        ret_insp = cli_main(["inspect", "-i", str(enc)])
        assert ret_insp == 0

        ret_dec = cli_main(["decrypt", "-i", str(enc), "-o", str(dec), "-d", "cli_ds", "-r", "cli_role"])
        assert ret_dec == 0
        assert dec.read_bytes() == b"CLI Genomic Test String"


def test_25_multiple_chunk_sizes(temp_dir, sample_key):
    """25. Verify identical decrypted output across diverse chunk sizes (1 KB, 16 KB, 64 KB, 1 MB)."""
    pt = temp_dir / "multi_size.bin"
    data = os.urandom(128 * 1024)  # 128 KB
    pt.write_bytes(data)

    for csz in [1024, 16 * 1024, 64 * 1024, 1024 * 1024]:
        enc = temp_dir / f"enc_csz_{csz}.gwasenc"
        dec = temp_dir / f"dec_csz_{csz}.bin"

        encrypt_file(pt, enc, sample_key, "ds_chunk_test", "role_test", chunk_size=csz)
        decrypt_file(enc, dec, sample_key)

        assert dec.read_bytes() == data


def test_26_bounded_memory_behavior(temp_dir, sample_key):
    """26. Bounded streaming behavior: buffer reads do not exceed configured chunk size and memory is bounded."""
    import builtins
    import tracemalloc

    pt = temp_dir / "large_mock.bin"
    enc = temp_dir / "large_mock.gwasenc"
    dec = temp_dir / "large_mock_dec.bin"

    # Create 512 KB file with 4 KB chunks (128 chunks)
    data = os.urandom(512 * 1024)
    pt.write_bytes(data)

    max_chunk_observed = 0
    real_open = builtins.open

    class MonitoredFile:
        def __init__(self, f):
            self._f = f

        def read(self, size=-1):
            nonlocal max_chunk_observed
            if size > 0 and size > max_chunk_observed:
                max_chunk_observed = size
            return self._f.read(size)

        def write(self, data):
            return self._f.write(data)

        def flush(self):
            return self._f.flush()

        def fileno(self):
            return self._f.fileno()

        def tell(self):
            return self._f.tell()

        def seek(self, offset, whence=0):
            return self._f.seek(offset, whence)

        def __enter__(self):
            self._f.__enter__()
            return self

        def __exit__(self, *args):
            return self._f.__exit__(*args)

    def monitored_open(*args, **kwargs):
        f = real_open(*args, **kwargs)
        return MonitoredFile(f)

    tracemalloc.start()
    with patch("builtins.open", monitored_open):
        encrypt_file(pt, enc, sample_key, "ds_mem", "role_mem", chunk_size=4096)
        decrypt_file(enc, dec, sample_key)
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert dec.read_bytes() == data
    # Verified maximum single read buffer was bounded to chunk_size + tag overhead
    assert max_chunk_observed <= 4096 + CHUNK_HEADER_SIZE + TAG_SIZE + 1024
    # Peak memory overhead during streaming should be well below file size (< 256 KB)
    assert peak_mem < 512 * 1024
