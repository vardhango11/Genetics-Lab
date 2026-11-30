"""
benchmarks/crypto_benchmark.py - AES-128-GCM Cryptographic Performance Benchmark Engine.

Measures:
  1. Encryption wall-clock time and throughput (MB/s)
  2. Decryption wall-clock time and throughput (MB/s)
  3. Container overhead (bytes and percentage) across chunk sizes
  4. Bit-for-bit round-trip integrity verification via SHA-256
  5. Statistical summaries across warmup and measured repetitions
  6. Zero secret leakage: ephemeral in-memory keys are never logged or exported
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import secrets
import shutil
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from privacy.crypto_engine import decrypt_file, encrypt_file


CRYPTO_BENCHMARK_COLUMNS: List[str] = [
    "timestamp_utc",
    "run_id",
    "repetition_index",
    "is_warmup",
    "source_type",
    "plaintext_bytes",
    "ciphertext_bytes",
    "overhead_bytes",
    "overhead_pct",
    "chunk_size",
    "encryption_wall_ms",
    "decryption_wall_ms",
    "encryption_mb_s",
    "decryption_mb_s",
    "sha256_verified",
    "status",
]


@dataclass
class CryptoBenchmarkRecord:
    """Represents a single measured cryptographic repetition."""

    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    run_id: str = ""
    repetition_index: int = 0
    is_warmup: bool = False
    source_type: str = "synthetic"  # "synthetic" or "file"
    plaintext_bytes: int = 0
    ciphertext_bytes: int = 0
    overhead_bytes: int = 0
    overhead_pct: float = 0.0
    chunk_size: int = 4194304
    encryption_wall_ms: float = 0.0
    decryption_wall_ms: float = 0.0
    encryption_mb_s: float = 0.0
    decryption_mb_s: float = 0.0
    sha256_verified: bool = False
    status: str = "COMPLETED"

    def to_csv_row(self) -> Dict[str, str]:
        """Formats the record into a dictionary matching CRYPTO_BENCHMARK_COLUMNS."""
        return {
            "timestamp_utc": self.timestamp_utc,
            "run_id": self.run_id,
            "repetition_index": str(self.repetition_index),
            "is_warmup": "true" if self.is_warmup else "false",
            "source_type": self.source_type,
            "plaintext_bytes": str(self.plaintext_bytes),
            "ciphertext_bytes": str(self.ciphertext_bytes),
            "overhead_bytes": str(self.overhead_bytes),
            "overhead_pct": f"{self.overhead_pct:.6f}",
            "chunk_size": str(self.chunk_size),
            "encryption_wall_ms": f"{self.encryption_wall_ms:.4f}",
            "decryption_wall_ms": f"{self.decryption_wall_ms:.4f}",
            "encryption_mb_s": f"{self.encryption_mb_s:.4f}",
            "decryption_mb_s": f"{self.decryption_mb_s:.4f}",
            "sha256_verified": "true" if self.sha256_verified else "false",
            "status": self.status,
        }


def write_crypto_benchmark_records(
    records: Sequence[CryptoBenchmarkRecord],
    csv_path: Path | str,
    append: bool = True,
) -> None:
    """Appends or writes cryptographic benchmark records to CSV."""
    path = Path(csv_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = path.is_file() and path.stat().st_size > 0
    mode = "a" if (append and file_exists) else "w"

    with open(path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CRYPTO_BENCHMARK_COLUMNS)
        if not file_exists or mode == "w":
            writer.writeheader()
        for rec in records:
            writer.writerow(rec.to_csv_row())


def benchmark_single_pass(
    source_file: Path,
    key: bytes,
    chunk_size: int,
    is_warmup: bool,
    repetition_index: int,
    run_id: str,
    source_type: str = "synthetic",
    dataset_id: str = "crypto_bench",
    file_role: str = "benchmark_payload",
) -> CryptoBenchmarkRecord:
    """
    Executes one timed round-trip encryption and decryption pass.

    Uses temporary files in an isolated temporary directory and guarantees cleanup.
    """
    plaintext_bytes = source_file.stat().st_size

    # Compute original SHA-256
    hasher_orig = hashlib.sha256()
    with open(source_file, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher_orig.update(chunk)
    orig_sha256 = hasher_orig.hexdigest()

    temp_dir = tempfile.mkdtemp(prefix=".crypto_bench_")
    try:
        container_path = Path(temp_dir) / "payload.gwasenc"
        decrypted_path = Path(temp_dir) / "payload.decrypted"

        # 1. Measure Encryption Wall-Clock
        t0_enc = time.perf_counter()
        enc_info = encrypt_file(
            input_path=source_file,
            output_path=container_path,
            key=key,
            dataset_id=dataset_id,
            file_role=file_role,
            chunk_size=chunk_size,
            overwrite=True,
        )
        t1_enc = time.perf_counter()
        enc_time_s = max(1e-9, t1_enc - t0_enc)
        enc_time_ms = enc_time_s * 1000.0

        ciphertext_bytes = container_path.stat().st_size
        overhead_bytes = ciphertext_bytes - plaintext_bytes
        overhead_pct = (overhead_bytes / plaintext_bytes * 100.0) if plaintext_bytes > 0 else 0.0

        # 2. Measure Decryption Wall-Clock
        t0_dec = time.perf_counter()
        dec_info = decrypt_file(
            input_path=container_path,
            output_path=decrypted_path,
            key=key,
            expected_dataset_id=dataset_id,
            expected_file_role=file_role,
            overwrite=True,
        )
        t1_dec = time.perf_counter()
        dec_time_s = max(1e-9, t1_dec - t0_dec)
        dec_time_ms = dec_time_s * 1000.0

        # 3. Verify Decrypted SHA-256
        hasher_dec = hashlib.sha256()
        with open(decrypted_path, "rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                hasher_dec.update(chunk)
        dec_sha256 = hasher_dec.hexdigest()

        sha256_match = (orig_sha256 == dec_sha256)
        if not sha256_match:
            raise ValueError("Decrypted payload SHA-256 does not match original plaintext!")

        enc_mb_s = (plaintext_bytes / 1e6) / enc_time_s
        dec_mb_s = (plaintext_bytes / 1e6) / dec_time_s

        return CryptoBenchmarkRecord(
            run_id=run_id,
            repetition_index=repetition_index,
            is_warmup=is_warmup,
            source_type=source_type,
            plaintext_bytes=plaintext_bytes,
            ciphertext_bytes=ciphertext_bytes,
            overhead_bytes=overhead_bytes,
            overhead_pct=overhead_pct,
            chunk_size=chunk_size,
            encryption_wall_ms=enc_time_ms,
            decryption_wall_ms=dec_time_ms,
            encryption_mb_s=enc_mb_s,
            decryption_mb_s=dec_mb_s,
            sha256_verified=sha256_match,
            status="COMPLETED",
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def run_crypto_benchmark(
    source_path: Optional[Path | str] = None,
    size_mb: float = 10.0,
    chunk_size: int = 4194304,
    repetitions: int = 3,
    warmup_runs: int = 1,
    output_path: Path | str = "results/encryption_benchmark.csv",
    run_label: str = "",
) -> List[CryptoBenchmarkRecord]:
    """
    Executes a complete cryptographic benchmark series.

    Args:
        source_path: Optional file to encrypt. If None, generates synthetic random buffer.
        size_mb: Size of synthetic buffer in MB if source_path is None.
        chunk_size: Target container chunk size in bytes.
        repetitions: Number of measured repetitions.
        warmup_runs: Number of unmeasured warm-up iterations.
        output_path: Path to append result records.
        run_label: Optional label for this benchmark run.

    Returns:
        List of generated CryptoBenchmarkRecord objects.
    """
    run_id = f"crypto_{uuid.uuid4().hex[:8]}" + (f"_{run_label}" if run_label else "")
    temp_synthetic_dir: Optional[str] = None
    input_file: Path

    if source_path is not None:
        input_file = Path(source_path).resolve()
        if not input_file.is_file():
            raise FileNotFoundError(f"Source file '{input_file}' not found.")
        source_type = "file"
    else:
        source_type = "synthetic"
        temp_synthetic_dir = tempfile.mkdtemp(prefix=".crypto_synth_")
        input_file = Path(temp_synthetic_dir) / "synthetic_payload.bin"
        # Generate deterministic synthetic buffer with pseudo-random content
        target_bytes = int(size_mb * 1024 * 1024)
        block = b"GENOMIC_ENCRYPTION_BENCHMARK_BLOCK_0123456789ABCDEF" * 64  # 3200 bytes
        with open(input_file, "wb") as f:
            written = 0
            while written < target_bytes:
                to_write = min(len(block), target_bytes - written)
                f.write(block[:to_write])
                written += to_write

    all_records: List[CryptoBenchmarkRecord] = []

    try:
        # Generate single ephemeral 128-bit key for this benchmark series
        # Kept strictly in memory; never written to CSV or stdout
        ephemeral_key = secrets.token_bytes(16)

        total_runs = warmup_runs + repetitions
        for idx in range(total_runs):
            is_warm = idx < warmup_runs
            rep_idx = (idx - warmup_runs + 1) if not is_warm else (idx + 1)

            record = benchmark_single_pass(
                source_file=input_file,
                key=ephemeral_key,
                chunk_size=chunk_size,
                is_warmup=is_warm,
                repetition_index=rep_idx,
                run_id=run_id,
                source_type=source_type,
            )
            all_records.append(record)

        write_crypto_benchmark_records(all_records, output_path, append=True)
        return all_records

    finally:
        if temp_synthetic_dir is not None:
            shutil.rmtree(temp_synthetic_dir, ignore_errors=True)


def main() -> int:
    """CLI driver for the encryption benchmark engine."""
    parser = argparse.ArgumentParser(
        description="AES-128-GCM Cryptographic Performance Benchmark Engine."
    )
    parser.add_argument(
        "--file",
        dest="source_file",
        type=str,
        default=None,
        help="Path to existing file to encrypt/decrypt (e.g. genotypes.bin).",
    )
    parser.add_argument(
        "--size-mb",
        dest="size_mb",
        type=float,
        default=10.0,
        help="Size in MB for synthetic payload if --file is omitted [default: 10.0].",
    )
    parser.add_argument(
        "--chunk-size",
        dest="chunk_size",
        type=int,
        default=4194304,
        help="Container chunk size in bytes [default: 4194304 (4 MB)].",
    )
    parser.add_argument(
        "--repetitions",
        dest="repetitions",
        type=int,
        default=3,
        help="Number of measured benchmark repetitions [default: 3].",
    )
    parser.add_argument(
        "--warmup-runs",
        dest="warmup_runs",
        type=int,
        default=1,
        help="Number of initial unmeasured warm-up runs [default: 1].",
    )
    parser.add_argument(
        "--output",
        dest="output_path",
        type=str,
        default="results/encryption_benchmark.csv",
        help="Destination path for results CSV [default: results/encryption_benchmark.csv].",
    )
    parser.add_argument(
        "--run-label",
        dest="run_label",
        type=str,
        default="",
        help="Optional label to append to the run_id.",
    )

    args = parser.parse_args()

    print("=========================================================")
    print(" AES-128-GCM Cryptographic Benchmark Engine")
    print("=========================================================")
    print(f"Source:        {args.source_file or f'Synthetic ({args.size_mb:.2f} MB)'}")
    print(f"Chunk size:    {args.chunk_size:,} bytes")
    print(f"Warmup runs:   {args.warmup_runs}")
    print(f"Repetitions:   {args.repetitions}")
    print(f"Output CSV:    {args.output_path}")
    print("=========================================================")

    records = run_crypto_benchmark(
        source_path=args.source_file,
        size_mb=args.size_mb,
        chunk_size=args.chunk_size,
        repetitions=args.repetitions,
        warmup_runs=args.warmup_runs,
        output_path=args.output_path,
        run_label=args.run_label,
    )

    measured = [r for r in records if not r.is_warmup]
    if measured:
        enc_speeds = [r.encryption_mb_s for r in measured]
        dec_speeds = [r.decryption_mb_s for r in measured]
        avg_enc = sum(enc_speeds) / len(enc_speeds)
        avg_dec = sum(dec_speeds) / len(dec_speeds)
        overhead_pct = measured[0].overhead_pct

        print("\n--- Summary Across Measured Repetitions ---")
        print(f"Plaintext size:       {measured[0].plaintext_bytes:,} bytes")
        print(f"Ciphertext size:      {measured[0].ciphertext_bytes:,} bytes")
        print(f"Container overhead:   {measured[0].overhead_bytes:,} bytes ({overhead_pct:.4f}%)")
        print(f"Mean Encryption:      {avg_enc:.2f} MB/s (min: {min(enc_speeds):.2f}, max: {max(enc_speeds):.2f})")
        print(f"Mean Decryption:      {avg_dec:.2f} MB/s (min: {min(dec_speeds):.2f}, max: {max(dec_speeds):.2f})")
        print(f"All SHA-256 verified: {all(r.sha256_verified for r in measured)}")
        print(f"Results appended to:  {args.output_path}")
        print("=========================================================")

    return 0


if __name__ == "__main__":
    sys.exit(main())
