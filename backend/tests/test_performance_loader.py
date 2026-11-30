"""
tests/test_performance_loader.py - Test Suite for Performance Data Ingestion & Validation.

Covers:
  - Canonical visualizations/ package resolution
  - Benchmark CSV schema parsing
  - Native metrics JSON parsing
  - Missing column detection and negative duration rejection
  - Non-numeric and corrupt row handling
  - Warmup and failed-run exclusion
  - Unvalidated-run segregation
  - Duplicate repetition deduplication
  - Model and tier validation
"""

import csv
import json
import os
import tempfile
from pathlib import Path
import pytest

from visualizations.performance_loader import (
    load_benchmark_csv,
    load_crypto_csv,
    load_native_metrics,
    load_performance_data,
    parse_benchmark_record_from_dict,
    parse_crypto_record_from_dict,
    discover_benchmark_files,
    discover_crypto_files,
)
from benchmarks.metrics import BENCHMARK_CSV_COLUMNS


@pytest.fixture
def sample_benchmark_csv(tmp_path) -> Path:
    """Creates a temporary benchmark CSV with valid, warmup, and failed rows."""
    csv_path = tmp_path / "test_benchmark_results.csv"
    headers = BENCHMARK_CSV_COLUMNS
    rows = [
        # Warmup row
        {
            "timestamp_utc": "2026-11-20T12:00:00Z",
            "run_id": "TEST_FIXTURE_run1",
            "repetition_index": "1",
            "is_warmup": "true",
            "dataset_tier": "10mb",
            "dataset_id": "test_10mb",
            "model": "linear",
            "sample_count": "2048",
            "covariate_count": "3",
            "original_variants": "1221",
            "analyzed_variants": "1221",
            "genotype_bytes": "10002432",
            "analyzed_genotype_bytes": "10002432",
            "chunk_size": "512",
            "gpu_name": "NVIDIA RTX 2000 Ada",
            "cuda_runtime_version": "13.3",
            "total_wall_ms": "125.0",
            "initialization_wall_ms": "15.0",
            "gpu_precomputation_ms": "2.5",
            "gpu_regression_ms": "45.0",
            "h2d_ms": "10.0",
            "d2h_ms": "2.0",
            "observed_peak_vram_bytes": "150000000",
            "vram_measurement_scope": "process_specific",
            "gpu_utilization_mean_pct": "75.0",
            "variants_per_sec_wall": "9768.0",
            "variants_per_sec_kernel": "27133.3",
            "observations_per_sec_wall": "20004864.0",
            "observations_per_sec_kernel": "55569066.7",
            "successful_variants": "1221",
            "failed_variants": "0",
            "validation_status": "VALIDATED",
            "benchmark_status": "WARMUP",
            "benchmark_accepted": "false",
            "metrics_file": "",
            "log_file": "",
        },
        # Valid repetition 1
        {
            "timestamp_utc": "2026-11-20T12:01:00Z",
            "run_id": "TEST_FIXTURE_run1",
            "repetition_index": "1",
            "is_warmup": "false",
            "dataset_tier": "10mb",
            "dataset_id": "test_10mb",
            "model": "linear",
            "sample_count": "2048",
            "covariate_count": "3",
            "original_variants": "1221",
            "analyzed_variants": "1221",
            "genotype_bytes": "10002432",
            "analyzed_genotype_bytes": "10002432",
            "chunk_size": "512",
            "gpu_name": "NVIDIA RTX 2000 Ada",
            "cuda_runtime_version": "13.3",
            "total_wall_ms": "115.0",
            "initialization_wall_ms": "12.0",
            "gpu_precomputation_ms": "2.3",
            "gpu_regression_ms": "42.0",
            "h2d_ms": "9.5",
            "d2h_ms": "1.8",
            "observed_peak_vram_bytes": "150000000",
            "vram_measurement_scope": "process_specific",
            "gpu_utilization_mean_pct": "78.0",
            "variants_per_sec_wall": "10617.4",
            "variants_per_sec_kernel": "29071.4",
            "observations_per_sec_wall": "21744417.4",
            "observations_per_sec_kernel": "59538285.7",
            "successful_variants": "1221",
            "failed_variants": "0",
            "validation_status": "VALIDATED",
            "benchmark_status": "COMPLETED",
            "benchmark_accepted": "true",
            "metrics_file": "",
            "log_file": "",
        },
        # Valid repetition 2
        {
            "timestamp_utc": "2026-11-20T12:02:00Z",
            "run_id": "TEST_FIXTURE_run1",
            "repetition_index": "2",
            "is_warmup": "false",
            "dataset_tier": "10mb",
            "dataset_id": "test_10mb",
            "model": "linear",
            "sample_count": "2048",
            "covariate_count": "3",
            "original_variants": "1221",
            "analyzed_variants": "1221",
            "genotype_bytes": "10002432",
            "analyzed_genotype_bytes": "10002432",
            "chunk_size": "512",
            "gpu_name": "NVIDIA RTX 2000 Ada",
            "cuda_runtime_version": "13.3",
            "total_wall_ms": "112.0",
            "initialization_wall_ms": "11.0",
            "gpu_precomputation_ms": "2.2",
            "gpu_regression_ms": "41.0",
            "h2d_ms": "9.4",
            "d2h_ms": "1.7",
            "observed_peak_vram_bytes": "150000000",
            "vram_measurement_scope": "process_specific",
            "gpu_utilization_mean_pct": "80.0",
            "variants_per_sec_wall": "10901.8",
            "variants_per_sec_kernel": "29780.5",
            "observations_per_sec_wall": "22326866.1",
            "observations_per_sec_kernel": "60990439.0",
            "successful_variants": "1221",
            "failed_variants": "0",
            "validation_status": "VALIDATED",
            "benchmark_status": "COMPLETED",
            "benchmark_accepted": "true",
            "metrics_file": "",
            "log_file": "",
        },
        # Failed execution row
        {
            "timestamp_utc": "2026-11-20T12:03:00Z",
            "run_id": "TEST_FIXTURE_run1",
            "repetition_index": "3",
            "is_warmup": "false",
            "dataset_tier": "10mb",
            "dataset_id": "test_10mb",
            "model": "linear",
            "sample_count": "2048",
            "covariate_count": "3",
            "original_variants": "1221",
            "analyzed_variants": "1221",
            "genotype_bytes": "10002432",
            "analyzed_genotype_bytes": "10002432",
            "chunk_size": "512",
            "gpu_name": "NVIDIA RTX 2000 Ada",
            "cuda_runtime_version": "13.3",
            "total_wall_ms": "50.0",
            "initialization_wall_ms": "5.0",
            "gpu_precomputation_ms": "",
            "gpu_regression_ms": "",
            "h2d_ms": "",
            "d2h_ms": "",
            "observed_peak_vram_bytes": "",
            "vram_measurement_scope": "none",
            "gpu_utilization_mean_pct": "",
            "variants_per_sec_wall": "0.0",
            "variants_per_sec_kernel": "",
            "observations_per_sec_wall": "0.0",
            "observations_per_sec_kernel": "",
            "successful_variants": "0",
            "failed_variants": "1221",
            "validation_status": "FAILED",
            "benchmark_status": "FAILED",
            "benchmark_accepted": "false",
            "metrics_file": "",
            "log_file": "",
        },
        # Unvalidated execution row
        {
            "timestamp_utc": "2026-11-20T12:04:00Z",
            "run_id": "TEST_FIXTURE_run1",
            "repetition_index": "4",
            "is_warmup": "false",
            "dataset_tier": "10mb",
            "dataset_id": "test_10mb",
            "model": "linear",
            "sample_count": "2048",
            "covariate_count": "3",
            "original_variants": "1221",
            "analyzed_variants": "1221",
            "genotype_bytes": "10002432",
            "analyzed_genotype_bytes": "10002432",
            "chunk_size": "512",
            "gpu_name": "NVIDIA RTX 2000 Ada",
            "cuda_runtime_version": "13.3",
            "total_wall_ms": "110.0",
            "initialization_wall_ms": "10.0",
            "gpu_precomputation_ms": "2.1",
            "gpu_regression_ms": "40.0",
            "h2d_ms": "9.2",
            "d2h_ms": "1.6",
            "observed_peak_vram_bytes": "150000000",
            "vram_measurement_scope": "process_specific",
            "gpu_utilization_mean_pct": "82.0",
            "variants_per_sec_wall": "11100.0",
            "variants_per_sec_kernel": "30525.0",
            "observations_per_sec_wall": "22732800.0",
            "observations_per_sec_kernel": "62515200.0",
            "successful_variants": "1221",
            "failed_variants": "0",
            "validation_status": "UNVALIDATED",
            "benchmark_status": "COMPLETED",
            "benchmark_accepted": "true",
            "metrics_file": "",
            "log_file": "",
        },
    ]

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    return csv_path


def test_load_benchmark_csv_schema(sample_benchmark_csv):
    """Verifies that all rows in a valid benchmark CSV are loaded and parsed."""
    records, exclusions = load_benchmark_csv(sample_benchmark_csv)
    assert len(records) == 5
    assert len(exclusions) == 0

    warmup_rec = records[0]
    assert warmup_rec.is_warmup is True
    assert warmup_rec.total_wall_ms == 125.0

    valid_rec = records[1]
    assert valid_rec.is_warmup is False
    assert valid_rec.validation_status == "VALIDATED"
    assert valid_rec.benchmark_accepted is True


def test_partitioning_validated_vs_unvalidated(sample_benchmark_csv):
    """Verifies that load_performance_data cleanly segregates validated, unvalidated, warmup, and failed records."""
    bundle = load_performance_data(benchmark_path=sample_benchmark_csv, validated_only=True)

    assert len(bundle.all_benchmark_records) == 5
    assert len(bundle.warmup_benchmark_records) == 1
    assert len(bundle.failed_benchmark_records) == 1
    assert len(bundle.unvalidated_benchmark_records) == 1
    assert len(bundle.validated_benchmark_records) == 2  # reps 1 and 2

    assert bundle.has_gpu_data is True
    assert bundle.exclusion_counts["WARMUP_ROW"] == 1
    assert bundle.exclusion_counts["FAILED_EXECUTION_OR_CONCORDANCE"] == 1
    assert bundle.exclusion_counts["UNVALIDATED_CONCORDANCE_EXCLUDED"] == 1


def test_allow_unvalidated_benchmark_records(sample_benchmark_csv):
    """Verifies that validated_only=False includes unvalidated completed runs."""
    bundle = load_performance_data(benchmark_path=sample_benchmark_csv, validated_only=False)

    # When validated_only=False, unvalidated completed rows join validated records
    assert len(bundle.validated_benchmark_records) == 3
    assert len(bundle.failed_benchmark_records) == 1
    assert len(bundle.warmup_benchmark_records) == 1


def test_negative_duration_rejection():
    """Verifies that records with negative durations are strictly rejected."""
    bad_row = {
        "model": "linear",
        "total_wall_ms": "-10.0",
        "genotype_bytes": "10000000",
        "analyzed_variants": "1000",
        "sample_count": "2048",
    }
    rec, reason = parse_benchmark_record_from_dict(bad_row)
    assert rec is None
    assert reason == "INVALID_NEGATIVE_OR_NONFINITE_WALL_DURATION"

    bad_kernel_row = {
        "model": "linear",
        "total_wall_ms": "100.0",
        "gpu_regression_ms": "-5.0",
        "genotype_bytes": "10000000",
        "analyzed_variants": "1000",
        "sample_count": "2048",
    }
    rec, reason = parse_benchmark_record_from_dict(bad_kernel_row)
    assert rec is None
    assert reason == "INVALID_NEGATIVE_KERNEL_DURATION"


def test_missing_column_and_invalid_type_rejection():
    """Verifies rejection of non-numeric dimensions or missing essential columns."""
    missing_wall = {
        "model": "linear",
        "genotype_bytes": "10000000",
        "analyzed_variants": "1000",
    }
    rec, reason = parse_benchmark_record_from_dict(missing_wall)
    assert rec is None
    assert reason == "MISSING_WALL_DURATION"

    non_numeric_bytes = {
        "model": "linear",
        "total_wall_ms": "100.0",
        "genotype_bytes": "NOT_A_NUMBER",
        "analyzed_variants": "1000",
    }
    rec, reason = parse_benchmark_record_from_dict(non_numeric_bytes)
    assert rec is None
    assert reason == "NON_NUMERIC_DIMENSIONS"


def test_invalid_model_rejection():
    """Verifies rejection of unknown models."""
    bad_model = {
        "model": "unsupported_regressor",
        "total_wall_ms": "100.0",
        "genotype_bytes": "10000000",
        "analyzed_variants": "1000",
        "sample_count": "2048",
    }
    rec, reason = parse_benchmark_record_from_dict(bad_model)
    assert rec is None
    assert "INVALID_MODEL" in reason


def test_duplicate_repetition_deduplication(tmp_path):
    """Verifies that duplicate repetitions within the same run/model/tier are deduplicated."""
    csv_path = tmp_path / "dup_bench.csv"
    headers = BENCHMARK_CSV_COLUMNS
    dup_row = {
        "timestamp_utc": "2026-11-20T12:00:00Z",
        "run_id": "TEST_DUP",
        "repetition_index": "1",
        "is_warmup": "false",
        "dataset_tier": "10mb",
        "model": "linear",
        "sample_count": "2048",
        "analyzed_variants": "1221",
        "genotype_bytes": "10002432",
        "total_wall_ms": "100.0",
        "validation_status": "VALIDATED",
        "benchmark_status": "COMPLETED",
        "benchmark_accepted": "true",
    }
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerow(dup_row)
        writer.writerow(dup_row)  # Exact duplicate

    bundle = load_performance_data(benchmark_path=csv_path)
    assert len(bundle.all_benchmark_records) == 1
    assert bundle.exclusion_counts.get("DUPLICATE_REPETITION") == 1


def test_native_metrics_json_loading(tmp_path):
    """Verifies parsing of native CUDA metrics JSON files."""
    json_path = tmp_path / "test_metrics.json"
    data = {
        "schema_version": "1.0",
        "model": "linear",
        "sample_count": 2048,
        "variant_count": 1221,
        "chunk_size": 512,
        "gpu_name": "NVIDIA RTX 2000 Ada",
        "cuda_runtime_version": "13.3",
        "initialization_wall_ms": 12.5,
        "precomputation_gpu_ms": 2.3,
        "regression_kernel_gpu_ms": 42.1,
        "h2d_gpu_ms": 9.8,
        "d2h_gpu_ms": 1.7,
        "total_gpu_time_ms": 55.9,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f)

    parsed = load_native_metrics(json_path)
    assert parsed["model"] == "linear"
    assert parsed["regression_kernel_gpu_ms"] == 42.1
    assert parsed["total_gpu_time_ms"] == 55.9


def test_crypto_csv_loading(tmp_path):
    """Verifies parsing and validation of encryption benchmark CSV."""
    crypto_csv = tmp_path / "test_encryption_benchmark.csv"
    headers = [
        "timestamp_utc", "run_id", "repetition_index", "is_warmup", "source_type",
        "plaintext_bytes", "ciphertext_bytes", "overhead_bytes", "overhead_pct",
        "chunk_size", "encryption_wall_ms", "decryption_wall_ms", "encryption_mb_s",
        "decryption_mb_s", "sha256_verified", "status"
    ]
    rows = [
        {
            "timestamp_utc": "2026-11-20T13:00:00Z",
            "run_id": "TEST_CRYPTO",
            "repetition_index": "1",
            "is_warmup": "true",
            "source_type": "file",
            "plaintext_bytes": "10002432",
            "ciphertext_bytes": "10002631",
            "overhead_bytes": "199",
            "overhead_pct": "0.001990",
            "chunk_size": "4194304",
            "encryption_wall_ms": "11.0",
            "decryption_wall_ms": "9.5",
            "encryption_mb_s": "900.0",
            "decryption_mb_s": "1050.0",
            "sha256_verified": "true",
            "status": "COMPLETED",
        },
        {
            "timestamp_utc": "2026-11-20T13:01:00Z",
            "run_id": "TEST_CRYPTO",
            "repetition_index": "1",
            "is_warmup": "false",
            "source_type": "file",
            "plaintext_bytes": "10002432",
            "ciphertext_bytes": "10002631",
            "overhead_bytes": "199",
            "overhead_pct": "0.001990",
            "chunk_size": "4194304",
            "encryption_wall_ms": "10.0",
            "decryption_wall_ms": "9.0",
            "encryption_mb_s": "990.0",
            "decryption_mb_s": "1100.0",
            "sha256_verified": "true",
            "status": "COMPLETED",
        },
    ]
    with open(crypto_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    records, exclusions = load_crypto_csv(crypto_csv)
    assert len(records) == 2
    assert records[0].is_warmup is True
    assert records[1].is_warmup is False
    assert records[1].sha256_verified is True
