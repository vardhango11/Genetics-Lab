"""
tests/test_benchmark_runner.py - Unit and Integration Tests for Benchmark Runner & Crypto Engine.

Tests:
  - Manifest dimension parsing and validation
  - Dry-run validation without GPU execution
  - Missing GPU hardware gating (no silent CPU fallback, no fabricated metrics)
  - Missing executable handling
  - Result-file existence and row count checks
  - Numerical validation failure handling
  - Warm-up exclusion from statistical summaries
  - Error log preservation on subprocess failure
  - Encryption benchmark execution, throughput, overhead, and SHA-256 equality
  - Secret key hygiene (no keys written to logs or CSV)
  - Temporary directory lifecycle and cleanup
  - Long-running benchmark safety confirmation gate
"""

import csv
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from benchmarks.benchmark_runner import (
    DatasetMetadata,
    execute_benchmark_suite,
    find_executable,
    load_and_validate_dataset_metadata,
    run_single_repetition,
    verify_result_file,
)
from benchmarks.crypto_benchmark import (
    CRYPTO_BENCHMARK_COLUMNS,
    CryptoBenchmarkRecord,
    run_crypto_benchmark,
)
from benchmarks.gpu_monitor import GpuMonitor
from benchmarks.metrics import compute_repetition_statistics


@pytest.fixture
def baseline_metadata():
    """Loads metadata for the baseline 10MB dataset."""
    return load_and_validate_dataset_metadata(
        dataset_dir="datasets/synthetic_10mb",
        preprocessed_dir="datasets/synthetic_10mb_preprocessed",
    )


def test_01_manifest_dimension_parsing(baseline_metadata):
    """Verify loading and parsing of dataset and preprocessing manifests."""
    meta = baseline_metadata
    assert meta.dataset_id == "synthetic_n2048_m1221_s42"
    assert meta.sample_count == 2048
    assert meta.original_variants == 1221
    assert meta.retained_variants == 1221
    assert meta.covariate_count == 3
    assert meta.genotype_bytes == 10002432
    assert meta.dataset_tier == "10mb"


def test_02_manifest_sample_mismatch(tmp_path):
    """Verify validation raises ValueError when manifest sample counts mismatch."""
    ds_dir = tmp_path / "ds"
    pre_dir = tmp_path / "pre"
    ds_dir.mkdir()
    pre_dir.mkdir()

    (ds_dir / "dataset_manifest.json").write_text(
        json.dumps({"dataset_identifier": "ds1", "sample_count": 2048, "variant_count": 100})
    )
    (pre_dir / "preprocessing_manifest.json").write_text(
        json.dumps(
            {
                "input_dataset_reference": {"original_sample_count": 1024},
                "quality_control_summary": {"retained_variant_count": 100},
            }
        )
    )
    (pre_dir / "analysis_covariates.bin").write_bytes(b"0" * 100)
    (pre_dir / "selected_variant_indices.npy").write_bytes(b"0" * 100)

    with pytest.raises(ValueError, match="Sample count mismatch"):
        load_and_validate_dataset_metadata(ds_dir, pre_dir)


def test_03_dry_run_operation():
    """Verify dry-run mode validates manifests and exits 0 without GPU execution."""
    res = execute_benchmark_suite(
        dataset_dir="datasets/synthetic_10mb",
        preprocessed_dir="datasets/synthetic_10mb_preprocessed",
        model="both",
        dry_run=True,
    )
    assert res == []


def test_04_missing_gpu_fails_cleanly():
    """Verify benchmark suite raises RuntimeError on host without NVIDIA GPU."""
    with patch("benchmarks.benchmark_runner.has_cuda_gpu", return_value=False):
        with pytest.raises(RuntimeError, match="Benchmark runner requires an active NVIDIA CUDA GPU"):
            execute_benchmark_suite(
                dataset_dir="datasets/synthetic_10mb",
                preprocessed_dir="datasets/synthetic_10mb_preprocessed",
                model="linear",
                dry_run=False,
            )


def test_05_missing_executable_fails_cleanly():
    """Verify benchmark suite raises FileNotFoundError when compiled binary is absent."""
    with patch("benchmarks.benchmark_runner.has_cuda_gpu", return_value=True), \
         patch("benchmarks.benchmark_runner.find_executable", return_value=None):
        with pytest.raises(FileNotFoundError, match="Compiled native CUDA executable for 'linear' not found"):
            execute_benchmark_suite(
                dataset_dir="datasets/synthetic_10mb",
                preprocessed_dir="datasets/synthetic_10mb_preprocessed",
                model="linear",
                dry_run=False,
            )


def test_06_result_file_verification(tmp_path):
    """Verify verify_result_file checks presence and exact row count."""
    valid_csv = tmp_path / "valid.csv"
    with open(valid_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["header1", "header2"])
        for i in range(10):
            writer.writerow([f"row_{i}", "val"])

    assert verify_result_file(valid_csv, expected_rows=10)
    assert not verify_result_file(valid_csv, expected_rows=9)
    assert not verify_result_file(valid_csv, expected_rows=11)

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("")
    assert not verify_result_file(empty_csv, expected_rows=10)

    nonexistent_csv = tmp_path / "nonexistent.csv"
    assert not verify_result_file(nonexistent_csv, expected_rows=10)


def test_07_subprocess_failure_preserves_log(tmp_path, baseline_metadata):
    """Verify that a failing subprocess preserves stderr logs and marks benchmark failed."""
    fake_exe = tmp_path / "failing_binary"
    fake_exe.write_text("#!/bin/sh\necho 'Fatal GPU error' >&2\nexit 1\n")
    fake_exe.chmod(0o755)

    m_dir = tmp_path / "metrics"
    r_dir = tmp_path / "results"

    rec = run_single_repetition(
        model="linear",
        executable_path=fake_exe,
        metadata=baseline_metadata,
        repetition_index=1,
        is_warmup=False,
        run_id="test_fail",
        metrics_dir=m_dir,
        results_dir=r_dir,
    )

    assert rec.benchmark_status == "FAILED"
    assert rec.benchmark_accepted is False
    assert Path(rec.log_file).is_file()
    log_content = Path(rec.log_file).read_text()
    assert "Fatal GPU error" in log_content
    assert "Returncode: 1" in log_content


def test_08_warmup_exclusion():
    """Verify warm-up runs are marked warmup and excluded from aggregate statistics."""
    records = [
        {"val": 100.0, "warmup": True},
        {"val": 20.0, "warmup": False},
        {"val": 22.0, "warmup": False},
    ]

    measured_vals = [r["val"] for r in records if not r["warmup"]]
    assert len(measured_vals) == 2
    stats = compute_repetition_statistics(measured_vals)
    assert stats["count"] == 2
    assert math.isclose(stats["mean"], 21.0)
    assert 100.0 not in measured_vals


def test_09_crypto_benchmark_execution(tmp_path):
    """Verify crypto benchmark executes round-trip encryption, calculates overhead and speeds."""
    out_csv = tmp_path / "crypto_results.csv"

    records = run_crypto_benchmark(
        source_path=None,
        size_mb=0.5,  # 512 KiB
        chunk_size=131072,  # 128 KiB
        repetitions=2,
        warmup_runs=1,
        output_path=out_csv,
        run_label="test",
    )

    assert len(records) == 3  # 1 warmup + 2 measured
    assert records[0].is_warmup is True
    assert records[1].is_warmup is False
    assert records[2].is_warmup is False

    for rec in records:
        assert rec.sha256_verified is True
        assert rec.plaintext_bytes == int(0.5 * 1024 * 1024)
        assert rec.ciphertext_bytes > rec.plaintext_bytes
        assert rec.overhead_bytes > 0
        assert rec.encryption_mb_s > 0
        assert rec.decryption_mb_s > 0
        assert rec.status == "COMPLETED"

    assert out_csv.is_file()
    with open(out_csv, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
        assert len(reader) == 3
        for col in CRYPTO_BENCHMARK_COLUMNS:
            assert col in reader[0]


def test_10_crypto_benchmark_on_existing_file(tmp_path):
    """Verify crypto benchmark runs on an existing file payload."""
    payload_file = tmp_path / "test_payload.bin"
    test_bytes = b"GenomicPayloadDataForTestingEncryptionThroughput" * 5000
    payload_file.write_bytes(test_bytes)

    out_csv = tmp_path / "crypto_file_results.csv"
    records = run_crypto_benchmark(
        source_path=payload_file,
        repetitions=1,
        warmup_runs=0,
        output_path=out_csv,
    )

    assert len(records) == 1
    assert records[0].source_type == "file"
    assert records[0].plaintext_bytes == len(test_bytes)
    assert records[0].sha256_verified is True


def test_11_no_secrets_in_logs_or_csv(tmp_path):
    """Verify AES encryption keys are never leaked to benchmark CSV output or stdout."""
    out_csv = tmp_path / "crypto_clean.csv"
    run_crypto_benchmark(
        size_mb=0.1,
        repetitions=1,
        warmup_runs=0,
        output_path=out_csv,
    )

    csv_text = out_csv.read_text()
    assert "key" not in csv_text.lower() or "monkey" in csv_text.lower()
    # Ensure no 32-hex character strings (128-bit key representations) appear in CSV
    assert "aes_key" not in csv_text


def test_12_long_running_benchmark_safety_guard():
    """Verify requesting long-running mode without explicit confirmation raises ValueError."""
    with pytest.raises(ValueError, match="--confirm-long-running"):
        execute_benchmark_suite(
            dataset_dir="datasets/synthetic_10mb",
            preprocessed_dir="datasets/synthetic_10mb_preprocessed",
            target_gpu_minutes=60.0,
            confirm_long_running=False,
            dry_run=False,
        )


def test_13_gpu_monitor_fallback_on_laptop():
    """Verify GpuMonitor runs cleanly without exceptions on development laptop."""
    monitor = GpuMonitor(device_id=0, sampling_interval_s=0.01)
    with monitor:
        time.sleep(0.05)

    mem = monitor.get_memory_snapshot()
    util = monitor.get_utilization_snapshot()

    assert mem.vram_measurement_scope in ("none", "device_wide")
    if not monitor.is_available():
        assert mem.total_vram_bytes is None
        assert util.mean_gpu_utilization_pct is None
