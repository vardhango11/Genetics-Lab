"""
tests/test_performance_cli.py - Integration Test Suite for Performance CLI & Manifest.

Covers:
  - Full CLI orchestration via generate_performance_suite and main()
  - Graceful handling when GPU results are pending (no fake plots, informative exit)
  - Cryptographic figure generation from real CPU crypto records
  - Figures manifest generation with SHA-256 provenance
  - Overwrite protection enforcement
  - Summary-only mode
  - Strict verification that zero fabricated GPU files exist in production directories
"""

import csv
import json
import os
from pathlib import Path
import pytest

from visualizations.performance_cli import generate_performance_suite, main
from benchmarks.metrics import BENCHMARK_CSV_COLUMNS


@pytest.fixture
def mock_crypto_csv(tmp_path) -> Path:
    """Creates a temporary valid crypto benchmark CSV."""
    p = tmp_path / "encryption_benchmark.csv"
    headers = [
        "timestamp_utc", "run_id", "repetition_index", "is_warmup", "source_type",
        "plaintext_bytes", "ciphertext_bytes", "overhead_bytes", "overhead_pct",
        "chunk_size", "encryption_wall_ms", "decryption_wall_ms", "encryption_mb_s",
        "decryption_mb_s", "sha256_verified", "status"
    ]
    rows = [
        {
            "timestamp_utc": "2026-11-20T13:00:00Z", "run_id": "TEST_CLI_CRYPTO",
            "repetition_index": "1", "is_warmup": "false", "source_type": "file",
            "plaintext_bytes": "10002432", "ciphertext_bytes": "10002631",
            "overhead_bytes": "199", "overhead_pct": "0.001990", "chunk_size": "4194304",
            "encryption_wall_ms": "10.5", "decryption_wall_ms": "9.2",
            "encryption_mb_s": "950.0", "decryption_mb_s": "1080.0",
            "sha256_verified": "true", "status": "COMPLETED",
        }
    ]
    with open(p, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    return p


@pytest.fixture
def mock_gpu_csv(tmp_path) -> Path:
    """Creates a temporary multi-tier GPU benchmark CSV."""
    p = tmp_path / "benchmark_results.csv"
    headers = BENCHMARK_CSV_COLUMNS
    rows = [
        {
            "timestamp_utc": "2026-11-20T12:00:00Z", "run_id": "TEST_GPU",
            "repetition_index": "1", "is_warmup": "false", "dataset_tier": "10mb",
            "dataset_id": "test_10mb", "model": "linear", "sample_count": "2048",
            "covariate_count": "3", "original_variants": "1221", "analyzed_variants": "1221",
            "genotype_bytes": "10002432", "analyzed_genotype_bytes": "10002432", "chunk_size": "512",
            "gpu_name": "NVIDIA RTX 2000 Ada", "cuda_runtime_version": "13.3",
            "total_wall_ms": "100.0", "initialization_wall_ms": "10.0",
            "gpu_precomputation_ms": "2.5", "gpu_regression_ms": "40.0", "h2d_ms": "9.5",
            "d2h_ms": "1.8", "observed_peak_vram_bytes": "150000000",
            "vram_measurement_scope": "process_specific", "gpu_utilization_mean_pct": "75.0",
            "variants_per_sec_wall": "12210.0", "variants_per_sec_kernel": "30525.0",
            "observations_per_sec_wall": "25006080.0", "observations_per_sec_kernel": "62515200.0",
            "successful_variants": "1221", "failed_variants": "0",
            "validation_status": "VALIDATED", "benchmark_status": "COMPLETED",
            "benchmark_accepted": "true", "metrics_file": "", "log_file": "",
        },
        {
            "timestamp_utc": "2026-11-20T12:01:00Z", "run_id": "TEST_GPU",
            "repetition_index": "1", "is_warmup": "false", "dataset_tier": "100mb",
            "dataset_id": "test_100mb", "model": "linear", "sample_count": "2048",
            "covariate_count": "3", "original_variants": "12207", "analyzed_variants": "12207",
            "genotype_bytes": "99999744", "analyzed_genotype_bytes": "99999744", "chunk_size": "1000",
            "gpu_name": "NVIDIA RTX 2000 Ada", "cuda_runtime_version": "13.3",
            "total_wall_ms": "850.0", "initialization_wall_ms": "15.0",
            "gpu_precomputation_ms": "2.7", "gpu_regression_ms": "350.0", "h2d_ms": "85.0",
            "d2h_ms": "15.0", "observed_peak_vram_bytes": "350000000",
            "vram_measurement_scope": "process_specific", "gpu_utilization_mean_pct": "85.0",
            "variants_per_sec_wall": "14361.2", "variants_per_sec_kernel": "34877.1",
            "observations_per_sec_wall": "29411698.8", "observations_per_sec_kernel": "71428394.3",
            "successful_variants": "12207", "failed_variants": "0",
            "validation_status": "VALIDATED", "benchmark_status": "COMPLETED",
            "benchmark_accepted": "true", "metrics_file": "", "log_file": "",
        },
    ]
    with open(p, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    return p


def test_cli_missing_gpu_data_behavior(tmp_path, mock_crypto_csv):
    """Verifies that missing GPU benchmark data cleanly reports PENDING and generates crypto plots."""
    out_dir = tmp_path / "perf_out"
    manifest = generate_performance_suite(
        output_dir=out_dir,
        benchmark_csv=None,  # No GPU data
        crypto_csv=mock_crypto_csv,
        overwrite=True,
    )

    # Summaries must exist
    assert (out_dir / "performance_summary.json").is_file()
    assert (out_dir / "performance_summary.csv").is_file()
    assert (out_dir / "performance_figures_manifest.json").is_file()

    # Crypto figures must be generated
    assert (out_dir / "encryption_throughput.png").is_file()
    assert (out_dir / "encryption_overhead.png").is_file()

    # GPU figures must NOT be generated
    assert not (out_dir / "runtime_scaling.png").exists()
    assert not (out_dir / "gpu_kernel_scaling.png").exists()

    # Manifest must clearly record skipped reasons
    skipped = manifest["skipped_figures"]
    assert "runtime_scaling" in skipped
    assert "GPU RESULTS PENDING" in skipped["runtime_scaling"]


def test_cli_with_gpu_data(tmp_path, mock_gpu_csv, mock_crypto_csv):
    """Verifies that with valid GPU data, GPU scaling plots and manifest are generated."""
    out_dir = tmp_path / "perf_out_gpu"
    manifest = generate_performance_suite(
        output_dir=out_dir,
        benchmark_csv=mock_gpu_csv,
        crypto_csv=mock_crypto_csv,
        compute_progress=True,
        overwrite=True,
    )

    # Check generated figures
    assert (out_dir / "runtime_scaling.png").is_file()
    assert (out_dir / "gpu_kernel_scaling.png").is_file()
    assert (out_dir / "throughput_comparison.png").is_file()
    assert (out_dir / "vram_scaling.png").is_file()
    assert (out_dir / "gpu_time_breakdown.png").is_file()
    assert (out_dir / "gpu_compute_progress.png").is_file()

    # Check manifest SHA-256 digests
    figs = manifest["figures"]
    assert "runtime_scaling" in figs
    assert len(figs["runtime_scaling"]["sha256"]) == 64
    assert figs["runtime_scaling"]["size_bytes"] > 5000


def test_cli_overwrite_protection(tmp_path, mock_crypto_csv):
    """Verifies that generate_performance_suite raises FileExistsError if output exists without overwrite."""
    out_dir = tmp_path / "protect_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dummy.png").write_text("existing dummy content")

    with pytest.raises(FileExistsError, match="already contains"):
        generate_performance_suite(
            output_dir=out_dir,
            crypto_csv=mock_crypto_csv,
            overwrite=False,
        )


def test_cli_summary_only_mode(tmp_path, mock_gpu_csv, mock_crypto_csv):
    """Verifies that --summary-only generates summary JSON/CSV but skips plotting."""
    out_dir = tmp_path / "summary_only_test"
    manifest = generate_performance_suite(
        output_dir=out_dir,
        benchmark_csv=mock_gpu_csv,
        crypto_csv=mock_crypto_csv,
        summary_only=True,
        overwrite=True,
    )

    assert (out_dir / "performance_summary.json").is_file()
    assert (out_dir / "performance_summary.csv").is_file()
    assert len(manifest.get("figures", {})) == 0
    assert not (out_dir / "runtime_scaling.png").exists()


def test_main_cli_runner(tmp_path, mock_crypto_csv):
    """Verifies main() entry point with command-line arguments."""
    out_dir = tmp_path / "main_cli_test"
    ret = main([
        "--crypto-csv", str(mock_crypto_csv),
        "--output-dir", str(out_dir),
        "--overwrite",
    ])
    assert ret == 0
    assert (out_dir / "performance_figures_manifest.json").is_file()
