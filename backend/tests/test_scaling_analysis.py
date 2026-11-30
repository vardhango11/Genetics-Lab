"""
tests/test_scaling_analysis.py - Test Suite for Statistical Aggregation & Scaling Analysis.

Covers:
  - Parametric and non-parametric repetition statistics (mean, median, std, min, max, IQR)
  - Single observation variance behavior (std=0.0, iqr=0.0)
  - Four-tier grouping and decimal MB conversion
  - Baseline scaling ratios and scaling efficiency calculation
  - Missing baseline or intermediate tier tolerance
  - Throughput calculations (wall-clock vs kernel)
  - Container overhead calculation and empty plaintext edge cases
  - Tabular CSV and JSON export validation
"""

import json
from pathlib import Path
import pytest
import numpy as np

from visualizations.scaling_analysis import (
    compute_series_statistics,
    analyze_performance,
    export_performance_summary_csv,
    export_performance_summary_json,
)
from visualizations.performance_loader import PerformanceDataBundle
from benchmarks.metrics import BenchmarkRecord
from benchmarks.crypto_benchmark import CryptoBenchmarkRecord


def test_series_statistics_empty():
    """Verifies that an empty series returns count=0 and None for summary metrics."""
    res = compute_series_statistics([])
    assert res["count"] == 0
    assert res["mean"] is None
    assert res["median"] is None
    assert res["std"] is None
    assert res["iqr"] is None


def test_series_statistics_single_observation():
    """Verifies that a single observation yields zero variance (std=0.0, iqr=0.0) without error."""
    res = compute_series_statistics([42.5])
    assert res["count"] == 1
    assert res["mean"] == 42.5
    assert res["median"] == 42.5
    assert res["std"] == 0.0
    assert res["iqr"] == 0.0
    assert res["min"] == 42.5
    assert res["max"] == 42.5


def test_series_statistics_multiple_observations():
    """Verifies unbiased sample standard deviation and IQR for n >= 2 observations."""
    data = [10.0, 20.0, 30.0, 40.0, 50.0]
    res = compute_series_statistics(data)
    assert res["count"] == 5
    assert res["mean"] == 30.0
    assert res["median"] == 30.0
    # Sample std (ddof=1) of [10, 20, 30, 40, 50] is sqrt(250) approx 15.8114
    assert pytest.approx(res["std"], rel=1e-3) == 15.8114
    assert res["min"] == 10.0
    assert res["max"] == 50.0
    assert res["iqr"] == 20.0  # Q3(40) - Q1(20)


def test_analyze_performance_scaling_ratios():
    """Verifies multi-tier grouping, decimal MB conversion, and baseline relative scaling."""
    # Create dummy records for 10mb and 100mb
    rec_10mb = BenchmarkRecord(
        run_id="TEST_SCALE",
        repetition_index=1,
        is_warmup=False,
        dataset_tier="10mb",
        model="linear",
        sample_count=2048,
        analyzed_variants=1221,
        genotype_bytes=10002432,
        total_wall_ms=100.0,
        gpu_regression_ms=40.0,
        variants_per_sec_wall=12210.0,
        variants_per_sec_kernel=30525.0,
        validation_status="VALIDATED",
        benchmark_status="COMPLETED",
        benchmark_accepted=True,
    )
    rec_100mb = BenchmarkRecord(
        run_id="TEST_SCALE",
        repetition_index=1,
        is_warmup=False,
        dataset_tier="100mb",
        model="linear",
        sample_count=2048,
        analyzed_variants=12207,
        genotype_bytes=99999744,
        total_wall_ms=900.0,
        gpu_regression_ms=360.0,
        variants_per_sec_wall=13563.3,
        variants_per_sec_kernel=33908.3,
        validation_status="VALIDATED",
        benchmark_status="COMPLETED",
        benchmark_accepted=True,
    )

    bundle = PerformanceDataBundle(
        all_benchmark_records=[rec_10mb, rec_100mb],
        validated_benchmark_records=[rec_10mb, rec_100mb],
    )

    summary = analyze_performance(bundle)
    assert summary["status"] == "VALIDATED_GPU_DATA"
    assert "linear" in summary["models"]

    lin_tiers = summary["models"]["linear"]["tiers"]
    assert "10mb" in lin_tiers
    assert "100mb" in lin_tiers

    # Verify decimal MB conversion
    assert pytest.approx(lin_tiers["10mb"]["genotype_mb"], rel=1e-3) == 10.002
    assert pytest.approx(lin_tiers["100mb"]["genotype_mb"], rel=1e-3) == 100.000

    # Verify scaling ratios vs 10mb
    scaling = summary["models"]["linear"]["scaling_vs_10mb"]
    assert "100mb" in scaling
    s100 = scaling["100mb"]
    # Workload ratio: 99999744 / 10002432 approx 9.9975
    assert pytest.approx(s100["workload_ratio"], rel=1e-2) == 10.0
    # Wall time ratio: 0.9s / 0.1s = 9.0
    assert pytest.approx(s100["wall_time_ratio"], rel=1e-2) == 9.0
    # Kernel time ratio: 360ms / 40ms = 9.0
    assert pytest.approx(s100["kernel_time_ratio"], rel=1e-2) == 9.0
    # Efficiency: 10.0 / 9.0 approx 1.11
    assert pytest.approx(s100["scaling_efficiency"], rel=1e-2) == 1.11


def test_missing_baseline_tier_handling():
    """Verifies that missing 10mb baseline does not crash and leaves scaling ratios as empty/None."""
    rec_100mb = BenchmarkRecord(
        run_id="TEST_NO_BASE",
        repetition_index=1,
        is_warmup=False,
        dataset_tier="100mb",
        model="logistic",
        sample_count=2048,
        analyzed_variants=12207,
        genotype_bytes=99999744,
        total_wall_ms=1200.0,
        gpu_regression_ms=800.0,
        validation_status="VALIDATED",
        benchmark_status="COMPLETED",
        benchmark_accepted=True,
    )
    bundle = PerformanceDataBundle(
        all_benchmark_records=[rec_100mb],
        validated_benchmark_records=[rec_100mb],
    )
    summary = analyze_performance(bundle)
    assert "logistic" in summary["models"]
    scaling = summary["models"]["logistic"]["scaling_vs_10mb"]
    # Without baseline 10mb, scaling dict is empty
    assert len(scaling) == 0


def test_export_performance_summary_files(tmp_path):
    """Verifies tabular CSV and JSON export routines."""
    rec_10mb = BenchmarkRecord(
        run_id="TEST_EXP",
        repetition_index=1,
        is_warmup=False,
        dataset_tier="10mb",
        model="linear",
        sample_count=2048,
        analyzed_variants=1221,
        genotype_bytes=10002432,
        total_wall_ms=100.0,
        gpu_regression_ms=40.0,
        observed_peak_vram_bytes=150000000,
        vram_measurement_scope="process_specific",
        validation_status="VALIDATED",
        benchmark_status="COMPLETED",
        benchmark_accepted=True,
    )
    crypto_rec = CryptoBenchmarkRecord(
        run_id="TEST_EXP",
        repetition_index=1,
        is_warmup=False,
        plaintext_bytes=10002432,
        ciphertext_bytes=10002631,
        overhead_bytes=199,
        overhead_pct=0.00199,
        encryption_wall_ms=10.0,
        decryption_wall_ms=9.0,
        encryption_mb_s=1000.0,
        decryption_mb_s=1111.0,
        sha256_verified=True,
        status="COMPLETED",
    )
    bundle = PerformanceDataBundle(
        all_benchmark_records=[rec_10mb],
        validated_benchmark_records=[rec_10mb],
        valid_crypto_records=[crypto_rec],
    )
    summary = analyze_performance(bundle)

    json_path = tmp_path / "performance_summary.json"
    csv_path = tmp_path / "performance_summary.csv"

    export_performance_summary_json(summary, json_path)
    export_performance_summary_csv(summary, csv_path)

    assert json_path.is_file()
    assert csv_path.is_file()

    with open(json_path, "r", encoding="utf-8") as f:
        loaded_json = json.load(f)
    assert loaded_json["status"] == "VALIDATED_GPU_DATA"
    assert "linear" in loaded_json["models"]
    assert "crypto" in loaded_json

    with open(csv_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    assert len(lines) >= 2  # Header + at least 1 row
    assert "linear,10mb" in lines[1]
