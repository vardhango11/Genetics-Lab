"""
tests/test_benchmark_metrics.py - Unit Tests for Performance Metrics & Accounting.

Tests:
  - Dataset tier identification (10 MB to 1 GB)
  - Genotype byte calculations and dimension accounting
  - Throughput calculations (variants/sec, observations/sec)
  - Defensive zero-duration and non-finite guards
  - Repetition statistics aggregation (mean, median, std, min, max, p95)
  - BenchmarkRecord schema validation and CSV serialization
  - VRAM measurement scope labeling (process_specific vs device_wide vs none)
  - Missing telemetry handling
"""

import math
import tempfile
from pathlib import Path

import pytest

from benchmarks.metrics import (
    BENCHMARK_CSV_COLUMNS,
    DATASET_TIERS,
    BenchmarkRecord,
    compute_genotype_bytes,
    compute_observations_per_second,
    compute_repetition_statistics,
    compute_variants_per_second,
    identify_dataset_tier,
    read_benchmark_records,
    write_benchmark_records,
)


def test_01_dataset_tier_identification():
    """Verify tier identification across approved workload sizes (10 MB to 1 GB)."""
    assert identify_dataset_tier(10_002_432) == "10mb"
    assert identify_dataset_tier(10_000_000) == "10mb"
    assert identify_dataset_tier(99_999_744) == "100mb"
    assert identify_dataset_tier(100_000_000) == "100mb"
    assert identify_dataset_tier(250_000_000) == "250mb"
    assert identify_dataset_tier(1_000_000_000) == "1gb"
    assert identify_dataset_tier(999_997_440) == "1gb"

    # Out of tolerance -> custom
    assert identify_dataset_tier(50_000_000) == "custom"
    assert identify_dataset_tier(0) == "custom"
    assert identify_dataset_tier(-100) == "custom"


def test_02_genotype_bytes_calculation():
    """Verify exact float32 dosage bytes: M * N * 4."""
    assert compute_genotype_bytes(1221, 2048) == 10002432
    assert compute_genotype_bytes(1000, 2000) == 8000000
    assert compute_genotype_bytes(0, 2048) == 0

    with pytest.raises(ValueError):
        compute_genotype_bytes(-5, 2048)
    with pytest.raises(ValueError):
        compute_genotype_bytes(100, -2)


def test_03_throughput_calculations():
    """Verify variant and observation throughput formulas with valid inputs."""
    # 1,221 variants in 0.5 seconds -> 2,442 variants/sec
    v_rate = compute_variants_per_second(1221, 0.5)
    assert math.isclose(v_rate, 2442.0)

    # 1,221 variants * 2,048 samples = 2,500,608 observations in 0.5s -> 5,001,216 obs/sec
    obs_rate = compute_observations_per_second(1221, 2048, 0.5)
    assert math.isclose(obs_rate, 5001216.0)


def test_04_zero_duration_safeguards():
    """Verify division-by-zero, negative, and NaN guards in throughput calculations."""
    assert compute_variants_per_second(1000, 0.0) == 0.0
    assert compute_variants_per_second(1000, -1.5) == 0.0
    assert compute_variants_per_second(1000, float("nan")) == 0.0
    assert compute_variants_per_second(1000, float("inf")) == 0.0
    assert compute_variants_per_second(0, 5.0) == 0.0

    assert compute_observations_per_second(1000, 2000, 0.0) == 0.0
    assert compute_observations_per_second(1000, 2000, -0.5) == 0.0
    assert compute_observations_per_second(1000, 2000, float("nan")) == 0.0
    assert compute_observations_per_second(0, 2000, 1.0) == 0.0
    assert compute_observations_per_second(1000, 0, 1.0) == 0.0


def test_05_repetition_statistics_aggregation():
    """Verify statistical summary metrics across measured repetitions."""
    # Empty list
    res_empty = compute_repetition_statistics([])
    assert res_empty["count"] == 0
    assert res_empty["mean"] is None

    # Single value
    res_one = compute_repetition_statistics([10.0])
    assert res_one["count"] == 1
    assert res_one["mean"] == 10.0
    assert res_one["median"] == 10.0
    assert res_one["std"] == 0.0
    assert res_one["min"] == 10.0
    assert res_one["max"] == 10.0
    assert res_one["p95"] is None  # n < 5

    # 5 values: [10, 20, 30, 40, 50]
    res_five = compute_repetition_statistics([50.0, 10.0, 30.0, 20.0, 40.0])
    assert res_five["count"] == 5
    assert math.isclose(res_five["mean"], 30.0)
    assert math.isclose(res_five["median"], 30.0)
    assert math.isclose(res_five["min"], 10.0)
    assert math.isclose(res_five["max"], 50.0)
    assert res_five["p95"] == 50.0

    # Ignores NaN / None values
    res_filter = compute_repetition_statistics([10.0, float("nan"), 20.0, None, 30.0])  # type: ignore
    assert res_filter["count"] == 3
    assert math.isclose(res_filter["mean"], 20.0)


def test_06_benchmark_record_schema():
    """Verify BenchmarkRecord contains all mandatory schema fields."""
    rec = BenchmarkRecord(
        run_id="test_run",
        repetition_index=1,
        is_warmup=False,
        dataset_tier="10mb",
        dataset_id="test_ds",
        model="linear",
        sample_count=2048,
        covariate_count=3,
        original_variants=1221,
        analyzed_variants=1221,
        genotype_bytes=10002432,
        analyzed_genotype_bytes=10002432,
        chunk_size=512,
        gpu_name="NVIDIA RTX 2000 Ada Generation",
        cuda_runtime_version="8.9",
        total_wall_ms=12.5,
        gpu_regression_ms=4.2,
        observed_peak_vram_bytes=2147483648,
        vram_measurement_scope="process_specific",
        variants_per_sec_wall=97680.0,
        variants_per_sec_kernel=290714.0,
        validation_status="VALIDATED",
        benchmark_status="COMPLETED",
        benchmark_accepted=True,
    )

    row = rec.to_csv_row()
    for col in BENCHMARK_CSV_COLUMNS:
        assert col in row, f"Missing CSV column: {col}"

    assert row["is_warmup"] == "false"
    assert row["benchmark_accepted"] == "true"
    assert row["vram_measurement_scope"] == "process_specific"
    assert float(row["total_wall_ms"]) == 12.5


def test_07_csv_read_write_roundtrip(tmp_path):
    """Verify write_benchmark_records and read_benchmark_records roundtrip."""
    csv_file = tmp_path / "results" / "benchmark_results.csv"

    r1 = BenchmarkRecord(
        run_id="run_1",
        repetition_index=1,
        is_warmup=True,
        model="linear",
        total_wall_ms=15.0,
        benchmark_status="WARMUP",
    )
    r2 = BenchmarkRecord(
        run_id="run_1",
        repetition_index=1,
        is_warmup=False,
        model="linear",
        total_wall_ms=12.0,
        benchmark_status="COMPLETED",
        benchmark_accepted=True,
    )

    write_benchmark_records([r1, r2], csv_file, append=True)
    assert csv_file.is_file()

    rows = read_benchmark_records(csv_file)
    assert len(rows) == 2
    assert rows[0]["run_id"] == "run_1"
    assert rows[0]["is_warmup"] == "true"
    assert rows[1]["is_warmup"] == "false"
    assert rows[1]["benchmark_accepted"] == "true"

    # Append a third record
    r3 = BenchmarkRecord(
        run_id="run_1",
        repetition_index=2,
        is_warmup=False,
        model="logistic",
        total_wall_ms=45.0,
        benchmark_status="COMPLETED",
    )
    write_benchmark_records([r3], csv_file, append=True)

    rows_updated = read_benchmark_records(csv_file)
    assert len(rows_updated) == 3
    assert rows_updated[2]["model"] == "logistic"


def test_08_vram_measurement_scope_labeling():
    """Verify distinct labeling of process_specific vs device_wide vs none."""
    r_proc = BenchmarkRecord(vram_measurement_scope="process_specific")
    r_dev = BenchmarkRecord(vram_measurement_scope="device_wide")
    r_none = BenchmarkRecord(vram_measurement_scope="none")

    assert r_proc.to_csv_row()["vram_measurement_scope"] == "process_specific"
    assert r_dev.to_csv_row()["vram_measurement_scope"] == "device_wide"
    assert r_none.to_csv_row()["vram_measurement_scope"] == "none"


def test_09_missing_telemetry_handling():
    """Verify missing/unmeasured metrics serialize as empty strings rather than fake values."""
    rec = BenchmarkRecord(
        total_wall_ms=10.0,
        gpu_regression_ms=None,
        observed_peak_vram_bytes=None,
        gpu_utilization_mean_pct=None,
    )
    row = rec.to_csv_row()
    assert row["gpu_regression_ms"] == ""
    assert row["observed_peak_vram_bytes"] == ""
    assert row["gpu_utilization_mean_pct"] == ""
    assert row["total_wall_ms"] == "10.000000"


def test_10_analyzed_vs_original_variant_accounting():
    """Verify distinction between original, retained, and analyzed variant counts."""
    # When max_variants is applied, analyzed < original
    rec_subset = BenchmarkRecord(
        original_variants=10000,
        analyzed_variants=500,
        sample_count=2048,
        genotype_bytes=compute_genotype_bytes(10000, 2048),
        analyzed_genotype_bytes=compute_genotype_bytes(500, 2048),
    )
    assert rec_subset.genotype_bytes == 81920000
    assert rec_subset.analyzed_genotype_bytes == 4096000
    assert rec_subset.analyzed_variants < rec_subset.original_variants
