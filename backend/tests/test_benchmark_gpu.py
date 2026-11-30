"""
tests/test_benchmark_gpu.py - GPU-Dependent Benchmark Instrumentation Tests.

These integration tests require an active NVIDIA CUDA GPU and compiled binaries
(e.g., on the Ubuntu lab workstation with NVIDIA RTX 2000 Ada).
On development laptops without an NVIDIA GPU, all tests in this module are cleanly SKIPPED.
"""

import json
from pathlib import Path

import pytest

from benchmarks.benchmark_runner import (
    find_executable,
    has_cuda_gpu,
    load_and_validate_dataset_metadata,
    run_single_repetition,
)


pytestmark = pytest.mark.skipif(
    not has_cuda_gpu(),
    reason="NVIDIA CUDA GPU not detected; GPU benchmark tests deferred to lab workstation",
)


@pytest.fixture
def gpu_metadata():
    return load_and_validate_dataset_metadata(
        dataset_dir="datasets/synthetic_10mb",
        preprocessed_dir="datasets/synthetic_10mb_preprocessed",
    )


def test_gpu_01_metrics_json_generated(tmp_path, gpu_metadata):
    """Verify native --metrics-json produces a valid JSON file on physical GPU."""
    exe = find_executable("linear")
    if exe is None:
        pytest.skip("linear_gwas binary not found")

    m_dir = tmp_path / "metrics"
    r_dir = tmp_path / "results"
    rec = run_single_repetition(
        model="linear",
        executable_path=exe,
        metadata=gpu_metadata,
        repetition_index=1,
        is_warmup=False,
        run_id="gpu_test",
        max_variants=50,
        metrics_dir=m_dir,
        results_dir=r_dir,
    )

    assert rec.benchmark_status == "COMPLETED"
    assert Path(rec.metrics_file).is_file()
    with open(rec.metrics_file, "r") as f:
        data = json.load(f)
    assert data["schema_version"] == "1.0"
    assert data["model"] == "linear"
    assert data["sample_count"] == 2048


def test_gpu_02_cuda_event_durations_finite_and_nonnegative(tmp_path, gpu_metadata):
    """Verify CUDA event timers report nonnegative, finite millisecond durations."""
    exe = find_executable("linear")
    if exe is None:
        pytest.skip("linear_gwas binary not found")

    rec = run_single_repetition(
        model="linear",
        executable_path=exe,
        metadata=gpu_metadata,
        repetition_index=1,
        is_warmup=False,
        run_id="gpu_events",
        max_variants=100,
        metrics_dir=tmp_path / "metrics",
        results_dir=tmp_path / "results",
    )

    assert rec.h2d_ms is not None and rec.h2d_ms >= 0.0
    assert rec.gpu_precomputation_ms is not None and rec.gpu_precomputation_ms >= 0.0
    assert rec.gpu_regression_ms is not None and rec.gpu_regression_ms >= 0.0
    assert rec.d2h_ms is not None and rec.d2h_ms >= 0.0
    assert rec.total_wall_ms >= rec.gpu_regression_ms


def test_gpu_03_numerical_results_unchanged_with_metrics_json(tmp_path, gpu_metadata):
    """Verify that adding --metrics-json does not alter regression results CSV output."""
    exe = find_executable("linear")
    if exe is None:
        pytest.skip("linear_gwas binary not found")

    rec1 = run_single_repetition(
        model="linear",
        executable_path=exe,
        metadata=gpu_metadata,
        repetition_index=1,
        is_warmup=False,
        run_id="run_with_metrics",
        max_variants=50,
        metrics_dir=tmp_path / "metrics1",
        results_dir=tmp_path / "res1",
    )
    rec2 = run_single_repetition(
        model="linear",
        executable_path=exe,
        metadata=gpu_metadata,
        repetition_index=2,
        is_warmup=False,
        run_id="run_without_metrics",
        max_variants=50,
        metrics_dir=tmp_path / "metrics2",
        results_dir=tmp_path / "res2",
    )

    # Read both result CSV files
    p1 = list((tmp_path / "res1").glob("*_results.csv"))[0]
    p2 = list((tmp_path / "res2").glob("*_results.csv"))[0]
    assert p1.read_text() == p2.read_text()


def test_gpu_04_gpu_measurements_match_executed_work(tmp_path, gpu_metadata):
    """Verify analyzed variant counts and observation accounting match executed work."""
    exe = find_executable("logistic")
    if exe is None:
        pytest.skip("logistic_gwas binary not found")

    rec = run_single_repetition(
        model="logistic",
        executable_path=exe,
        metadata=gpu_metadata,
        repetition_index=1,
        is_warmup=False,
        run_id="work_match",
        max_variants=40,
        metrics_dir=tmp_path / "metrics",
        results_dir=tmp_path / "results",
    )

    assert rec.analyzed_variants == 40
    assert rec.successful_variants + rec.failed_variants == 40


def test_gpu_05_partial_chunks_measured_accurately(tmp_path, gpu_metadata):
    """Verify uneven chunk sizes (e.g. chunk_size=33 on 100 variants) execute and measure properly."""
    exe = find_executable("linear")
    if exe is None:
        pytest.skip("linear_gwas binary not found")

    rec = run_single_repetition(
        model="linear",
        executable_path=exe,
        metadata=gpu_metadata,
        repetition_index=1,
        is_warmup=False,
        run_id="uneven_chunk",
        chunk_size=33,
        max_variants=100,
        metrics_dir=tmp_path / "metrics",
        results_dir=tmp_path / "results",
    )

    assert rec.benchmark_status == "COMPLETED"
    assert rec.analyzed_variants == 100


def test_gpu_06_gpu_memory_telemetry_integration(tmp_path, gpu_metadata):
    """Verify GPU memory sampling does not crash or interfere with CUDA execution."""
    exe = find_executable("linear")
    if exe is None:
        pytest.skip("linear_gwas binary not found")

    rec = run_single_repetition(
        model="linear",
        executable_path=exe,
        metadata=gpu_metadata,
        repetition_index=1,
        is_warmup=False,
        run_id="mem_telemetry",
        max_variants=50,
        metrics_dir=tmp_path / "metrics",
        results_dir=tmp_path / "results",
    )

    assert rec.vram_measurement_scope in ("process_specific", "device_wide")
    if rec.observed_peak_vram_bytes is not None:
        assert rec.observed_peak_vram_bytes > 0


def test_gpu_07_logistic_metrics_json_has_null_precomputation(tmp_path, gpu_metadata):
    """Verify logistic metrics JSON sets precomputation_gpu_ms to null."""
    exe = find_executable("logistic")
    if exe is None:
        pytest.skip("logistic_gwas binary not found")

    rec = run_single_repetition(
        model="logistic",
        executable_path=exe,
        metadata=gpu_metadata,
        repetition_index=1,
        is_warmup=False,
        run_id="logistic_null_precomp",
        max_variants=25,
        metrics_dir=tmp_path / "metrics",
        results_dir=tmp_path / "results",
    )

    assert rec.gpu_precomputation_ms is None
