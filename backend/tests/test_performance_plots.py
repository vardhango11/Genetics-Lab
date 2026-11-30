"""
tests/test_performance_plots.py - Test Suite for Performance Plot Generators.

Covers:
  - Runtime scaling chart generation (PNG and SVG)
  - Linear vs Logistic separate series and styling
  - Kernel-only runtime scaling chart
  - Throughput comparison chart (variants/sec and observations/sec)
  - VRAM utilization chart and scope labeling (process-specific vs device-wide)
  - GPU stage time breakdown chart
  - Cryptographic throughput and container overhead charts
  - 60-minute GPU compute accounting progress chart
  - Empty or missing data rejection
  - Matplotlib memory hygiene (all figures closed)
"""

from pathlib import Path
import pytest
import matplotlib.pyplot as plt

from visualizations.performance_plots import (
    plot_encryption_overhead,
    plot_encryption_throughput,
    plot_gpu_compute_progress,
    plot_gpu_kernel_scaling,
    plot_gpu_time_breakdown,
    plot_runtime_scaling,
    plot_throughput_comparison,
    plot_vram_scaling,
)
from visualizations.scaling_analysis import analyze_performance
from visualizations.performance_loader import PerformanceDataBundle
from benchmarks.metrics import BenchmarkRecord
from benchmarks.crypto_benchmark import CryptoBenchmarkRecord


@pytest.fixture
def mock_summary_data():
    """Builds a rich mock performance summary data structure for plotting tests."""
    records = []
    # 10mb Linear
    records.append(BenchmarkRecord(
        run_id="TEST_PLOT", repetition_index=1, is_warmup=False, dataset_tier="10mb",
        model="linear", sample_count=2048, analyzed_variants=1221, genotype_bytes=10002432,
        total_wall_ms=100.0, gpu_precomputation_ms=2.5, gpu_regression_ms=40.0,
        h2d_ms=9.5, d2h_ms=1.8, observed_peak_vram_bytes=150000000,
        vram_measurement_scope="process_specific", variants_per_sec_wall=12210.0,
        variants_per_sec_kernel=30525.0, observations_per_sec_wall=25006080.0,
        observations_per_sec_kernel=62515200.0, validation_status="VALIDATED",
        benchmark_status="COMPLETED", benchmark_accepted=True,
    ))
    # 100mb Linear
    records.append(BenchmarkRecord(
        run_id="TEST_PLOT", repetition_index=1, is_warmup=False, dataset_tier="100mb",
        model="linear", sample_count=2048, analyzed_variants=12207, genotype_bytes=99999744,
        total_wall_ms=850.0, gpu_precomputation_ms=2.7, gpu_regression_ms=350.0,
        h2d_ms=85.0, d2h_ms=15.0, observed_peak_vram_bytes=350000000,
        vram_measurement_scope="process_specific", variants_per_sec_wall=14361.2,
        variants_per_sec_kernel=34877.1, observations_per_sec_wall=29411698.8,
        observations_per_sec_kernel=71428394.3, validation_status="VALIDATED",
        benchmark_status="COMPLETED", benchmark_accepted=True,
    ))
    # 10mb Logistic
    records.append(BenchmarkRecord(
        run_id="TEST_PLOT", repetition_index=1, is_warmup=False, dataset_tier="10mb",
        model="logistic", sample_count=2048, analyzed_variants=1221, genotype_bytes=10002432,
        total_wall_ms=180.0, gpu_precomputation_ms=None, gpu_regression_ms=120.0,
        h2d_ms=9.5, d2h_ms=1.8, observed_peak_vram_bytes=180000000,
        vram_measurement_scope="process_specific", variants_per_sec_wall=6783.3,
        variants_per_sec_kernel=10175.0, observations_per_sec_wall=13892266.7,
        observations_per_sec_kernel=20838400.0, validation_status="VALIDATED",
        benchmark_status="COMPLETED", benchmark_accepted=True,
    ))
    # 100mb Logistic
    records.append(BenchmarkRecord(
        run_id="TEST_PLOT", repetition_index=1, is_warmup=False, dataset_tier="100mb",
        model="logistic", sample_count=2048, analyzed_variants=12207, genotype_bytes=99999744,
        total_wall_ms=1500.0, gpu_precomputation_ms=None, gpu_regression_ms=1100.0,
        h2d_ms=85.0, d2h_ms=15.0, observed_peak_vram_bytes=420000000,
        vram_measurement_scope="process_specific", variants_per_sec_wall=8138.0,
        variants_per_sec_kernel=11097.3, observations_per_sec_wall=16666624.0,
        observations_per_sec_kernel=22727219.2, validation_status="VALIDATED",
        benchmark_status="COMPLETED", benchmark_accepted=True,
    ))

    crypto_rec = CryptoBenchmarkRecord(
        run_id="TEST_PLOT", repetition_index=1, is_warmup=False, plaintext_bytes=10002432,
        ciphertext_bytes=10002631, overhead_bytes=199, overhead_pct=0.00199,
        encryption_wall_ms=10.0, decryption_wall_ms=9.0, encryption_mb_s=1000.0,
        decryption_mb_s=1111.0, sha256_verified=True, status="COMPLETED",
    )

    bundle = PerformanceDataBundle(
        all_benchmark_records=records,
        validated_benchmark_records=records,
        valid_crypto_records=[crypto_rec],
    )
    return analyze_performance(bundle)


def test_plot_runtime_scaling(mock_summary_data, tmp_path):
    """Verifies runtime scaling plot generation for PNG and SVG."""
    png_path = tmp_path / "runtime_scaling.png"
    svg_path = tmp_path / "runtime_scaling.svg"

    plot_runtime_scaling(mock_summary_data, png_path, file_format="png")
    assert png_path.is_file()
    assert png_path.stat().st_size > 5000

    plot_runtime_scaling(mock_summary_data, svg_path, file_format="svg")
    assert svg_path.is_file()
    assert svg_path.stat().st_size > 1000

    # Verify Matplotlib figure hygiene
    assert len(plt.get_fignums()) == 0


def test_plot_gpu_kernel_scaling(mock_summary_data, tmp_path):
    """Verifies GPU kernel scaling plot generation."""
    out_p = tmp_path / "gpu_kernel_scaling.png"
    plot_gpu_kernel_scaling(mock_summary_data, out_p)
    assert out_p.is_file()
    assert out_p.stat().st_size > 5000
    assert len(plt.get_fignums()) == 0


def test_plot_throughput_comparison(mock_summary_data, tmp_path):
    """Verifies dual-panel throughput comparison chart generation."""
    out_p = tmp_path / "throughput_comparison.png"
    plot_throughput_comparison(mock_summary_data, out_p)
    assert out_p.is_file()
    assert out_p.stat().st_size > 5000
    assert len(plt.get_fignums()) == 0


def test_plot_vram_scaling(mock_summary_data, tmp_path):
    """Verifies VRAM scaling chart generation with process-specific labeling."""
    out_p = tmp_path / "vram_scaling.png"
    plot_vram_scaling(mock_summary_data, out_p)
    assert out_p.is_file()
    assert out_p.stat().st_size > 5000
    assert len(plt.get_fignums()) == 0


def test_plot_gpu_time_breakdown(mock_summary_data, tmp_path):
    """Verifies GPU stage execution breakdown chart generation."""
    out_p = tmp_path / "gpu_time_breakdown.png"
    plot_gpu_time_breakdown(mock_summary_data, out_p)
    assert out_p.is_file()
    assert out_p.stat().st_size > 5000
    assert len(plt.get_fignums()) == 0


def test_plot_crypto_charts(mock_summary_data, tmp_path):
    """Verifies AES-128-GCM throughput and container overhead chart generation."""
    tp_p = tmp_path / "encryption_throughput.png"
    ov_p = tmp_path / "encryption_overhead.png"

    plot_encryption_throughput(mock_summary_data, tp_p)
    assert tp_p.is_file()
    assert tp_p.stat().st_size > 5000

    plot_encryption_overhead(mock_summary_data, ov_p)
    assert ov_p.is_file()
    assert ov_p.stat().st_size > 5000

    assert len(plt.get_fignums()) == 0


def test_plot_gpu_compute_progress(mock_summary_data, tmp_path):
    """Verifies cumulative 60-minute GPU compute accounting chart generation."""
    out_p = tmp_path / "gpu_compute_progress.png"
    plot_gpu_compute_progress(mock_summary_data, out_p, target_minutes=60.0)
    assert out_p.is_file()
    assert out_p.stat().st_size > 5000
    assert len(plt.get_fignums()) == 0


def test_empty_summary_rejection(tmp_path):
    """Verifies that plotting on empty summaries raises ValueError without creating corrupt files."""
    empty_summary = {"models": {}, "crypto": {}}

    with pytest.raises(ValueError, match="Cannot plot runtime scaling"):
        plot_runtime_scaling(empty_summary, tmp_path / "fail.png")

    with pytest.raises(ValueError, match="Cannot plot GPU kernel scaling"):
        plot_gpu_kernel_scaling(empty_summary, tmp_path / "fail.png")

    with pytest.raises(ValueError, match="Cannot plot encryption throughput"):
        plot_encryption_throughput(empty_summary, tmp_path / "fail.png")
